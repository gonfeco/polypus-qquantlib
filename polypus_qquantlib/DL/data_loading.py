"""
Carga de datos en circuitos de Polypus.

Adaptación a Polypus de ``load_probability`` y ``load_array`` de
``QQuantLib/DL/data_loading.py`` (originalmente en myQLM).

Diferencias con el original:

* Devuelven un ``polypus.Circuit`` en lugar de una AbstractGate de myQLM.
  Para usarlos dentro de un circuito mayor: ``qc.compose(gate, qubits=[...])``.
* Orden de qubits **little-endian** (convención de Polypus y Qiskit): el
  qubit 0 es el bit menos significativo, así que el elemento ``i`` del array
  corresponde al estado ``|i>`` de los qubits ``0..n-1``.
* Solo se implementa el método por multiplexores cuánticos (RY + CNOT,
  puertas nativas de Polypus). El método ``brute_force`` no se porta.
* No depende de myQLM: ``fwht`` (orden sequency) y
  ``left_conditional_probability`` se reimplementan aquí.

Referencias:

* Grover, L. y Rudolph, T. Creating superpositions that correspond to
  efficiently integrable probability distributions. arXiv:quant-ph/0208112.
* Shende, V.V., Bullock, S.S. y Markov, I.L. Synthesis of quantum-logic
  circuits. arXiv:quant-ph/0406176.
"""

import numpy as np
import polypus

__all__ = [
    "uniform_distribution",
    "multiplexor_ry",
    "load_probability",
    "load_array",
    "load_pf",
]

# Tolerancia numérica para las comprobaciones de normalización.
_ATOL = 1e-10


# ---------------------------------------------------------------------------
# Utilidades clásicas
# ---------------------------------------------------------------------------


def _num_qubits(array: np.ndarray, name: str) -> int:
    """Devuelve n si ``array`` es un vector de longitud 2**n (n >= 1)."""
    array = np.asarray(array)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    size = array.size
    if size < 2 or size & (size - 1) != 0:
        raise ValueError(
            f"The length of {name} must be a power of 2 (>= 2); it is {size}"
        )
    return size.bit_length() - 1


def _fwht_sequency(x_input: np.ndarray) -> np.ndarray:
    """Transformada rápida de Walsh-Hadamard en orden sequency, sin normalizar.

    Copia de ``QQuantLib.utils.utils.fwht_sequency`` (K.G. Beauchamp,
    Applications of Walsh and Related Functions).
    """
    n_ = x_input.size
    n_groups = n_ // 2
    m_in_g = 2
    y_ = np.zeros((n_groups, 2))
    y_[:, 0] = x_input[0::2] + x_input[1::2]
    y_[:, 1] = x_input[0::2] - x_input[1::2]
    x_output = y_.copy()
    for _ in range(2, int(np.log2(n_)) + 1):
        y_ = np.zeros((n_groups // 2, m_in_g * 2))
        y_[:, 0 : m_in_g * 2 : 4] = (
            x_output[0:n_groups:2, 0:m_in_g:2] + x_output[1:n_groups:2, 0:m_in_g:2]
        )
        y_[:, 1 : m_in_g * 2 : 4] = (
            x_output[0:n_groups:2, 0:m_in_g:2] - x_output[1:n_groups:2, 0:m_in_g:2]
        )
        y_[:, 2 : m_in_g * 2 : 4] = (
            x_output[0:n_groups:2, 1:m_in_g:2] - x_output[1:n_groups:2, 1:m_in_g:2]
        )
        y_[:, 3 : m_in_g * 2 : 4] = (
            x_output[0:n_groups:2, 1:m_in_g:2] + x_output[1:n_groups:2, 1:m_in_g:2]
        )
        x_output = y_.copy()
        n_groups //= 2
        m_in_g *= 2
    return y_[0, :]


def _left_conditional_probability(level: int, probability: np.ndarray) -> np.ndarray:
    """Probabilidades condicionadas de Grover-Rudolph para el nivel ``level``.

    El dominio se divide en ``2**level`` regiones contiguas y cada una se parte
    en dos mitades. Devuelve, para cada región ``j``, la probabilidad de caer
    en su mitad izquierda sabiendo que se está en la región ``j``. Las regiones
    con probabilidad total 0 devuelven 0 (cualquier valor valdría).

    Equivale a ``QQuantLib.utils.utils.left_conditional_probability``.
    """
    regions = probability.reshape(2**level, -1)
    half = regions.shape[1] // 2
    total = regions.sum(axis=1)
    left = regions[:, :half].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.where(total > 0, left / total, 0.0)
    # Errores de redondeo pueden dejar cond ligeramente fuera de [0, 1] y
    # producir NaN en arccos(sqrt(cond)).
    return np.clip(cond, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Multiplexor RY
# ---------------------------------------------------------------------------


def _multiplexor_controls(num_controls: int) -> np.ndarray:
    """Qubit de control del CNOT tras cada RY del multiplexor (patrón Gray).

    Mismo patrón que ``multiplexor_ry`` de QQuantLib. Con la transformada en
    orden sequency, este patrón hace que el ángulo ``j`` se aplique cuando los
    controles valen ``|j>`` en little-endian (qubit 0 = bit menos
    significativo).
    """
    control = np.zeros(2**num_controls, dtype=int)
    for i in range(num_controls):
        for j in range(2**i - 1, 2**num_controls, 2**i):
            control[j] = num_controls - i - 1
    return control


def multiplexor_ry(angles: np.ndarray) -> polypus.Circuit:
    r"""Multiplexor cuántico de rotaciones RY (rotación uniformemente controlada).

    Con ``m = log2(len(angles))``, devuelve un circuito de ``m + 1`` qubits:
    los qubits ``0..m-1`` son los controles (little-endian) y el qubit ``m``
    es el objetivo. Su acción es

    .. math::
        |j\rangle|0\rangle \mapsto |j\rangle\big(\cos(\theta_j/2)|0\rangle
        + \sin(\theta_j/2)|1\rangle\big)

    Usa ``2**m`` RY y ``2**m`` CNOT.

    Parameters
    ----------
    angles : numpy array
        Ángulos ``theta_j`` de la RY para cada estado de control ``|j>``.
        Su longitud debe ser potencia de 2.
    """
    angles = np.asarray(angles, dtype=float)
    num_controls = _num_qubits(angles, "angles")
    rotations = _fwht_sequency(angles) / 2**num_controls
    control = _multiplexor_controls(num_controls)
    target = num_controls
    circuit = polypus.Circuit(num_controls + 1)
    for i in range(2**num_controls):
        circuit.ry(target, float(rotations[i]))
        circuit.cx(int(control[i]), target)
    return circuit


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------


def uniform_distribution(number_qubits: int) -> polypus.Circuit:
    r"""Circuito de ``number_qubits`` qubits que aplica :math:`H^{\otimes n}`.

    Sobre ``|0...0>`` prepara la distribución uniforme
    :math:`\frac{1}{\sqrt{2^n}}\sum_i |i\rangle`.
    """
    circuit = polypus.Circuit(number_qubits)
    for qubit in range(number_qubits):
        circuit.h(qubit)
    return circuit


def load_probability(probability_array: np.ndarray) -> polypus.Circuit:
    r"""Circuito que carga una distribución de probabilidad discreta.

    Con ``n = log2(len(probability_array))`` devuelve un circuito de ``n``
    qubits que, partiendo de ``|0...0>``, prepara

    .. math::
        |\Psi\rangle = \sum_{i=0}^{2^n-1} \sqrt{p_i}\,|i\rangle

    con ``|i>`` en little-endian (qubit 0 = bit menos significativo).

    Método de Grover-Rudolph: el qubit ``n-1`` (el más significativo) decide
    entre la mitad izquierda y derecha del dominio; cada qubit siguiente
    divide cada región en dos con un multiplexor RY controlado por los
    qubits ya fijados.

    Parameters
    ----------
    probability_array : numpy array
        Probabilidades ``p_i >= 0`` que suman 1. Longitud potencia de 2.
    """
    probability = np.asarray(probability_array, dtype=float)
    n_qubits = _num_qubits(probability, "probability_array")
    if np.any(probability < 0):
        raise ValueError("probability_array has negative values")
    if not np.isclose(probability.sum(), 1.0, atol=1e-8):
        raise ValueError(
            "probability_array is not normalised: "
            f"its sum is {probability.sum()} instead of 1"
        )

    circuit = polypus.Circuit(n_qubits)
    for level in range(n_qubits):
        cond = _left_conditional_probability(level, probability)
        thetas = 2.0 * np.arccos(np.sqrt(cond))
        target = n_qubits - 1 - level
        if level == 0:
            circuit.ry(target, float(thetas[0]))
        else:
            # Índice de región j: su bit b vive en el qubit n - level + b.
            controls = list(range(n_qubits - level, n_qubits))
            circuit.compose(multiplexor_ry(thetas), qubits=controls + [target])
    return circuit


def load_array(function_array: np.ndarray) -> polypus.Circuit:
    r"""Circuito que carga un array normalizado en la amplitud de un ancilla.

    Con ``n = log2(len(function_array))`` devuelve un circuito de ``n + 1``
    qubits: ``0..n-1`` forman el registro de datos (little-endian) y el
    qubit ``n`` es el ancilla. Su acción es

    .. math::
        \sum_i \alpha_i |i\rangle \otimes |0\rangle \mapsto
        \sum_i \alpha_i |i\rangle \otimes
        \big(f_i |0\rangle + \sqrt{1 - f_i^2}\,|1\rangle\big)

    Parameters
    ----------
    function_array : numpy array
        Valores ``f_i`` con ``|f_i| <= 1``. Longitud potencia de 2. Se admiten
        valores negativos.
    """
    function = np.asarray(function_array, dtype=float)
    _num_qubits(function, "function_array")
    if np.max(np.abs(function)) > 1.0 + _ATOL:
        raise ValueError(
            "function_array is not normalised: max(|f|) must be <= 1"
        )
    angles = 2.0 * np.arccos(np.clip(function, -1.0, 1.0))
    return multiplexor_ry(angles)


def load_pf(p_gate: polypus.Circuit, f_gate: polypus.Circuit) -> polypus.Circuit:
    r"""Aplica ``p_gate`` sobre los ``n`` primeros qubits y luego ``f_gate``.

    Equivale a ``load_pf`` de QQuantLib. Con ``p_gate = load_probability(p)``
    y ``f_gate = load_array(f)`` prepara

    .. math::
        \sum_i \sqrt{p_i}\,|i\rangle \otimes
        \big(f_i |0\rangle + \sqrt{1 - f_i^2}\,|1\rangle\big)

    Parameters
    ----------
    p_gate : polypus.Circuit
        Circuito de ``n`` qubits (carga de la probabilidad).
    f_gate : polypus.Circuit
        Circuito de ``n + 1`` qubits (carga de la función; ancilla en el
        qubit ``n``).
    """
    n_qubits = f_gate.num_qubits
    if p_gate.num_qubits != n_qubits - 1:
        raise ValueError(
            "f_gate must have one qubit more than p_gate: "
            f"{f_gate.num_qubits} and {p_gate.num_qubits}"
        )
    circuit = polypus.Circuit(n_qubits)
    circuit.compose(p_gate, qubits=list(range(n_qubits - 1)))
    circuit.compose(f_gate)
    return circuit
