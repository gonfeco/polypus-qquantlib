"""
Operadores tipo Grover para Quantum Amplitude Amplification y Estimation.

Adaptación a Polypus de ``QQuantLib/AA/amplitude_amplification.py`` (myQLM):

    Gilles Brassard, Peter Hoyer, Michele Mosca and Alain Tapp
    Quantum Amplitude Amplification and Estimation
    AMS Contemporary Mathematics Series, 305, 06-2000
    https://arxiv.org/abs/quant-ph/0005055v1

Diferencias con el original:

* Las funciones devuelven un ``polypus.Circuit`` en lugar de una AbstractGate
  de myQLM. Para usarlos dentro de un circuito mayor:
  ``qc.compose(gate, qubits=[...])``.
* El ``oracle.dag()`` de myQLM se sustituye por
  ``polypus_qquantlib.utils.circuit_tools.adjoint(oracle)``.
* La Z multicontrolada se construye siempre con el multiplexor de fases
  (puertas ``p`` y ``cx``, nativas de Polypus). No existe la opción
  ``mcz_qlm``: Polypus no tiene puertas multicontroladas generales.
* Se aplican las mismas puertas, sobre los mismos qubits y en el mismo orden
  que el original, así que los operadores coinciden también en la fase global.

Convención de ``target`` (igual que en QQuantLib): es la representación
binaria del estado escrita con el bit más significativo primero. En
``reflection``, ``target[i]`` actúa sobre el qubit ``n - 1 - i``; por tanto
``target = [0, 1]`` es el entero 1 en little-endian (qubit 0 a 1).
"""

import numpy as np
import polypus

from polypus_qquantlib.utils.circuit_tools import adjoint, controlled

__all__ = [
    "phase_multiplexor_base",
    "recursive_multiplexor",
    "multiplexor_controlled_ph",
    "multiplexor_controlled_z",
    "reflection",
    "create_u0_gate",
    "create_u_gate",
    "grover",
    "grover_extended",
    "controlled_grover",
]


# ---------------------------------------------------------------------------
# Fase multicontrolada por multiplexores
# ---------------------------------------------------------------------------


def phase_multiplexor_base(theta: float) -> polypus.Circuit:
    """Multiplexor base de 2 qubits para la fase controlada.

    Aplica ``p(-theta)`` sobre el qubit 1, ``cx(0, 1)`` y ``p(theta)`` sobre
    el qubit 1.
    """
    circuit = polypus.Circuit(2)
    circuit.p(1, -float(theta))
    circuit.cx(0, 1)
    circuit.p(1, float(theta))
    return circuit


def recursive_multiplexor(input_gate: polypus.Circuit) -> polypus.Circuit:
    """Crea un multiplexor de ``k + 1`` qubits a partir de uno de ``k``.

    Con ``k = input_gate.num_qubits`` se añade el qubit ``k`` y se aplica:
    ``input_gate`` sobre los qubits ``0..k-2`` y ``k``, ``cx(k-1, k)`` y otra
    vez ``input_gate`` sobre los mismos qubits.
    """
    arity = input_gate.num_qubits
    circuit = polypus.Circuit(arity + 1)
    qubits = list(range(arity - 1)) + [arity]
    circuit.compose(input_gate, qubits=qubits)
    circuit.cx(arity - 1, arity)
    circuit.compose(input_gate, qubits=qubits)
    return circuit


def multiplexor_controlled_ph(angle: float, number_qubits: int) -> polypus.Circuit:
    r"""Fase multicontrolada sobre ``number_qubits`` qubits.

    Aplica la fase :math:`e^{i\,\mathrm{angle}}` solo al estado
    :math:`|1\dots1\rangle`. Es simétrica: no hay qubit objetivo distinguido.
    Usa :math:`O(2^n)` puertas ``p`` y ``cx``.
    """
    if number_qubits < 1:
        raise ValueError("number_qubits must be >= 1")
    circuit = polypus.Circuit(number_qubits)
    # Ángulo de cada puerta de fase
    angle = float(angle) / (2 ** (number_qubits - 1))
    multiplexor = None
    for i in range(number_qubits):
        if i == 0:
            # En el primer qubit, una fase
            circuit.p(0, angle)
        elif i == 1:
            # En el segundo, el multiplexor base
            circuit.cx(0, 1)
            multiplexor = phase_multiplexor_base(angle)
            circuit.compose(multiplexor, qubits=[0, 1])
        else:
            # En los demás, el multiplexor recursivo a partir del anterior
            circuit.cx(i - 1, i)
            multiplexor = recursive_multiplexor(multiplexor)
            circuit.compose(multiplexor, qubits=list(range(i + 1)))
    return circuit


def multiplexor_controlled_z(number_qubits: int) -> polypus.Circuit:
    r"""Z multicontrolada sobre ``number_qubits`` qubits.

    Cambia el signo solo del estado :math:`|1\dots1\rangle`.
    """
    return multiplexor_controlled_ph(np.pi, number_qubits)


# ---------------------------------------------------------------------------
# Reflexiones y operador de Grover
# ---------------------------------------------------------------------------


def _check_target(target) -> list:
    target = [int(b) for b in np.asarray(target).ravel()]
    if not target:
        raise ValueError("target can not be empty")
    if any(b not in (0, 1) for b in target):
        raise ValueError(f"target can only contain 0 and 1: {target}")
    return target


def reflection(lista) -> polypus.Circuit:
    r"""Reflexión que cambia el signo del estado ``lista``.

    Con :math:`|\Psi\rangle=|\Psi_0\rangle+|\Psi_1\rangle`, donde
    :math:`|\Psi_0\rangle` es la componente en el estado ``lista``:

    .. math::
        \mathcal{R}(|\Psi_0\rangle)|\Psi\rangle=
        -|\Psi_0\rangle+|\Psi_1\rangle

    Es decir, :math:`\mathcal{R} = I - 2|\mathrm{lista}\rangle\langle
    \mathrm{lista}|`.

    Parameters
    ----------
    lista : list of ints
        Representación binaria del estado (bit más significativo primero):
        ``lista[i]`` corresponde al qubit ``n - 1 - i``.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``len(lista)`` qubits.
    """
    lista = _check_target(lista)
    number_qubits = len(lista)
    circuit = polypus.Circuit(number_qubits)
    flips = [number_qubits - 1 - i for i in range(number_qubits) if lista[i] == 0]
    for qubit in flips:
        circuit.x(qubit)
    circuit.compose(multiplexor_controlled_z(number_qubits))
    for qubit in flips:
        circuit.x(qubit)
    return circuit


def create_u0_gate(oracle: polypus.Circuit, target, index) -> polypus.Circuit:
    r"""Reflexión :math:`\mathcal{U}_0` alrededor del estado que se quiere amplificar.

    Si :math:`|\Psi\rangle=\alpha_0|\Psi_0\rangle+\alpha_1|\Psi_1\rangle` con
    :math:`|\Psi_0\rangle \perp |\Psi_1\rangle`, entonces
    :math:`\mathcal{U}_0 = I - 2|\Psi_0\rangle\langle\Psi_0|`, donde
    :math:`|\Psi_0\rangle` es la parte de :math:`|\Psi\rangle` en la que los
    qubits ``index`` están en el estado ``target``.

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo que crea el estado (solo se usa su número de qubits).
    target : list of ints
        Estado objetivo (bit más significativo primero, como en ``reflection``).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``:
        ``reflection(target)`` se aplica con su qubit ``j`` en ``index[j]``.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``oracle.num_qubits`` qubits.
    """
    target = _check_target(target)
    index = [int(i) for i in index]
    if len(index) != len(target):
        raise ValueError(
            f"target and index must have the same length: {target}, {index}"
        )
    circuit = polypus.Circuit(oracle.num_qubits)
    circuit.compose(reflection(target), qubits=index)
    return circuit


def create_u_gate(oracle: polypus.Circuit) -> polypus.Circuit:
    r"""Difusor de Grover :math:`\mathcal{U}` asociado al oráculo.

    .. math::
        \mathcal{U}(|\Psi\rangle) = \mathcal{O}\,(I-2|0\rangle\langle 0|)\,
        \mathcal{O}^\dagger = I-2|\Psi\rangle\langle\Psi|

    con :math:`|\Psi\rangle = \mathcal{O}|0\rangle`.

    Parameters
    ----------
    oracle : polypus.Circuit
        Operador :math:`\mathcal{O}`.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``oracle.num_qubits`` qubits.
    """
    number_qubits = oracle.num_qubits
    circuit = polypus.Circuit(number_qubits)
    circuit.compose(adjoint(oracle))
    circuit.compose(reflection(np.zeros(number_qubits, dtype=int)))
    circuit.compose(oracle)
    return circuit


def grover(oracle: polypus.Circuit, target, index) -> polypus.Circuit:
    r"""Operador de Grover asociado al oráculo.

    .. math::
        \mathcal{G} = \mathcal{U}(|\Psi\rangle)\,\mathcal{U}_0(|\Psi_0\rangle)

    Se aplica primero :math:`\mathcal{U}_0` y después :math:`\mathcal{U}`.

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\mathcal{O}` que prepara :math:`|\Psi\rangle`.
    target : list of ints
        Estado que se quiere amplificar (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``oracle.num_qubits`` qubits.
    """
    circuit = polypus.Circuit(oracle.num_qubits)
    circuit.compose(create_u0_gate(oracle, target, index))
    circuit.compose(create_u_gate(oracle))
    return circuit


def grover_extended(oracle: polypus.Circuit, target, index) -> polypus.Circuit:
    r"""Operador de Grover extendido asociado al oráculo.

    Aplica, en este orden: :math:`I-2|0\rangle\langle 0|` sobre todos los
    qubits, :math:`\mathcal{O}`, ``reflection(target)`` sobre ``index`` y
    :math:`\mathcal{O}^\dagger`.

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\mathcal{O}`.
    target : list of ints
        Estado que se quiere amplificar (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``oracle.num_qubits`` qubits.
    """
    target = _check_target(target)
    index = [int(i) for i in index]
    if len(index) != len(target):
        raise ValueError(
            f"target and index must have the same length: {target}, {index}"
        )
    number_qubits = oracle.num_qubits
    circuit = polypus.Circuit(number_qubits)
    # Reflexión sobre |0>
    circuit.compose(reflection(np.zeros(number_qubits, dtype=int)))
    circuit.compose(oracle)
    circuit.compose(reflection(target), qubits=index)
    circuit.compose(adjoint(oracle))
    return circuit


def controlled_grover(oracle: polypus.Circuit, target, index) -> polypus.Circuit:
    r"""Operador de Grover controlado (no existe en QQuantLib, que usaba ``.ctrl()``).

    Equivale a ``controlled(grover(oracle, target, index))``, incluida la
    fase global, pero mucho más barato: como
    :math:`\mathcal{G} = \mathcal{O}\,R_0\,\mathcal{O}^\dagger\,\mathcal{U}_0`,
    basta con controlar las dos reflexiones; :math:`\mathcal{O}` y
    :math:`\mathcal{O}^\dagger` van sin control, porque con el control en
    :math:`|0\rangle` se cancelan entre sí.

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\mathcal{O}`.
    target : list of ints
        Estado que se quiere amplificar (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``.

    Returns
    -------
    circuit : polypus.Circuit
        Circuito de ``oracle.num_qubits + 1`` qubits: los del oráculo con
        los mismos índices y el control en el qubit ``oracle.num_qubits``
        (la misma convención que ``circuit_tools.controlled``).
    """
    number_qubits = oracle.num_qubits
    registers = list(range(number_qubits))
    circuit = polypus.Circuit(number_qubits + 1)
    circuit.compose(controlled(create_u0_gate(oracle, target, index)))
    circuit.compose(adjoint(oracle), qubits=registers)
    circuit.compose(
        controlled(reflection(np.zeros(number_qubits, dtype=int))))
    circuit.compose(oracle, qubits=registers)
    return circuit
