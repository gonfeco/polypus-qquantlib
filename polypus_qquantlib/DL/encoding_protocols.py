"""
Clase ``Encoding``: carga en un circuito de Polypus el producto escalar de una
densidad de probabilidad y una función discretizadas en ``n`` qubits.

Adaptación a Polypus de ``QQuantLib/DL/encoding_protocols.py`` (myQLM).
Protocolos (atributo ``encoding``):

    **Square encoding (encoding=0)**.
        Carga :math:`\\sum_i p_i |f_i|` en la **probabilidad** de un estado
        (el ancilla en ``|0>``). Usa n+1 qubits. Solo es correcto con
        ``f >= 0``: con valores negativos estima :math:`\\sum_i p_i |f_i|` y
        no :math:`\\sum_i p_i f_i` (se avisa y se ejecuta igual, a propósito).
    **Square encoding con 2 qubits adicionales (encoding=1)**.
        Carga :math:`\\frac{1}{2^n}\\sum_i p_i f_i` en la **amplitud** (con
        signo) del estado ``|0...0>``. Usa n+2 qubits. Admite ``f`` con
        signo y ``sum(p) <= 1``.
    **Direct encoding (encoding=2)**.
        Carga :math:`\\sum_i p_i f_i` en la **amplitud** (con signo) del
        estado ``|0...0>``. Usa n+1 qubits. Admite ``f`` con signo.

Recuperar la integral: el valor estimado (probabilidad en el encoding 0,
amplitud en los encodings 1 y 2) se multiplica SIEMPRE por
``encoding_normalization``.

Diferencias con el original:

* ``oracle``, ``p_gate`` y ``function_gate`` son ``polypus.Circuit``;
  ``registers`` es la lista de índices de qubits del oráculo. ``p_gate.dag()``
  se sustituye por ``polypus_qquantlib.utils.circuit_tools.adjoint``.
* Orden de qubits little-endian (Polypus): registro de datos en los qubits
  ``0..n-1``, ancilla de la función en el qubit ``n`` (encodings 0 y 2) y,
  en el encoding 1, ancilla de ``p`` en el ``n`` y de ``f`` en el ``n+1``.
  Encoding 0: ``target=[0]``, ``index=[n]``. Encodings 1 y 2: ``target`` todo
  ceros sobre todos los qubits.
* El kwarg ``multiplexor`` se ignora (el port de DL solo tiene el método por
  multiplexores); se acepta porque ``finance`` lo pasa.
* Fallos del original corregidos:

  1. En los encodings 0 y 2, ``p`` se carga como probabilidad y el
     ``load_probability`` original normalizaba sin avisar (cargaba
     ``p/sum(p)``), así que con ``sum(p) < 1`` daban ``E/sum(p)``. Ahora esos
     encodings exigen ``sum(p) = 1`` (``np.isclose(..., atol=1e-8)``, que
     acepta el ``1 - 1e-8`` con el que llega desde ``finance``) y lanzan
     ``ValueError``. El encoding 1 sigue admitiendo ``sum(p) <= 1``.
  2. Tolerancia 1e-10 en ``max|f| <= 1`` y ``sum(p) <= 1``.
  3. ``encoding`` se valida (``None``, 0, 1 o 2) al crear la clase y en el
     setter; ``run()`` con ``None`` da error.
  4. ``ValueError`` en lugar de ``AssertionError`` en las longitudes (deben
     ser 1D y potencia de 2); se aceptan listas.
  5. Mensajes de error legibles (en inglés, como en todo el paquete); el
     aviso del encoding 0 (``UserWarning``) explica qué se estima.

Authors (original): Alberto Pedro Manzano Herrero & Gonzalo Ferro
"""

import warnings

import numpy as np
import polypus

from polypus_qquantlib.DL.data_loading import (
    _num_qubits,
    load_array,
    load_probability,
    uniform_distribution,
)
from polypus_qquantlib.utils.circuit_tools import adjoint

__all__ = ["Encoding"]

# Tolerancia de las comprobaciones max|f| <= 1 y sum(p) <= 1.
_ATOL = 1e-10
# Tolerancia de sum(p) = 1 en los encodings 0 y 2 (la de load_probability).
_ATOL_SUM = 1e-8
_VALID_ENCODINGS = (None, 0, 1, 2)


def _check_encoding(value):
    """Devuelve ``value`` si es ``None``, 0, 1 o 2; si no, ``ValueError``."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ) or int(value) not in (0, 1, 2):
        raise ValueError(
            f"encoding must be None, 0, 1 or 2 (received {value!r})"
        )
    return int(value)


class Encoding:
    """
    Clase para codificar datos en un circuito cuántico de Polypus.

    Parameters
    ----------
    array_function : array-like
        Valores de la función ``f``. Longitud ``2**n`` y ``max|f| <= 1``.
    array_probability : array-like or None
        Valores de la densidad ``p``: ``p >= 0``, longitud igual que
        ``array_function`` y ``sum(p) <= 1`` (en los encodings 0 y 2 debe
        ser 1). Con ``None`` se usa la distribución uniforme (no válido en el
        encoding 1).
    encoding : int or None
        Protocolo: 0 (square encoding), 1 (square encoding con 2 qubits
        adicionales) o 2 (direct encoding).
    kwargs : dictionary
        ``multiplexor``: se acepta por compatibilidad y se ignora.
    """

    def __init__(
        self, array_function, array_probability=None, encoding=None, **kwargs
    ):
        function = np.asarray(array_function, dtype=float)
        self.n_qbits = _num_qubits(function, "array_function")
        if np.max(np.abs(function)) > 1.0 + _ATOL:
            raise ValueError(
                "array_function is not properly normalised: max(|f|) must be "
                f"<= 1 (it is {np.max(np.abs(function))}). Please divide by "
                "max(|array_function|)"
            )
        self.function = function

        probability = None
        if array_probability is not None:
            probability = np.asarray(array_probability, dtype=float)
            qbits_prob = _num_qubits(probability, "array_probability")
            if np.any(probability < 0):
                raise ValueError("There are negative values in array_probability")
            if self.n_qbits != qbits_prob:
                raise ValueError(
                    "array_function and array_probability MUST have the same "
                    f"length ({function.size} and {probability.size})"
                )
            if np.sum(probability) > 1.0 + _ATOL:
                raise ValueError(
                    "array_probability is not properly normalised: sum(p) must "
                    f"be <= 1 (it is {np.sum(probability)}). Please divide by "
                    "sum(array_probability)"
                )
        self.probability = probability
        self._encoding = _check_encoding(encoding)
        self.kwargs = kwargs

        self.oracle = None
        self.p_gate = None
        self.function_gate = None
        self.target = None
        self.index = None
        self.registers = None
        self.encoding_normalization = 1.0

    @property
    def encoding(self):
        """Protocolo de codificación (``None``, 0, 1 o 2)."""
        return self._encoding

    @encoding.setter
    def encoding(self, value):
        self._encoding = _check_encoding(value)
        # Cada cambio de encoding vacía todo lo construido
        self.reset()

    def reset(self):
        """Vacía los atributos construidos por los métodos ``oracle_encoding_*``."""
        self.oracle = None
        self.p_gate = None
        self.function_gate = None
        self.target = None
        self.index = None
        self.registers = None
        self.encoding_normalization = 1.0

    def _probability_gate(self, encoding):
        """``U_p`` de los encodings 0 y 2: ``load_probability`` o uniforme.

        Fija ``encoding_normalization = 2**n`` con la uniforme.
        """
        if self.probability is None:
            self.encoding_normalization = 2**self.n_qbits
            return uniform_distribution(self.n_qbits)
        total = np.sum(self.probability)
        if not np.isclose(total, 1.0, atol=_ATOL_SUM):
            raise ValueError(
                f"encoding {encoding} loads array_probability as a probability "
                f"distribution, so sum(p) must be 1 (it is {total}); otherwise "
                "the result would be divided by sum(p). Normalise "
                "array_probability or use encoding 1, which admits sum(p) < 1"
            )
        return load_probability(self.probability)

    def oracle_encoding_0(self):
        r"""
        Construye el oráculo del encoding 0 (square encoding).

        Carga ``p`` como probabilidad (``load_probability``, o ``H`` en todos
        los qubits si no hay ``p``) en los qubits ``0..n-1`` y
        :math:`\sqrt{|f|}` con ``load_array`` (ancilla en el qubit ``n``):

        .. math::
            |\Psi\rangle = \mathbf{U}_f\left(I\otimes \mathbf{U}_p\right)
            |0\rangle\otimes|0\rangle_{n} = \sum_{i=0}^{2^{n}-1}
            \sqrt{p(x_i)|f(x_i)|}\,|i\rangle_{n}\otimes|0\rangle + \ldots

        La probabilidad de medir el ancilla en ``|0>`` es
        :math:`\sum_i p_i |f_i|`: con ``f`` negativa NO es
        :math:`\sum_i p_i f_i` (se emite un ``UserWarning`` y se construye
        igual). ``target = [0]``, ``index = [n]``.
        """
        self.reset()
        self.p_gate = self._probability_gate(0)
        if np.any(self.function < 0):
            warnings.warn(
                "Some elements of array_function are negative: encoding 0 "
                "loads sqrt(|f|), so it estimates sum(p*|f|) and NOT "
                "sum(p*f). The oracle is built anyway.",
                UserWarning,
                stacklevel=2,
            )
        self.function_gate = load_array(np.sqrt(np.abs(self.function)))
        n_qubits = self.function_gate.num_qubits
        self.oracle = polypus.Circuit(n_qubits)
        self.registers = list(range(n_qubits))
        self.oracle.compose(self.p_gate, qubits=self.registers[: self.n_qbits])
        self.oracle.compose(self.function_gate, qubits=self.registers)
        self.target = [0]
        self.index = [self.n_qbits]

    def oracle_encoding_1(self):
        r"""
        Construye el oráculo del encoding 1 (square encoding con 2 qubits
        adicionales).

        Aplica ``H`` a los qubits de datos ``0..n-1``, ``U_p = load_array(p)``
        con ancilla en el qubit ``n``, ``U_f = load_array(f)`` con ancilla en
        el qubit ``n+1`` y otra vez ``H`` a los qubits de datos:

        .. math::
            |\Psi\rangle = \frac{1}{2^n}\sum_{i=0}^{2^{n}-1} p(x_i)f(x_i)
            \,|0\rangle\otimes|0\rangle\otimes|0\rangle_n + \ldots

        ``target`` todo ceros sobre todos los qubits y
        ``encoding_normalization = 2**n``. Necesita ``array_probability``.
        """
        self.reset()
        if self.probability is None:
            raise ValueError("For encoding 1 array_probability CAN NOT BE None")
        n_qbits = self.n_qbits
        data = list(range(n_qbits))
        self.oracle = polypus.Circuit(n_qbits + 2)
        self.registers = list(range(n_qbits + 2))
        self.oracle.compose(uniform_distribution(n_qbits), qubits=data)
        self.p_gate = load_array(self.probability)
        self.oracle.compose(self.p_gate, qubits=data + [n_qbits])
        self.function_gate = load_array(self.function)
        self.oracle.compose(self.function_gate, qubits=data + [n_qbits + 1])
        self.oracle.compose(uniform_distribution(n_qbits), qubits=data)
        self.target = [0] * self.oracle.num_qubits
        self.index = list(self.registers)
        self.encoding_normalization = 2**n_qbits

    def oracle_encoding_2(self):
        r"""
        Construye el oráculo del encoding 2 (direct encoding).

        Carga ``p`` como probabilidad (``load_probability``, o ``H`` si no hay
        ``p``), ``f`` con ``load_array`` (ancilla en el qubit ``n``) y deshace
        la carga de ``p``:

        .. math::
            |\Psi\rangle = \left(I\otimes \mathbf{U}_p^\dagger\right)
            \mathbf{U}_f\left(I\otimes \mathbf{U}_p\right)
            |0\rangle\otimes|0\rangle_{n} = \sum_{i=0}^{2^{n}-1}
            p(x_i)f(x_i)\,|0\rangle\otimes|0\rangle_{n} + \ldots

        ``target`` todo ceros sobre todos los qubits.
        """
        self.reset()
        self.p_gate = self._probability_gate(2)
        self.function_gate = load_array(self.function)
        n_qubits = self.function_gate.num_qubits
        self.oracle = polypus.Circuit(n_qubits)
        self.registers = list(range(n_qubits))
        data = self.registers[: self.n_qbits]
        self.oracle.compose(self.p_gate, qubits=data)
        self.oracle.compose(self.function_gate, qubits=self.registers)
        self.oracle.compose(adjoint(self.p_gate), qubits=data)
        self.target = [0] * n_qubits
        self.index = list(self.registers)

    def run(self):
        """Construye el oráculo del ``encoding`` seleccionado."""
        if self.encoding is None:
            raise ValueError(
                "encoding MUST NOT BE None. Please select 0, 1 or 2 for the "
                "encoding procedure"
            )
        if self.encoding == 0:
            self.oracle_encoding_0()
        elif self.encoding == 1:
            self.oracle_encoding_1()
        else:
            self.oracle_encoding_2()
