"""
Funciones ventana para la Quantum Phase Estimation clásica (CQPE) en Polypus.

Port de ``QQuantLib/PE/windows_pe.py``, basado en:

    *Effects of cosine tapering window on quantum phase estimation.
    Rendon, Gumaro and Izubuchi, Taku and Kikuchi, Yuta
    Phys. Rev. D, 106. 2022*

Una ventana es el estado con el que se inicializan los ``m`` qubits auxiliares
de la QPE (en la QPE de libro es la uniforme, :math:`H^{\\otimes m}`):

.. math::
    |w\\rangle = \\sum_j w_j |j\\rangle

donde ``j`` es el exponente de la potencia :math:`U^j` que se aplica: el qubit
auxiliar ``k`` es el bit ``k`` de ``j`` (little-endian, igual que en
``classical_qpe``). Las ventanas reducen las colas de la distribución de la
fase medida (la uniforme las tiene en :math:`1/k^2`).

* ``cosine_window``: :math:`w_j \\propto \\cos(\\pi j / 2^m)` con ``j`` con
  signo en :math:`[-2^{m-1}, 2^{m-1})`. Requiere ``last_control_change=True``
  (el último auxiliar es el bit de signo y controla
  :math:`U^{-2^{m-1}}`).
* ``sine_window``: :math:`w_j \\propto \\sin(\\pi j / 2^m)` con ``j`` en
  :math:`[0, 2^m)`. Es la de coseno desplazada :math:`2^{m-1}`: da la misma
  distribución de fases.
* ``kaiser_window``: ventana de Kaiser (función de Bessel :math:`I_0`), con
  ``j`` con signo; requiere ``last_control_change=True``.

Diferencias con el original:

* Las funciones devuelven un ``polypus.Circuit`` en lugar de una AbstractGate
  de myQLM. La QFT es la de ``polypus.circuits.templates.qft`` (convención de
  Qiskit, con swaps) y los qubits están en little-endian, así que las puertas
  se aplican sobre qubits distintos que en el original, pero el estado
  :math:`w_j` que se prepara es el mismo.
* ``kaiser_window`` carga ``kaiser_array(...)["Prob"]`` con
  ``polypus_qquantlib.DL.data_loading.load_probability`` (little-endian: la
  fila ``i`` va al estado :math:`|i\\rangle`, que es ``j = i mod 2^m``).

Autor del original: Gonzalo Ferro Costas
"""

import numpy as np
import pandas as pd
import polypus
from scipy.special import i0

from polypus_qquantlib.DL.data_loading import load_probability

__all__ = [
    "cosine_window",
    "sine_window",
    "kaiser_array",
    "kaiser_window",
    "window_selector",
]


def cosine_window(number_qubits: int) -> polypus.Circuit:
    r"""Circuito que carga la ventana de coseno en ``number_qubits`` qubits.

    Prepara :math:`\propto\sum_j \cos(\pi j/2^m)|j\rangle` con ``j`` con signo
    (complemento a dos: el qubit ``m-1`` es el signo). Se construye como
    :math:`e^{-i\pi j/2^m}\,\mathrm{QFT}\,(|0\rangle+|1\rangle)/\sqrt{2}`:
    H sobre el qubit 0, QFT y una fase por qubit.

    Parameters
    ----------
    number_qubits : int
        Número de qubits de la ventana.

    Returns
    -------
    window_state : polypus.Circuit
        Circuito de ``number_qubits`` qubits.
    """
    number_qubits = int(number_qubits)
    size = 2**number_qubits
    window_state = polypus.Circuit(number_qubits)
    window_state.h(0)
    window_state.compose(polypus.circuits.templates.qft(number_qubits))
    for qubit in range(number_qubits - 1):
        window_state.p(qubit, -np.pi * 2**qubit / size)
    # Bit de signo: -pi*2^(m-1)/2^m + pi
    window_state.p(number_qubits - 1, np.pi * 2 ** (number_qubits - 1) / size)
    return window_state


def sine_window(number_qubits: int) -> polypus.Circuit:
    r"""Circuito que carga la ventana de seno en ``number_qubits`` qubits.

    Prepara :math:`\propto\sum_j \sin(\pi j/2^m)|j\rangle` con ``j`` en
    :math:`[0, 2^m)`: la ventana de coseno con una X sobre el bit más
    significativo (desplaza ``j`` en :math:`2^{m-1}`).

    Parameters
    ----------
    number_qubits : int
        Número de qubits de la ventana.

    Returns
    -------
    window_state : polypus.Circuit
        Circuito de ``number_qubits`` qubits.
    """
    window_state = cosine_window(number_qubits)
    window_state.x(int(number_qubits) - 1)
    return window_state


def kaiser_array(number_qubits, alpha=1.0e-5):
    r"""Discretización de la ventana de Kaiser como distribución de probabilidad.

    Para ``j`` en :math:`[-2^{m-1}, 2^{m-1})` y :math:`x_j = j/2^{m-1}`:

    .. math::
        w_j = \frac{I_0\left(\pi\alpha\sqrt{1-x_j^2}\right)}{I_0(\pi\alpha)},
        \qquad p_j = \frac{w_j^2}{\sum_k w_k^2}

    Parameters
    ----------
    number_qubits : int
        Número de qubits de la ventana.
    alpha : float
        Parámetro :math:`\alpha` de la ventana de Kaiser. Con
        :math:`\alpha \to 0` la ventana tiende a la uniforme.

    Returns
    -------
    pdf : pandas DataFrame
        Columnas ``Int_neg`` (``j`` con signo), ``Prob`` (:math:`p_j`) e
        ``Int`` (``j`` en complemento a dos, :math:`j \bmod 2^m`), ordenado
        por ``Int``.
    """
    # Integer domain:
    domain_int = np.array(range(-2 ** (number_qubits - 1), 2 ** (number_qubits - 1)))
    x_ = domain_int / 2 ** (number_qubits - 1)
    x_ = np.sqrt(1 - x_**2)
    y_ = i0(np.pi * alpha * x_) / i0(np.pi * alpha)
    y_ = y_ / 2**number_qubits
    y_ = y_**2
    # Final Probability to load
    y_final = y_ / np.sum(y_)
    pdf = pd.DataFrame([domain_int, y_final]).T
    pdf = pdf.rename(columns={0: "Int_neg", 1: "Prob"})
    # Change to positive integers
    pdf["Int"] = np.where(
        pdf["Int_neg"] < 0, 2**number_qubits + pdf["Int_neg"], pdf["Int_neg"]
    )
    # Sort by positive integers
    pdf = pdf.sort_values(["Int"]).reset_index(drop=True)
    return pdf


def kaiser_window(number_qubits, alpha=1.0e-5) -> polypus.Circuit:
    """Circuito que carga la ventana de Kaiser en ``number_qubits`` qubits.

    Carga ``kaiser_array(number_qubits, alpha)["Prob"]`` con
    ``load_probability`` (amplitudes :math:`\\sqrt{p_j}`, reales y positivas).

    Parameters
    ----------
    number_qubits : int
        Número de qubits de la ventana.
    alpha : float
        Parámetro :math:`\\alpha` de la ventana de Kaiser.

    Returns
    -------
    kaiser_state : polypus.Circuit
        Circuito de ``number_qubits`` qubits.
    """
    pdf = kaiser_array(number_qubits, alpha=alpha)
    return load_probability(pdf["Prob"].values)


def window_selector(window_type, **kwargs):
    """Selector de funciones ventana.

    Parameters
    ----------
    window_type : str
        Ventana: ``"Cosine"``, ``"cosine"`` o ``"cos"``; ``"Sine"``,
        ``"sine"`` o ``"sin"``; ``"Kaiser"``, ``"kaiser"`` o ``"kais"``.
    kwargs : keyword arguments
        Configuración de la ventana:

    auxiliar_qbits_number : kwargs, int
        Número de qubits auxiliares de la QPE (obligatorio).
    kaiser_alpha : kwargs, float
        :math:`\\alpha` de la ventana de Kaiser (obligatorio con Kaiser).

    Returns
    -------
    window_gate : polypus.Circuit
        Circuito que carga la ventana.
    last_control_change : bool
        ``True`` si la ventana usa ``j`` con signo (el último qubit auxiliar
        debe controlar :math:`U^{-2^{m-1}}`).
    """
    number_qubits = kwargs.get("auxiliar_qbits_number", None)
    if number_qubits is None:
        raise ValueError("auxiliar_qbits_number is None")

    if window_type in ["Cosine", "cosine", "cos"]:
        return cosine_window(number_qubits), True
    if window_type in ["Sine", "sine", "sin"]:
        return sine_window(number_qubits), False
    if window_type in ["Kaiser", "kaiser", "kais"]:
        kaiser_alpha = kwargs.get("kaiser_alpha", None)
        if kaiser_alpha is None:
            raise ValueError("kaiser_alpha not provided")
        return kaiser_window(number_qubits, kaiser_alpha), True
    raise ValueError(
        "Incorrect window_type provided. Only valid "
        "[Cosine, cosine, cos] for cosine window, "
        "[Sine, sine, sin] for sine window, "
        "[Kaiser, kaiser, kais] for Kaiser window"
    )
