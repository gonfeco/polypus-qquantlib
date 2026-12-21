"""
Clase CQPEAE: estimación de amplitud con la QPE clásica (con QFT) en Polypus.

Rediseño de ``QQuantLib/AE/ae_classical_qpe.py``. Dado un oráculo
:math:`\\mathcal{A}`, estima la **probabilidad** :math:`a` de medir el estado
``target`` en los qubits ``index`` de :math:`\\mathcal{A}|0\\rangle` con la
``CQPE`` (``polypus_qquantlib.PE.classical_qpe``) aplicada al operador de
Grover :math:`\\mathcal{G}` y con :math:`\\mathcal{A}|0\\rangle` como estado
inicial. Referencias:

    *Brassard, G., Hoyer, P., Mosca, M., & Tapp, A. (2000).
    Quantum amplitude amplification and estimation.
    AMS Contemporary Mathematics Series, 305.
    https://arxiv.org/abs/quant-ph/0005055v1*

    *Greenaway, S., Pol, W., & Sim, S. (2024). A case study against QSVT:
    assessment of quantum phase estimation improved by signal processing
    techniques. https://arxiv.org/abs/2404.01396*

De la fase a la probabilidad
----------------------------
:math:`\\mathcal{A}|0\\rangle` es combinación de dos autovectores de
:math:`\\mathcal{G}` con fases :math:`\\lambda` y :math:`1-\\lambda`, así que la
QPE da dos picos. Por el :math:`-1` global del Grover de QQuantLib,
:math:`a = \\cos^2(\\pi\\lambda)`. Cada medida :math:`\\lambda_i` se pliega a
:math:`[0, 1/2]` (:math:`\\min(\\lambda_i, 1-\\lambda_i)`, los dos picos dan la
misma :math:`a`) y da una estimación :math:`a_i = \\cos^2(\\pi\\lambda_i)`.

Precisión y confianza
---------------------
* Precisión: con ``m`` qubits auxiliares, si :math:`|\\lambda_i - \\lambda|
  \\leq 1/2^m` (distancia módulo 1) entonces :math:`|a_i - a| \\leq \\pi/2^m`
  (:math:`|da/d\\lambda| = \\pi|\\sin 2\\pi\\lambda| \\leq \\pi`). Se pasa ``m``
  (``auxiliar_qbits_number``) o la precisión sobre :math:`a` (``epsilon``),
  y entonces :math:`m = \\lceil \\log_2(\\pi/\\epsilon) \\rceil`.
* Confianza: la probabilidad de que una medida cumpla
  :math:`|\\lambda_i - \\lambda| \\leq 1/2^m` depende de la ventana. Con
  ``alpha=None`` se usan ``m`` qubits y se avisa de la probabilidad de éxito
  en el peor caso (Hadamard :math:`\\approx 8/\\pi^2 \\approx 0.81`, coseno y
  seno :math:`\\approx 0.91`, Kaiser según ``kaiser_alpha``), calculada al
  vuelo. Con ``alpha`` se añaden ``p`` qubits (la precisión sigue siendo
  :math:`1/2^m`), con las leyes asintóticas redondeadas hacia abajo:

  - Hadamard: :math:`p = \\lfloor \\log_2(1/\\alpha) \\rfloor`;
  - coseno y seno: :math:`p = \\lfloor \\log_2(1/\\alpha)/3 \\rfloor`;
  - Kaiser: :math:`p = \\lfloor \\log_2(\\log_2(1/\\alpha)) \\rfloor` (con un
    ``kaiser_alpha`` adecuado a ``p``; se respeta el del usuario).

Estimadores
-----------
Con los conteos de los ``shots`` se calculan la **moda** (el valor de
:math:`a` más frecuente; por defecto), la **mediana** y la **media**. ``ae`` es
el elegido con ``estimator``; los tres quedan en ``ae_mode``, ``ae_median`` y
``ae_mean``. La media se deja arrastrar por las colas de la distribución (su
sesgo no baja con los shots); la moda y la mediana no.

Intervalo: :math:`\\hat\\lambda = \\arccos(\\sqrt{\\hat a})/\\pi`,
:math:`[\\hat\\lambda - 1/2^m, \\hat\\lambda + 1/2^m]` recortado a
:math:`[0, 1/2]` y llevado a :math:`a` (``ae_l``, ``ae_u``; anchura
:math:`\\leq 2\\epsilon`). Con la moda y la mediana contiene :math:`a` con
probabilidad al menos :math:`1-\\alpha`; con la media no hay garantía.

Diferencias con el original:

* Simulador: ``infrastructure``, ``backend`` y ``run_kwargs`` en lugar de
  ``qpu``. Grover controlado con ``controlled_grover`` (solo controla las
  reflexiones). Sin ``mcz_qlm`` (se ignora).
* Entrada ``epsilon`` (alternativa a ``auxiliar_qbits_number``), ``alpha``
  (qubits extra) y ``estimator``; avisos con los qubits usados y la
  probabilidad de éxito.
* ``ae`` es la moda por defecto (el original usaba la media); el intervalo ya
  no es ``ae`` :math:`\\pm` ``max(2pi/2^m, std)``, que mezclaba un ángulo con
  una desviación típica de :math:`a`. Ya no existen ``epsilon_qpe`` ni
  ``epsilon_prob``; ``epsilon`` es la precisión efectiva
  :math:`\\pi/2^m`.
* ``theta`` es coherente con ``ae``: :math:`a = \\cos^2\\theta` (el original
  guardaba la media de :math:`\\theta`).
* ``shots >= 1`` siempre (no hay modo exacto).
* ``oracle_calls`` = shots :math:`\\cdot` (2(2^{m+p}-1)+1) y
  ``max_oracle_depth`` = 2(2^{m+p}-1)+1, el número de llamadas al oráculo
  del circuito (el original daba :math:`2^{m-1}+1`).

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time
import warnings

import numpy as np
import pandas as pd
import polypus

from polypus_qquantlib.AA.amplitude_amplification import controlled_grover, grover
from polypus_qquantlib.DL.data_loading import uniform_distribution
from polypus_qquantlib.PE.classical_qpe import CQPE
from polypus_qquantlib.PE.windows_pe import window_selector
from polypus_qquantlib.utils.circuit_tools import circuit_statistics
from polypus_qquantlib.utils.utils import check_list_type

__all__ = [
    "CQPEAE",
    "ae_estimators",
    "extra_qubits",
    "window_type",
    "worst_case_success_probability",
]

ESTIMATORS = ("mode", "median", "mean")


def window_type(window) -> str:
    """Tipo de ventana: ``"hadamard"``, ``"cosine"``, ``"sine"``, ``"kaiser"``
    o ``"custom"`` (un ``polypus.Circuit``)."""
    if window is None:
        return "hadamard"
    if isinstance(window, polypus.Circuit):
        return "custom"
    if window in ["Cosine", "cosine", "cos"]:
        return "cosine"
    if window in ["Sine", "sine", "sin"]:
        return "sine"
    if window in ["Kaiser", "kaiser", "kais"]:
        return "kaiser"
    raise ValueError(
        "window must be None, a polypus.Circuit or one of "
        "[Cosine, cosine, cos], [Sine, sine, sin], [Kaiser, kaiser, kais]"
    )


def extra_qubits(alpha: float, window) -> int:
    """Qubits extra ``p`` para una probabilidad de fallo ``alpha``.

    Leyes asintóticas redondeadas hacia abajo (``log`` en base 2):
    Hadamard :math:`\\lfloor\\log_2(1/\\alpha)\\rfloor`, coseno y seno
    :math:`\\lfloor\\log_2(1/\\alpha)/3\\rfloor`, Kaiser
    :math:`\\lfloor\\log_2(\\log_2(1/\\alpha))\\rfloor` (mínimo 0).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    kind = window_type(window)
    if kind == "hadamard":
        value = np.log2(1.0 / alpha)
    elif kind in ("cosine", "sine"):
        value = np.log2(1.0 / alpha) / 3.0
    elif kind == "kaiser":
        value = np.log2(max(np.log2(1.0 / alpha), 1.0))
    else:
        raise ValueError("alpha can not be used with a custom window circuit")
    return max(int(np.floor(value + 1e-12)), 0)


def worst_case_success_probability(
    window_state, signed: bool, m: int, n_theta: int = 33
) -> float:
    """Probabilidad de éxito de una medida de la QPE en el peor caso.

    Mínimo sobre la fase :math:`\\theta` de
    :math:`P(|\\lambda - \\theta| \\leq 1/2^m)` (distancia módulo 1), con la
    fórmula analítica de la QPE con ventana: si :math:`w_x` es la amplitud de
    la ventana para el exponente :math:`x`,
    :math:`P(y) = |\\sum_x w_x e^{2\\pi i x(\\theta - y/N)}|^2/N`. Es
    periódica en :math:`\\theta` con periodo :math:`1/N`, así que basta con
    recorrer un periodo.

    Parameters
    ----------
    window_state : numpy array
        Amplitudes de la ventana en los :math:`N = 2^{m+p}` estados
        (little-endian: el índice es el exponente, en complemento a dos si
        ``signed``).
    signed : bool
        ``True`` si el último auxiliar es el bit de signo
        (``last_control_change``).
    m : int
        Qubits que fijan la precisión :math:`1/2^m`.
    n_theta : int
        Puntos del periodo que se recorren.
    """
    w = np.asarray(window_state, dtype=complex)
    n_states = len(w)
    x = np.arange(n_states)
    if signed:
        x = np.where(x < n_states // 2, x, x - n_states)
    lam = np.arange(n_states) / n_states
    worst = 1.0
    for theta in 0.3 + np.linspace(0.0, 1.0, n_theta) / n_states:
        prob = np.abs(np.fft.fft(w * np.exp(2j * np.pi * x * theta))) ** 2 / n_states
        distance = np.abs((lam - theta + 0.5) % 1.0 - 0.5)
        worst = min(worst, prob[distance <= 1.0 / 2**m + 1e-12].sum())
    return float(worst)


def ae_estimators(pdf) -> dict:
    """Moda, mediana y media de :math:`a` a partir de una distribución de la QPE.

    Cada valor de ``lambda`` se pliega a :math:`[0, 1/2]`
    (:math:`\\min(\\lambda, 1-\\lambda)`) y da :math:`a = \\cos^2(\\pi\\lambda)`;
    las probabilidades de :math:`\\lambda` y :math:`1-\\lambda` se suman.

    Parameters
    ----------
    pdf : pandas DataFrame
        Columnas ``lambda`` y ``Probability`` (conteos normalizados o
        probabilidades), por ejemplo el ``result`` de una ``CQPE``.

    Returns
    -------
    dict
        ``"mode"``: el valor de :math:`a` más probable (en un empate, el
        mayor); ``"median"``: la mediana ponderada; ``"mean"``: la media.
    """
    lam_90 = np.minimum(pdf["lambda"].values, 1.0 - pdf["lambda"].values)
    dist = (
        pd.DataFrame({"lambda_90": lam_90, "Probability": pdf["Probability"].values})
        .groupby("lambda_90", as_index=False)["Probability"].sum()
        .sort_values("lambda_90")
        .reset_index(drop=True)
    )
    prob = dist["Probability"].values / dist["Probability"].sum()
    a_values = np.cos(np.pi * dist["lambda_90"].values) ** 2
    # Moda (argmax da el primero: el de menor lambda_90, es decir, mayor a)
    mode = a_values[np.argmax(prob)]
    # Mediana ponderada: a ordenado de menor a mayor
    order = np.argsort(a_values)
    cumulative = np.cumsum(prob[order])
    median = a_values[order][np.searchsorted(cumulative, 0.5 - 1e-12)]
    mean = prob @ a_values
    return {"mode": float(mode), "median": float(median), "mean": float(mean)}


class CQPEAE:
    """
    Estimación de amplitud con la QPE clásica (con QFT).

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\\mathcal{A}` con el que se construye el operador de
        Grover.
    target : list of ints
        Estado cuya probabilidad se estima (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``.
    kwargs : dictionary
        Configuración del algoritmo:

    auxiliar_qbits_number : kwargs, int
        Número ``m`` de qubits que fija la precisión (:math:`1/2^m` en la
        fase, :math:`\\pi/2^m` en :math:`a`). Se pasa este o ``epsilon``,
        nunca los dos.
    epsilon : kwargs, float
        Precisión buscada sobre :math:`a`: se usa
        :math:`m = \\lceil\\log_2(\\pi/\\epsilon)\\rceil` (con aviso).
    alpha : kwargs, float
        Probabilidad de fallo buscada (``None`` por defecto). Con ``None`` se
        usan ``m`` qubits y se avisa de la probabilidad de éxito en el peor
        caso; con un valor se añaden ``p`` qubits (con aviso) según la
        ventana (ver ``extra_qubits``). No admite una ventana propia
        (``polypus.Circuit``).
    window : kwargs, None, str o polypus.Circuit
        Ventana de la QPE (ver ``polypus_qquantlib.PE.windows_pe``). ``None``:
        Hadamard. Un ``polypus.Circuit`` debe tener ``m`` qubits y requiere
        ``last_control_change``.
    kaiser_alpha : kwargs, float
        Parámetro de la ventana de Kaiser (obligatorio con ella). Se respeta
        aunque no sea el adecuado para los qubits extra (con aviso).
    last_control_change : kwargs, bool
        Solo con una ventana propia (ver ``CQPE``).
    shots : kwargs, int
        Medidas del circuito (``>= 1``). Por defecto 100.
    estimator : kwargs, str
        Valor que se devuelve en ``ae``: ``"mode"`` (por defecto),
        ``"median"`` o ``"mean"``.
    infrastructure : kwargs, str
        Infraestructura de Polypus. Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus. Por defecto ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``seed``...).

    Attributes
    ----------
    auxiliar_qbits_number : int
        ``m``, qubits de precisión.
    extra_qbits_number : int
        ``p``, qubits extra por ``alpha`` (0 si ``alpha`` es ``None``).
    epsilon : float
        Precisión efectiva sobre :math:`a`, :math:`\\pi/2^m`.
    success_probability : float or None
        Con ``alpha=None``: probabilidad de éxito de una medida en el peor
        caso (calculada al vuelo).
    ae, ae_l, ae_u : float
        Estimación (según ``estimator``) e intervalo.
    ae_mode, ae_median, ae_mean : float
        Los tres estimadores.
    theta : float
        Ángulo con :math:`a = \\cos^2\\theta` para ``ae``.
    final_results : pandas DataFrame
        Distribución medida de la CQPE con ``lambda``, ``lambda_90``
        (plegada a :math:`[0, 1/2]`), ``theta_90`` y ``a``.
    cqpe : CQPE
        Objeto de la QPE ejecutada.
    """

    def __init__(self, oracle: polypus.Circuit, target: list, index: list, **kwargs):
        self._oracle = oracle
        self._target = check_list_type(target, int)
        self._index = check_list_type(index, int)
        self.kwargs = kwargs

        # Dónde se ejecuta el circuito
        self.infrastructure = kwargs.get("infrastructure", "local")
        self.backend = kwargs.get("backend", "polypus")
        self.run_kwargs = dict(kwargs.get("run_kwargs", None) or {})

        # Shots (siempre >= 1 en los AE)
        self.shots = kwargs.get("shots", 100)
        if isinstance(self.shots, (bool, np.bool_)) or self.shots is None or \
                int(self.shots) != self.shots or int(self.shots) < 1:
            raise ValueError(
                f"AE algorithms need an integer shots >= 1 (received {self.shots!r})"
            )
        self.shots = int(self.shots)

        # Estimador
        self.estimator = kwargs.get("estimator", "mode")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")

        # Ventana
        self.window = kwargs.get("window", None)
        self.window_kind = window_type(self.window)
        self.kaiser_alpha = kwargs.get("kaiser_alpha", None)
        if self.window_kind == "kaiser" and self.kaiser_alpha is None:
            raise ValueError("kaiser_alpha not provided")

        # Precisión: m o epsilon (nunca los dos)
        m_aux = kwargs.get("auxiliar_qbits_number", None)
        epsilon = kwargs.get("epsilon", None)
        if (m_aux is None) == (epsilon is None):
            raise ValueError(
                "Provide auxiliar_qbits_number OR epsilon (one of them, not both)"
            )
        if epsilon is not None:
            if not 0 < epsilon:
                raise ValueError("epsilon must be > 0")
            m_aux = max(int(np.ceil(np.log2(np.pi / epsilon) - 1e-12)), 1)
            warnings.warn(
                f"CQPEAE: epsilon = {epsilon:g} on a needs "
                f"auxiliar_qbits_number = {m_aux} (precision pi/2^{m_aux} = "
                f"{np.pi / 2**m_aux:.3e}).",
                UserWarning,
                stacklevel=2,
            )
        self.alpha = kwargs.get("alpha", None)
        if self.alpha is not None and not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        # Setter: valida m y calcula epsilon, p y la probabilidad de éxito
        self._auxiliar_qbits_number = None
        self._set_auxiliar_qbits_number(m_aux, stacklevel=3)

        # Operadores de Grover
        self._build_grover()

        # Resultados
        self.cqpe = None
        self.final_results = None
        self.theta = None
        self.ae = None
        self.ae_l = None
        self.ae_u = None
        self.ae_mode = None
        self.ae_median = None
        self.ae_mean = None
        self.circuit_statistics = None
        self.run_time = None
        self.oracle_calls = None
        self.max_oracle_depth = None
        self.schedule_pdf = None
        self.quantum_times = []
        self.quantum_time = None

    #####################################################################
    @property
    def oracle(self):
        """Oráculo :math:`\\mathcal{A}`."""
        return self._oracle

    @oracle.setter
    def oracle(self, value):
        self._oracle = value
        self._build_grover()

    @property
    def target(self):
        """Estado objetivo (bit más significativo primero)."""
        return self._target

    @target.setter
    def target(self, value):
        self._target = check_list_type(value, int)
        self._build_grover()

    @property
    def index(self):
        """Qubits del registro objetivo."""
        return self._index

    @index.setter
    def index(self, value):
        self._index = check_list_type(value, int)
        self._build_grover()

    @property
    def auxiliar_qbits_number(self):
        """Qubits ``m`` que fijan la precisión. Al cambiarlo se recalculan
        ``epsilon``, ``extra_qbits_number`` y ``success_probability``."""
        return self._auxiliar_qbits_number

    @auxiliar_qbits_number.setter
    def auxiliar_qbits_number(self, value):
        self._set_auxiliar_qbits_number(value, stacklevel=3)

    #####################################################################
    def _set_auxiliar_qbits_number(self, m_aux, stacklevel):
        """Valida ``m`` y calcula ``epsilon``, ``p`` y la probabilidad de éxito."""
        if isinstance(m_aux, (bool, np.bool_)) or int(m_aux) != m_aux or m_aux < 1:
            raise ValueError("auxiliar_qbits_number must be an integer >= 1")
        m_aux = int(m_aux)
        if self.window_kind == "custom" and self.window.num_qubits != m_aux:
            raise ValueError(
                "The window circuit must have auxiliar_qbits_number qubits"
            )
        self._auxiliar_qbits_number = m_aux
        self.epsilon = np.pi / 2**m_aux
        self.success_probability = None
        if self.alpha is None:
            self.extra_qbits_number = 0
            self.success_probability = worst_case_success_probability(
                *self._window_state(m_aux), m_aux
            )
            message = (
                "CQPEAE: alpha not provided. With the "
                f"{self.window_kind} window and {m_aux} auxiliary qubits the "
                "success probability of one measurement is >= "
                f"{self.success_probability:.3f} (alpha = "
                f"{1 - self.success_probability:.3f})."
            )
        else:
            self.extra_qbits_number = extra_qubits(self.alpha, self.window)
            message = (
                f"CQPEAE: alpha = {self.alpha:g} with the {self.window_kind} "
                f"window: {self.extra_qbits_number} extra auxiliary qubits "
                f"({m_aux + self.extra_qbits_number} in total)."
            )
            if self.window_kind == "kaiser":
                message += (
                    f" The kaiser_alpha provided ({self.kaiser_alpha:g}) is "
                    "used; the number of extra qubits assumes a kaiser_alpha "
                    f"suited to {self.extra_qbits_number} extra qubits."
                )
        warnings.warn(message, UserWarning, stacklevel=stacklevel)

    def _build_grover(self):
        self._grover_oracle = grover(self.oracle, self.target, self.index)
        self._controlled_grover = controlled_grover(self.oracle, self.target, self.index)

    def _window_state(self, n_qubits: int):
        """Amplitudes de la ventana con ``n_qubits`` y si es con signo."""
        if self.window_kind == "hadamard":
            circuit, signed = uniform_distribution(n_qubits), False
        elif self.window_kind == "custom":
            circuit = self.window
            signed = self.kwargs.get("last_control_change", None)
            if signed is None:
                raise ValueError(
                    "If you provide a window circuit, the last_control_change "
                    "key CAN NOT BE NONE"
                )
        else:
            circuit, signed = window_selector(
                self.window,
                auxiliar_qbits_number=n_qubits,
                kaiser_alpha=self.kaiser_alpha,
            )
        return np.asarray(polypus.statevector(circuit)), bool(signed)

    def _interval(self, ae: float):
        """Intervalo de :math:`a` para :math:`\\hat\\lambda \\pm 1/2^m`."""
        lam = np.arccos(np.sqrt(np.clip(ae, 0.0, 1.0))) / np.pi
        delta = 1.0 / 2**self.auxiliar_qbits_number
        ae_l = 0.0 if lam + delta >= 0.5 else np.cos(np.pi * (lam + delta)) ** 2
        ae_u = 1.0 if lam - delta <= 0.0 else np.cos(np.pi * (lam - delta)) ** 2
        return float(ae_l), float(ae_u)

    def run(self):
        """Ejecuta la QPE y calcula los estimadores de :math:`a`.

        Returns
        -------
        float
            ``ae``, el estimador elegido con ``estimator``.
        """
        start = time.time()
        self.quantum_times = []
        n_aux = self.auxiliar_qbits_number + self.extra_qbits_number

        cqpe_kwargs = {
            "initial_state": self.oracle,
            "unitary_operator": self._grover_oracle,
            "controlled_unitary_operator": self._controlled_grover,
            "auxiliar_qbits_number": n_aux,
            "shots": self.shots,
            "complete": False,
            "infrastructure": self.infrastructure,
            "backend": self.backend,
            "run_kwargs": self.run_kwargs,
        }
        if self.window is not None:
            cqpe_kwargs["window"] = self.window
            if self.window_kind == "kaiser":
                cqpe_kwargs["kaiser_alpha"] = self.kaiser_alpha
            if self.window_kind == "custom":
                cqpe_kwargs["last_control_change"] = self.kwargs.get(
                    "last_control_change", None)
        self.cqpe = CQPE(**cqpe_kwargs)
        self.cqpe.run()

        stats = circuit_statistics(self.cqpe.circuit)
        stats.update({"n_shots": self.shots})
        self.circuit_statistics = {"CQPEAE": stats}

        # Fase plegada a [0, 1/2] y probabilidad
        results = self.cqpe.result.copy()
        results["lambda_90"] = np.minimum(results["lambda"], 1.0 - results["lambda"])
        results["theta_90"] = np.pi * results["lambda_90"]
        results["a"] = np.cos(results["theta_90"]) ** 2
        self.final_results = results

        estimates = ae_estimators(results)
        self.ae_mode = estimates["mode"]
        self.ae_median = estimates["median"]
        self.ae_mean = estimates["mean"]
        self.ae = estimates[self.estimator]
        self.theta = float(np.arccos(np.sqrt(np.clip(self.ae, 0.0, 1.0))))
        self.ae_l, self.ae_u = self._interval(self.ae)

        # Llamadas al oráculo: A, y 2 por cada una de las 2^n - 1 aplicaciones de G
        self.max_oracle_depth = 2 * (2**n_aux - 1) + 1
        self.oracle_calls = self.shots * self.max_oracle_depth
        self.quantum_times = list(self.cqpe.quantum_times)
        self.quantum_time = sum(self.quantum_times)
        self.schedule_pdf = pd.DataFrame(
            {"m_k": [2**n_aux - 1], "shots": [self.shots]}
        )
        self.run_time = time.time() - start
        return self.ae
