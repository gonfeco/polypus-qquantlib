"""
Clase MCAE (Monte Carlo Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/montecarlo_ae.py``. Es la versión más sencilla de la
estimación de amplitud: se ejecuta el oráculo :math:`\\mathcal{A}` ``shots``
veces, se mide el registro ``index`` y la estimación de la probabilidad
:math:`a` de ``target`` es la frecuencia observada,

.. math::
    \\hat{a} = \\dfrac{\\text{aciertos}}{N}.

No se usan operadores de Grover (todas las medidas son con :math:`k = 0`), así
que el error escala como :math:`1/\\sqrt{N}` (límite clásico). Sirve como
referencia para comparar los demás algoritmos (benchmarks).

Intervalo de Chernoff-Hoeffding con probabilidad de fallo :math:`\\alpha`
(``alpha``, como en los demás algoritmos):

.. math::
    [\\max(0, \\hat{a} - \\epsilon),\\, \\min(1, \\hat{a} + \\epsilon)], \\qquad
    \\epsilon = \\sqrt{\\dfrac{1}{2N}\\ln\\dfrac{2}{\\alpha}},

que contiene :math:`a` con probabilidad al menos :math:`1-\\alpha`.

Configuración (terna ``epsilon``, ``alpha``, ``shots``, como en los demás AE):
fijado ``alpha``, ``shots`` y ``epsilon`` se determinan mutuamente, así que se
da **uno de los dos** (con los dos, o ninguno, ``ValueError``):

* ``shots`` y ``alpha``: ``epsilon`` es la precisión alcanzable,
  :math:`\\epsilon = \\sqrt{\\ln(2/\\alpha)/(2N)}`.
* ``epsilon`` y ``alpha``: se usan
  :math:`N = \\lceil \\ln(2/\\alpha)/(2\\epsilon^2) \\rceil` shots. ``epsilon``
  guarda el valor pedido; el intervalo usa la semianchura de los :math:`N`
  shots, que por el redondeo es algo menor (o igual).

``shots``, ``epsilon`` y ``alpha`` son propiedades: asignar ``shots`` recalcula
``epsilon`` y al revés; al cambiar ``alpha`` se mantiene el dato dado (el
último asignado de ``shots``/``epsilon``) y se recalcula el otro.

Diferencias con el original:

* Simulador: ``infrastructure``, ``backend`` y ``run_kwargs`` (argumentos de
  ``polypus.run_quantum_circuit``, p. ej. ``seed``) en lugar de ``qpu``. Se
  mide con ``measure_hits`` (sin modo exacto).
* ``shots`` debe ser un entero ``>= 1`` (con 0 el original dividía por cero).
  Ya no tiene valor por defecto (era 100): hay que dar ``shots`` o
  ``epsilon``.
* **Intervalo:** el original usaba :math:`\\hat{a} \\pm 2/\\sqrt{N}`, sin
  parámetro de confianza (por Hoeffding equivale a :math:`\\alpha = 2e^{-8}
  \\approx 6.7 \\cdot 10^{-4}`). El port usa el intervalo de Chernoff-Hoeffding
  con el ``alpha`` del usuario (por defecto 0.05, como IQAE).
* ``quantum_times`` se vacía al empezar ``run``: en el original se acumulaba
  entre ejecuciones y ``quantum_time`` sumaba las anteriores.
* Se rellenan ``schedule`` (``{0: shots}``) y ``circuit_statistics``
  (``{0: estadísticas del oráculo + n_shots}``), como en los demás AE; el
  original los dejaba vacíos.
* ``run_time`` es el tiempo total de ``run`` (en el original era solo el de la
  ejecución cuántica).
* No hay ``mcz_qlm`` (no se usan operadores de Grover): si se pasa, se ignora.
  Se eliminan los atributos ``theta``, ``theta_l`` y ``theta_u``, que el
  original no usaba.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import pandas as pd
import polypus

from polypus_qquantlib.utils.circuit_tools import circuit_statistics
from polypus_qquantlib.utils.data_extracting import measure_hits
from polypus_qquantlib.utils.utils import check_list_type

__all__ = ["MCAE"]


class MCAE:
    """
    Monte Carlo Amplitude Estimation (MCAE).

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\\mathcal{A}`.
    target : list of ints
        Estado cuya probabilidad se estima (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target`` (puede ser
        un subconjunto).
    kwargs : dictionary
        Configuración:

    infrastructure : kwargs, str
        Infraestructura de Polypus (``"local"``, ``"cunqa"``, ``"qmio"``).
        Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus. Por defecto ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``seed``...).
    shots : kwargs, int
        Número de medidas (``>= 1``). Se da este o ``epsilon``.
    epsilon : kwargs, float
        Semianchura deseada del intervalo sobre :math:`a` (``> 0``); fija
        ``shots``. Se da este o ``shots``.
    alpha : kwargs, float
        Probabilidad de fallo del intervalo, en :math:`(0, 1)`. Por defecto
        0.05.
    """

    def __init__(self, oracle: polypus.Circuit, target: list, index: list, **kwargs):
        # Setting attributes
        self._oracle = oracle
        self._target = check_list_type(target, int)
        self._index = check_list_type(index, int)

        # Dónde se ejecutan los circuitos
        self.infrastructure = kwargs.get("infrastructure", "local")
        self.backend = kwargs.get("backend", "polypus")
        self.run_kwargs = dict(kwargs.get("run_kwargs", None) or {})

        # Terna epsilon, alpha, shots: shots O epsilon (nunca los dos)
        shots = kwargs.get("shots", None)
        epsilon = kwargs.get("epsilon", None)
        if (shots is None) == (epsilon is None):
            raise ValueError("Provide shots OR epsilon (one of them, not both)")
        alpha = kwargs.get("alpha", 0.05)
        self._check_alpha(alpha)
        self._alpha = alpha
        self._shots = None
        self._epsilon = None
        self._given = None  # "shots" o "epsilon": el dato de entrada
        if shots is not None:
            self.shots = shots
        else:
            self.epsilon = epsilon

        # Resultados
        self.ae_l = None
        self.ae_u = None
        self.ae = None
        self.circuit_statistics = {}
        self.time_pdf = None
        self.run_time = None
        self.schedule = {}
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

    @property
    def target(self):
        """Estado objetivo (bit más significativo primero)."""
        return self._target

    @target.setter
    def target(self, value):
        self._target = check_list_type(value, int)

    @property
    def index(self):
        """Qubits del registro objetivo."""
        return self._index

    @index.setter
    def index(self, value):
        self._index = check_list_type(value, int)

    @property
    def shots(self):
        """Número de medidas :math:`N`. Asignarlo recalcula ``epsilon``."""
        return self._shots

    @shots.setter
    def shots(self, value):
        self._check_shots(value)
        self._shots = int(value)
        self._given = "shots"
        self._epsilon = MCAE.chebysev_bound(self._shots, self._alpha)

    @property
    def epsilon(self):
        """Semianchura del intervalo. Si se dio ``shots``, la alcanzable
        con esos shots; si se dio ``epsilon``, la pedida. Asignarlo
        recalcula ``shots``."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value):
        self._check_epsilon(value)
        self._epsilon = value
        self._given = "epsilon"
        self._shots = MCAE.shots_for_epsilon(value, self._alpha)

    @property
    def alpha(self):
        """Probabilidad de fallo. Asignarla recalcula el dato derivado
        (``epsilon`` si se dio ``shots``, ``shots`` si se dio ``epsilon``)."""
        return self._alpha

    @alpha.setter
    def alpha(self, value):
        self._check_alpha(value)
        self._alpha = value
        if self._given == "shots":
            self.shots = self._shots
        else:
            self.epsilon = self._epsilon

    @staticmethod
    def _check_epsilon(epsilon):
        if isinstance(epsilon, (bool, np.bool_)) or not epsilon > 0:
            raise ValueError(f"epsilon must be > 0 (received {epsilon!r})")

    @staticmethod
    def _check_shots(shots):
        if isinstance(shots, (bool, np.bool_)) or int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be an integer >= 1 (received {shots!r})")

    @staticmethod
    def _check_alpha(alpha):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1) (received {alpha!r})")

    @staticmethod
    def chebysev_bound(n_samples: int, alpha: float):
        """Semianchura del intervalo de Chernoff-Hoeffding.

        .. math::
            \\epsilon = \\sqrt{\\dfrac{1}{2N}\\ln\\left(\\dfrac{2}{\\alpha}\\right)}

        (El nombre es el de la misma función en IQAE y RQAE.)

        Parameters
        ----------
        n_samples : int
            Número de muestras :math:`N`.
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        float
        """
        return np.sqrt(1 / (2 * n_samples) * np.log(2 / alpha))

    @staticmethod
    def shots_for_epsilon(epsilon: float, alpha: float):
        """Shots mínimos para una semianchura ``epsilon`` con fallo ``alpha``.

        .. math::
            N = \\left\\lceil \\dfrac{1}{2\\epsilon^2}
            \\ln\\left(\\dfrac{2}{\\alpha}\\right) \\right\\rceil

        (Inversa de ``chebysev_bound``: ``chebysev_bound(N, alpha) <= epsilon``.)

        Parameters
        ----------
        epsilon : float
            Semianchura deseada (``> 0``).
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        int
        """
        n_samples = np.log(2 / alpha) / (2 * epsilon**2)
        # Tolerancia relativa para que un N exacto no suba en uno por redondeo
        return max(int(np.ceil(n_samples * (1 - 1e-12))), 1)

    #####################################################################
    def run(self):
        """Mide el oráculo ``shots`` veces y estima la probabilidad de ``target``.

        Returns
        -------
        float
            Estimación :math:`\\hat{a}` (frecuencia de ``target``). Rellena
            también ``ae_l`` y ``ae_u`` (intervalo de Chernoff-Hoeffding con
            ``alpha`` para los ``shots`` usados, recortado a :math:`[0, 1]`), ``schedule``, ``schedule_pdf``,
            ``circuit_statistics``, ``oracle_calls`` (= ``shots``),
            ``max_oracle_depth`` (= 1), ``run_time`` y ``quantum_time``.
        """
        shots = self.shots
        start = time.time()
        self.quantum_times = []

        # Measurements on the oracle
        quantum_start = time.time()
        hits = measure_hits(
            self.oracle,
            self.target,
            self.index,
            shots,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **self.run_kwargs,
        )
        self.quantum_times.append(time.time() - quantum_start)

        self.ae = hits / shots
        # Semianchura de los shots usados (<= epsilon pedido si se dio epsilon)
        half_width = MCAE.chebysev_bound(shots, self.alpha)
        self.ae_l = max(0.0, self.ae - half_width)
        self.ae_u = min(1.0, self.ae + half_width)

        self.schedule = {0: shots}
        stats = circuit_statistics(self.oracle)
        stats["n_shots"] = shots
        self.circuit_statistics = {0: stats}
        self.schedule_pdf = pd.DataFrame([[0, shots]], columns=["m_k", "shots"])
        self.oracle_calls = np.sum(
            self.schedule_pdf["shots"] * (2 * self.schedule_pdf["m_k"] + 1)
        )
        self.max_oracle_depth = np.max(2 * self.schedule_pdf["m_k"] + 1)
        self.quantum_time = sum(self.quantum_times)
        self.run_time = time.time() - start
        return self.ae
