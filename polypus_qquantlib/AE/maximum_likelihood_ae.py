"""
Clase MLAE (Maximum Likelihood Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/maximum_likelihood_ae.py``. Dado un oráculo
:math:`\\mathcal{O}`, estima la **probabilidad** :math:`a = \\sin^2\\theta` de
medir el estado ``target`` en los qubits ``index`` de
:math:`\\mathcal{O}|0\\rangle`, según:

    *Suzuki, Y., Uno, S., Raymond, R., Tanaka, T., Onodera, T., & Yamamoto, N.
    Amplitude estimation without phase estimation
    Quantum Information Processing, 19(2), 2020
    arXiv: quant-ph/1904.10246v2*

Para cada par :math:`(m_k, n_k)` del schedule se mide
:math:`\\mathcal{G}^{m_k}\\mathcal{O}|0\\rangle` :math:`n_k` veces y se cuentan
los aciertos :math:`h_k`; :math:`\\theta` se obtiene maximizando la
verosimilitud conjunta.

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
* ``h_k`` se redondea (``round``) en lugar de truncarse (``int``).
* Cada paso se mide con los ``n_k`` shots que le asigna el schedule
  (``measure_hits``): no hay modo exacto y ``h_k`` son las cuentas reales.
  Pasar ``exact`` da ``ValueError``.
* El refinado de ``scipy.optimize.brute`` se hace con L-BFGS-B acotado al
  dominio de :math:`\\theta` (en el original, ``fmin`` podía salirse).
* Si un ``m_k`` se repite en el schedule, ``circuit_statistics`` acumula
  ``n_shots`` y ``h_k`` en vez de sobrescribirlos.
* No hay ``mcz_qlm``: la puerta multicontrolada siempre se construye con el
  multiplexor (ver ``polypus_qquantlib.AA``). Si se pasa, se ignora.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time
from functools import partial

import numpy as np
import pandas as pd
import polypus
import scipy.optimize as so

from polypus_qquantlib.AA.amplitude_amplification import grover
from polypus_qquantlib.AE.mlae_utils import cost_function, likelihood, log_likelihood
from polypus_qquantlib.utils.circuit_tools import circuit_statistics
from polypus_qquantlib.utils.data_extracting import measure_hits
from polypus_qquantlib.utils.utils import (
    check_list_type,
    load_qn_gate,
)

__all__ = ["MLAE"]


class MLAE:
    """
    Maximum Likelihood Quantum Amplitude Estimation (MLAE).

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\\mathcal{O}` con el que se construye el operador de
        Grover.
    target : list of ints
        Estado cuya probabilidad se estima (bit más significativo primero).
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``.
    kwargs : dictionary
        Configuración del algoritmo:

    infrastructure : kwargs, str
        Infraestructura de Polypus (``"local"``, ``"cunqa"``, ``"qmio"``).
        Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus (``"polypus"``, ``"aer"``...). Por defecto
        ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``n_qpus``,
        ``seed``...). Si incluye ``seed``, el paso ``i`` del schedule usa
        ``seed + i`` para que los pasos no compartan la misma secuencia
        aleatoria.
    schedule : kwargs, list of two lists
        ``[m_k, n_k]``: aplicaciones del operador de Grover y shots de cada
        paso (``m_k >= 0``, ``n_k >= 1``). Por defecto, lineal:
        ``m_k = 0..9`` con 100 shots. Cada circuito se mide exactamente
        ``n_k`` veces en la infraestructura elegida.
    optimizer : kwargs
        Optimizador alternativo, que recibe una función de una variable. Se
        guarda en ``self.optimizer`` pero ``run`` siempre usa
        ``self.brute_force``: para usar otro optimizador hay que llamar a
        ``mlae(schedule, optimizer)`` y tratar su resultado, cuyo formato
        depende del optimizador.
    delta : kwargs, float
        Margen para no evaluar en :math:`\\theta = 0` ni :math:`\\pi/2`, donde
        la log-verosimilitud tiene ``log(0)``. Por defecto ``1e-6``.
    ns : kwargs, int
        Puntos de la malla de ``scipy.optimize.brute``. Por defecto 1000.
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
        if "exact" in kwargs:
            raise ValueError(
                "MLAE has no exact mode: each step is measured with the n_k "
                "shots of the schedule"
            )

        # delta para evitar los extremos 0 y pi/2 de theta
        self.delta = kwargs.get("delta", 1.0e-6)
        # ns para el optimizador por fuerza bruta
        self.ns = kwargs.get("ns", 1000)

        # Schedule
        self.m_k = None
        self.n_k = None
        schedule = kwargs.get("schedule", None)
        if schedule is None:
            self.set_linear_schedule(10, 100)
        else:
            self.schedule = schedule

        # Operador de Grover
        self._grover_oracle = grover(self._oracle, self.target, self.index)

        # Optimización
        self.theta_domain = [(0 + self.delta, 0.5 * np.pi - self.delta)]
        self.brute_force = lambda x: so.brute(
            func=x, ranges=self.theta_domain, Ns=self.ns, finish=self._bounded_finish
        )
        self.optimizer = kwargs.get("optimizer", self.brute_force)

        # Resultados
        self.h_k = None
        self.partial_cost_function = None
        self.theta = None
        self.ae = None
        self.circuit_statistics = None
        self.time_pdf = None
        self.optimizer_time = None
        self.run_time = None
        self.ae_l = None
        self.ae_u = None
        self.schedule_pdf = None
        self.oracle_calls = None
        self.max_oracle_depth = None
        self.quantum_times = []
        self.quantum_time = None

    #####################################################################
    @property
    def oracle(self):
        """Oráculo :math:`\\mathcal{O}`."""
        return self._oracle

    @oracle.setter
    def oracle(self, value):
        self._oracle = value
        self._grover_oracle = grover(self.oracle, self.target, self.index)

    @property
    def target(self):
        """Estado objetivo (bit más significativo primero)."""
        return self._target

    @target.setter
    def target(self, value):
        self._target = check_list_type(value, int)
        self._grover_oracle = grover(self.oracle, self.target, self.index)

    @property
    def index(self):
        """Qubits del registro objetivo."""
        return self._index

    @index.setter
    def index(self, value):
        self._index = check_list_type(value, int)
        self._grover_oracle = grover(self.oracle, self.target, self.index)

    @property
    def schedule(self):
        """Schedule ``[m_k, n_k]`` como array de forma (2, n)."""
        return self._schedule

    @schedule.setter
    def schedule(self, value):
        x_ = self._check_schedule(value)
        self._schedule = x_
        self.m_k = self.schedule[0]
        self.n_k = self.schedule[1]

    #####################################################################
    @staticmethod
    def _check_schedule(schedule) -> np.ndarray:
        x_ = check_list_type(schedule, int)
        if x_.ndim != 2 or x_.shape[0] != 2:
            raise ValueError("The shape of the schedule must be (2,n)")
        if np.any(x_[0] < 0):
            raise ValueError("m_k must be >= 0")
        if np.any(x_[1] < 1):
            raise ValueError("n_k must be >= 1")
        return x_

    def _bounded_finish(self, func, x0, args=()):
        """Refinado final de ``brute`` sin salir de ``theta_domain``."""
        return so.minimize(
            func, x0, args=args, method="L-BFGS-B", bounds=self.theta_domain
        )

    def set_linear_schedule(self, n_t: int, n_s: int):
        """Schedule lineal: ``m_k = 0, 1, ..., n_t - 1`` con ``n_s`` medidas cada uno.

        Parameters
        ----------
        n_t : int
            Número de pasos del schedule.
        n_s : int
            Medidas para cada ``m_k``.
        """
        x_ = np.arange(n_t)
        y_ = [n_s] * n_t
        self.schedule = [x_, y_]

    def set_exponential_schedule(self, n_t: int, n_s: int):
        """Schedule exponencial: ``m_k = 2**0, ..., 2**(n_t - 1)`` con ``n_s`` medidas.

        Parameters
        ----------
        n_t : int
            Número de pasos del schedule.
        n_s : int
            Medidas para cada ``m_k``.
        """
        x_ = 2 ** np.arange(n_t)
        y_ = [n_s] * n_t
        self.schedule = [x_, y_]

    def run_step(self, m_k: int, n_k: int, seed=None):
        """Ejecuta un paso del MLAE: mide :math:`\\mathcal{G}^{m_k}\\mathcal{O}|0\\rangle`.

        Parameters
        ----------
        m_k : int
            Aplicaciones del operador de Grover.
        n_k : int
            Número de shots del paso.
        seed : int, optional
            Semilla para este paso (sustituye a la de ``run_kwargs``).

        Returns
        -------
        h_k : int
            Aciertos: veces que se midió el estado objetivo en ``n_k`` shots.
        circuit : polypus.Circuit
            Circuito ejecutado (sin medidas).
        """
        m_k = int(m_k)
        n_k = int(n_k)
        circuit = polypus.Circuit(self.oracle.num_qubits)
        circuit.compose(self.oracle)
        circuit.compose(load_qn_gate(self._grover_oracle, m_k))

        run_kwargs = dict(self.run_kwargs)
        if seed is not None:
            run_kwargs["seed"] = int(seed)
        start = time.time()
        h_k = measure_hits(
            circuit,
            self.target,
            self.index,
            n_k,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **run_kwargs,
        )
        end = time.time()
        self.quantum_times.append(end - start)
        return h_k, circuit

    @staticmethod
    def likelihood(theta: float, m_k: int, n_k: int, h_k: int) -> float:
        """Ver :func:`polypus_qquantlib.AE.mlae_utils.likelihood`."""
        return likelihood(theta, m_k, n_k, h_k)

    @staticmethod
    def log_likelihood(theta: float, m_k: int, n_k: int, h_k: int) -> float:
        """Ver :func:`polypus_qquantlib.AE.mlae_utils.log_likelihood`."""
        return log_likelihood(theta, m_k, n_k, h_k)

    @staticmethod
    def cost_function(angle: float, m_k: list, n_k: list, h_k: list) -> float:
        """Ver :func:`polypus_qquantlib.AE.mlae_utils.cost_function`."""
        return cost_function(angle, m_k, n_k, h_k)

    def run_schedule(self, schedule):
        """Ejecuta ``run_step`` para cada par ``(m_k, n_k)`` del schedule.

        Rellena ``self.circuit_statistics``: un diccionario ``m_k`` ->
        estadísticas del circuito más ``n_shots`` y ``h_k``. Si un ``m_k`` se
        repite, ``n_shots`` y ``h_k`` se suman.

        Parameters
        ----------
        schedule : list of two lists
            ``[m_k, n_k]``.

        Returns
        -------
        h_k : np.ndarray
            Aciertos de cada paso.
        """
        self.circuit_statistics = {}
        schedule_ = self._check_schedule(schedule)
        m_k = schedule_[0]
        n_k = schedule_[1]
        h_k = np.zeros(len(m_k), dtype=int)
        seed = self.run_kwargs.get("seed", None)
        for i, _ in enumerate(m_k):
            step_seed = None if seed is None else seed + i
            h_k[i], circuit = self.run_step(m_k[i], n_k[i], seed=step_seed)
            m_ = int(m_k[i])
            if m_ in self.circuit_statistics:
                stats = self.circuit_statistics[m_]
                stats["n_shots"] += int(n_k[i])
                stats["h_k"] += int(h_k[i])
            else:
                stats = circuit_statistics(circuit)
                stats.update({"n_shots": int(n_k[i]), "h_k": int(h_k[i])})
                self.circuit_statistics[m_] = stats
        return h_k

    def mlae(self, schedule, optimizer):
        """Ejecuta el schedule y minimiza la función de coste con ``optimizer``.

        Parameters
        ----------
        schedule : list of two lists
            ``[m_k, n_k]``.
        optimizer : callable
            Recibe una función de una variable (el ángulo) y la minimiza.

        Returns
        -------
        result
            Lo que devuelva ``optimizer``.
        h_k : np.ndarray
            Aciertos de cada paso del schedule.
        cost_function_partial : functools.partial
            Función de coste con ``m_k``, ``n_k`` y ``h_k`` fijados.
        """
        h_k = self.run_schedule(schedule)
        schedule_ = self._check_schedule(schedule)
        m_k = schedule_[0]
        n_k = schedule_[1]
        cost_function_partial = partial(self.cost_function, m_k=m_k, n_k=n_k, h_k=h_k)
        start = time.time()
        result = optimizer(cost_function_partial)
        end = time.time()
        self.optimizer_time = end - start
        return result, h_k, cost_function_partial

    def run(self) -> float:
        r"""Ejecuta el MLAE completo con ``self.brute_force``.

        .. math::
            a^* = \sin^2(\theta^*), \quad
            \theta^* = \arg\min_{\theta} L(\theta,\mathbf{h})

        Returns
        -------
        float
            Estimación de :math:`a`. MLAE no da intervalo:
            ``ae_l = ae_u = ae``.
        """
        start = time.time()
        self.quantum_times = []
        self.theta, self.h_k, self.partial_cost_function = self.mlae(
            self.schedule, self.brute_force
        )
        self.theta = self.theta[0]
        self.ae = np.sin(self.theta) ** 2
        # MLAE no da cotas: se fijan al valor estimado
        self.ae_l = self.ae
        self.ae_u = self.ae
        result = self.ae
        end = time.time()
        self.run_time = end - start
        self.quantum_time = sum(self.quantum_times)

        # Llamadas al oráculo
        self.schedule_pdf = pd.DataFrame(
            [self.m_k, self.n_k, self.h_k], index=["m_k", "n_k", "h_k"]
        ).T
        self.oracle_calls = np.sum(
            self.schedule_pdf["n_k"] * (2 * self.schedule_pdf["m_k"] + 1)
        )
        self.max_oracle_depth = np.max(2 * self.schedule_pdf["m_k"] + 1)
        return result
