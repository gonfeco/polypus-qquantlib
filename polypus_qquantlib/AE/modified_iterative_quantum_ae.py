"""
Clase mIQAE (modified Iterative Quantum Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/modified_iterative_quantum_ae.py``. Dado un oráculo
:math:`\\mathcal{A}`, estima la **probabilidad** :math:`a = \\sin^2\\theta` de
medir el estado ``target`` en los qubits ``index`` de
:math:`\\mathcal{A}|0\\rangle`, con un intervalo :math:`[a_l, a_u]` que
contiene el valor real con probabilidad al menos :math:`1-\\alpha`, según:

    *Fukuzawa, Shion and Ho, Christopher and Irani, Sandy and Zion, Jasen
    Modified Iterative Quantum Amplitude Estimation is Asymptotically
    Optimal. Society for Industrial and Applied Mathematics. 2023
    Proceedings of the Symposium on Algorithm Engineering and
    Experiments (ALENEX). 2023*

En la ronda :math:`i` se mide :math:`\\mathcal{G}^{k_i}\\mathcal{A}|0\\rangle`,
cuya probabilidad es :math:`\\sin^2(K_i\\theta)` con :math:`K_i = 2k_i+1`, por
tandas de ``shots`` medidas. Tras cada tanda se recalcula el intervalo con
todas las medidas de la ronda y se busca un :math:`K \\geq 3K_i`; la ronda
termina al encontrarlo. La probabilidad de fallo de cada ronda,
:math:`\\alpha_i = 2\\alpha K_i / (3 K_{max})`, y su máximo de medidas,
:math:`N_i^{max}`, dependen de :math:`K_i`.

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
  Si ``run_kwargs`` incluye ``seed``, la ejecución ``j`` usa ``seed + j``.
* ``shots`` es el número de medidas por tanda del algoritmo y debe ser
  ``>= 1``. No hay modo exacto: se mide siempre con ``measure_hits``,
  que no admite ``shots=0``.
* **Corrección de las cotas:** la estimación de la ronda combina todas sus
  tandas (aciertos acumulados entre medidas acumuladas). En el original solo
  se usaba la última tanda, pero la anchura del intervalo se calculaba con
  todas las medidas de la ronda, así que el intervalo era demasiado estrecho.
* La ronda termina también si se alcanza la precisión pedida o se agotan sus
  :math:`N_i^{max}` medidas (en el original solo terminaba al cambiar ``k``,
  y al agotar las medidas lanzaba tandas de 0 shots). Si se agotan sin
  encontrar un ``k`` nuevo ni alcanzar la precisión, el algoritmo se detiene
  con un ``RuntimeWarning`` y devuelve el intervalo alcanzado.
* ``circuit_statistics`` se rellena (``k`` -> estadísticas del circuito más
  ``n_shots``); en el original quedaba vacío.
* ``schedule`` y ``circuit_statistics`` se vacían al empezar ``miqae`` y
  ``quantum_times`` al empezar ``run``, para que una segunda ejecución no
  arrastre datos de la anterior.
* No hay ``mcz_qlm``: la puerta multicontrolada siempre se construye con el
  multiplexor (ver ``polypus_qquantlib.AA``). Si se pasa, se ignora.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time
import warnings

import numpy as np
import pandas as pd
import polypus

from polypus_qquantlib.AA.amplitude_amplification import grover
from polypus_qquantlib.utils.circuit_tools import circuit_statistics
from polypus_qquantlib.utils.data_extracting import measure_hits
from polypus_qquantlib.utils.utils import (
    check_list_type,
    load_qn_gate,
)

__all__ = ["mIQAE"]


class mIQAE:  # noqa: N801  (mismo nombre que en QQuantLib)
    """
    modified Iterative Quantum Amplitude Estimation (mIQAE).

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

    infrastructure : kwargs, str
        Infraestructura de Polypus (``"local"``, ``"cunqa"``, ``"qmio"``).
        Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus (``"polypus"``, ``"aer"``...). Por defecto
        ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``n_qpus``,
        ``seed``...). Si incluye ``seed``, la ejecución ``j`` usa
        ``seed + j``.
    epsilon : kwargs, float
        Precisión: semianchura buscada del intervalo de :math:`\\theta`.
        Por defecto 0.01.
    alpha : kwargs, float
        Probabilidad de fallo: el intervalo contiene el valor real con
        probabilidad al menos :math:`1-\\alpha`. Por defecto 0.05.
    shots : kwargs, int
        Medidas en cada tanda (``>= 1``). Por defecto 100.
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

        # Parámetros del algoritmo
        self.epsilon = kwargs.get("epsilon", 0.01)
        self.alpha = kwargs.get("alpha", 0.05)
        self.shots = int(kwargs.get("shots", 100))
        self._check_parameters(self.epsilon, self.shots, self.alpha)

        # Operador de Grover
        self._grover_oracle = grover(self._oracle, self.target, self.index)

        # Resultados
        self.ae_l = None
        self.ae_u = None
        self.theta_l = None
        self.theta_u = None
        self.theta = None
        self.ae = None
        self.circuit_statistics = None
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

    #####################################################################
    @staticmethod
    def _check_parameters(epsilon: float, shots: int, alpha: float):
        if not 0 < epsilon:
            raise ValueError("epsilon must be > 0")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if int(shots) < 1:
            raise ValueError("shots must be >= 1")

    @staticmethod
    def find_next_k(k: int, theta_lower: float, theta_upper: float):
        """Algoritmo 2 del paper de mIQAE: calcula el siguiente ``k``.

        Busca el mayor :math:`K = 2k+1` impar, con :math:`K \\geq 3K_i`, tal
        que :math:`K\\theta_l` y :math:`K\\theta_u` caigan en el mismo
        cuadrante (de anchura :math:`\\pi/2`). Si no lo hay, devuelve el
        ``k`` de entrada.

        Parameters
        ----------
        k : int
            Aplicaciones del operador de Grover en la ronda actual.
        theta_lower : float
            Cota inferior de :math:`\\theta`.
        theta_upper : float
            Cota superior de :math:`\\theta`.

        Returns
        -------
        k : int
            Aplicaciones del operador de Grover para la siguiente ronda.
        """
        # This is K_i in the paper
        bigk_i = 2 * k + 1
        # This is K in Algorithm 2
        big_k = np.floor(0.5 * np.pi / (theta_upper - theta_lower))

        if big_k % 2 == 0:
            # if K is even
            big_k = big_k - 1

        while big_k >= 3.0 * bigk_i:
            amplified_lower = np.floor(big_k * theta_lower / (0.5 * np.pi))
            amplified_upper = np.ceil(big_k * theta_upper / (0.5 * np.pi))
            if amplified_lower == (amplified_upper - 1):
                k_i = (big_k - 1) / 2.0
                return int(k_i)
            big_k = big_k - 2
        return int(k)

    @staticmethod
    def compute_info(epsilon: float = 0.01, shots: int = 100, alpha: float = 0.05):
        """Valores teóricos (cotas asintóticas) del mIQAE.

        Parameters
        ----------
        epsilon : float
            Precisión.
        shots : int
            Medidas en cada tanda (no interviene en las cotas; se mantiene
            por compatibilidad con ``IQAE.compute_info``).
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        info : dict
            ``bigk_max`` (:math:`K_{max}`), ``big_t`` (máximo de rondas),
            ``n_grover`` (máximo de llamadas al operador de Grover),
            ``n_oracle`` (máximo de llamadas al oráculo) y ``big_n_0``
            (máximo de medidas de la ronda con :math:`k=0`).
        """
        # Upper bound for amplification: Kmax in paper
        bigk_max = int(np.pi / (4.0 * epsilon))
        # Maximum number of rounds: log3(pi/ (4 * epsilon)) in paper
        big_t = int(np.ceil(np.log2(np.pi / (4 * epsilon)) / np.log2(3)))
        # constant C in the paper
        big_c = 1.0 / ((np.sin(np.pi / 21.0) * np.sin(8.0 * np.pi / 21.0)) ** 2)
        # Total number of Grover operator calls: 3/2 * C * K_max * ln(sqrt(27)/alpa)
        n_grover = int(1.5 * bigk_max * big_c * np.log(np.sqrt(27) / alpha))
        # Total number of oracle operator calls: 2 * n_grover + N0_max
        # We need to compute maximum number of shots for k=0
        big_k_0 = 1
        alpha_0 = 2 * alpha * big_k_0 / (3 * bigk_max)
        big_n_0 = 2.0 * big_c * np.log(2.0 / alpha_0)
        n_oracle = 2.0 * n_grover + big_n_0

        info = {
            "bigk_max": bigk_max, "big_t": big_t, "n_grover": n_grover,
            "n_oracle": n_oracle, "big_n_0": big_n_0
        }

        return info

    @staticmethod
    def display_information(
        epsilon: float = 0.01, shots: int = 100, alpha: float = 0.05
    ):
        """Muestra los valores de ``compute_info`` para unos parámetros.

        Parameters
        ----------
        epsilon : float
            Precisión.
        shots : int
            Medidas en cada tanda.
        alpha : float
            Probabilidad de fallo.
        """
        print("-------------------------------------------------------------")
        print("epsilon: ", epsilon)
        print("alpha: ", alpha)
        print("N: ", shots)
        print("-------------------------------------------------------------")

        info_dict = mIQAE.compute_info(epsilon, shots, alpha)

        print("-------------------------------------------------------------")
        print("Maximum amplification (Kmax)", info_dict["bigk_max"])
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Maximum number of Grover operator calls: ", info_dict["n_grover"])
        print("Maximum number of Oracle operator calls: ", info_dict["n_oracle"])
        print("-------------------------------------------------------------")

    @staticmethod
    def chebysev_bound(n_samples: int, gamma: float):
        """Semianchura del intervalo de Chernoff-Hoeffding.

        .. math::
            \\epsilon_a = \\sqrt{\\dfrac{1}{2N}\\ln\\left(\\dfrac{2}{\\gamma}\\right)}

        Con :math:`N` muestras, la media empírica está a menos de
        :math:`\\epsilon_a` de la probabilidad real con probabilidad al menos
        :math:`1-\\gamma`. (El nombre se mantiene por compatibilidad con
        QQuantLib, aunque la cota es la de Chernoff-Hoeffding.)

        Parameters
        ----------
        n_samples : int
            Número de muestras.
        gamma : float
            Probabilidad de fallo.

        Returns
        -------
        float
            Semianchura del intervalo.
        """
        return np.sqrt(1 / (2 * n_samples) * np.log(2 / gamma))

    @staticmethod
    def confidence_intervals(a_min: float, a_max: float, ri: int):
        """Invierte :math:`a = \\sin^2(\\gamma)` en el cuadrante ``ri``.

        Parameters
        ----------
        a_min : float
            Cota inferior de la probabilidad medida en la ronda.
        a_max : float
            Cota superior de la probabilidad medida en la ronda.
        ri : int
            Cuadrantes (de :math:`\\pi/2`) recorridos por
            :math:`K_i\\theta_l`.

        Returns
        -------
        gamma_min : float
            Cota inferior del ángulo dentro del cuadrante.
        gamma_max : float
            Cota superior del ángulo dentro del cuadrante.
        """
        if ri % 2 == 0:
            gamma_min = np.arcsin(np.sqrt(a_min))
            gamma_max = np.arcsin(np.sqrt(a_max))
        else:
            gamma_min = -np.arcsin(np.sqrt(a_max)) + 0.5 * np.pi
            gamma_max = -np.arcsin(np.sqrt(a_min)) + 0.5 * np.pi
        return [gamma_min, gamma_max]

    def quantum_step(self, k: int) -> polypus.Circuit:
        """Circuito :math:`\\mathcal{G}^k\\mathcal{A}` de una ronda.

        Parameters
        ----------
        k : int
            Aplicaciones del operador de Grover.

        Returns
        -------
        polypus.Circuit
        """
        circuit = polypus.Circuit(self.oracle.num_qubits)
        circuit.compose(self.oracle)
        circuit.compose(load_qn_gate(self._grover_oracle, int(k)))
        return circuit

    def run_step(self, k: int, shots: int, seed=None):
        """Mide ``shots`` veces :math:`\\mathcal{G}^k\\mathcal{A}|0\\rangle`.

        Parameters
        ----------
        k : int
            Aplicaciones del operador de Grover.
        shots : int
            Medidas (``>= 1``).
        seed : int, optional
            Semilla de esta ejecución (sustituye a la de ``run_kwargs``).

        Returns
        -------
        hits : int
            Veces que se midió ``target``.
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        circuit = self.quantum_step(k)
        run_kwargs = dict(self.run_kwargs)
        if seed is not None:
            run_kwargs["seed"] = int(seed)
        start = time.time()
        hits = measure_hits(
            circuit,
            self.target,
            self.index,
            shots,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **run_kwargs,
        )
        end = time.time()
        self.quantum_times.append(end - start)
        return hits, circuit

    def miqae(self, epsilon: float = 0.01, shots: int = 100, alpha: float = 0.05):
        """Algoritmo 1 del paper de mIQAE.

        Devuelve un intervalo para la probabilidad que, con probabilidad al
        menos :math:`1-\\alpha`, contiene el valor real y cuya semianchura en
        :math:`\\theta` es como mucho ``epsilon``. Si una ronda agota sus
        :math:`N_i^{max}` medidas sin encontrar un ``k`` nuevo ni alcanzar la
        precisión, se detiene, avisa con un ``RuntimeWarning`` y devuelve el
        intervalo alcanzado (más ancho).

        Rellena ``self.schedule`` (``k`` -> shots acumulados) y
        ``self.circuit_statistics`` (``k`` -> estadísticas del circuito más
        ``n_shots``).

        Parameters
        ----------
        epsilon : float
            Precisión.
        shots : int
            Medidas en cada tanda (``>= 1``).
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        a_l : float
            Cota inferior de la probabilidad.
        a_u : float
            Cota superior de la probabilidad.
        """
        self._check_parameters(epsilon, shots, alpha)
        shots = int(shots)
        self.circuit_statistics = {}
        self.schedule = {}
        seed = self.run_kwargs.get("seed", None)
        #####################################################
        k = int(0)
        [theta_l, theta_u] = [0.0, np.pi / 2]
        j = 0  # ejecuciones de circuito (para la semilla)

        # Kmax in paper
        bigk_max = np.pi / (4.0 * epsilon)
        cte_ = (np.sin(np.pi / 21.0) * np.sin(8.0 * np.pi / 21.0)) ** 2

        while theta_u - theta_l > 2 * epsilon:
            k_i = k
            # Ki in paper
            big_k_i = 2 * k_i + 1
            # alpha_i in paper
            alpha_i = 2.0 * alpha * big_k_i / (3.0 * bigk_max)
            n_i_max = int(np.floor(2.0 * np.log(2.0 / alpha_i) / cte_))
            # number of quadrants passed
            ri = np.floor(big_k_i * theta_l / (0.5 * np.pi))
            # Medidas y aciertos acumulados en la ronda
            n_ = 0
            h_ = 0

            while (
                k_i == k
                and n_ < n_i_max
                and theta_u - theta_l > 2 * epsilon
            ):
                #####################################################
                shots_ = min(shots, n_i_max - n_)
                step_seed = None if seed is None else seed + j
                hits, circuit = self.run_step(k_i, shots_, seed=step_seed)
                j = j + 1
                n_ = n_ + shots_
                h_ = h_ + hits
                self.schedule[k_i] = self.schedule.get(k_i, 0) + shots_
                if k_i not in self.circuit_statistics:
                    self.circuit_statistics[k_i] = circuit_statistics(circuit)
                self.circuit_statistics[k_i]["n_shots"] = self.schedule[k_i]

                # Estimación con todas las medidas de la ronda
                a_ = h_ / n_
                epsilon_a = mIQAE.chebysev_bound(n_, alpha_i)
                a_max = np.minimum(a_ + epsilon_a, 1.0)
                a_min = np.maximum(a_ - epsilon_a, 0.0)

                gamma_min, gamma_max = mIQAE.confidence_intervals(a_min, a_max, ri)

                theta_l = (0.5 * np.pi * ri + gamma_min) / big_k_i
                theta_u = (0.5 * np.pi * ri + gamma_max) / big_k_i

                k = self.find_next_k(k_i, theta_l, theta_u)

            if k == k_i and theta_u - theta_l > 2 * epsilon:
                # Se agotaron las N_i^max medidas sin poder avanzar
                warnings.warn(
                    "mIQAE stopped without reaching the requested precision: "
                    f"the round with k = {k_i} used up its N_i^max = {n_i_max} "
                    "measurements without finding a new k "
                    f"(theta_u - theta_l = {theta_u - theta_l:.3e} > "
                    f"2 * epsilon = {2 * epsilon:.3e}). The returned bounds "
                    "are still valid, but the interval is wider.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

        [a_l, a_u] = [np.sin(theta_l) ** 2, np.sin(theta_u) ** 2]
        return [a_l, a_u]

    def run(self):
        """Ejecuta el mIQAE con los atributos de la clase.

        Returns
        -------
        float
            Estimación de :math:`a`: :math:`(a_l + a_u)/2`. Rellena también
            ``ae_l``, ``ae_u``, ``theta_l``, ``theta_u``, ``theta``,
            ``schedule_pdf``, ``oracle_calls``, ``max_oracle_depth``,
            ``run_time`` y ``quantum_time``.
        """
        start = time.time()
        self.quantum_times = []
        [self.ae_l, self.ae_u] = self.miqae(
            epsilon=self.epsilon, shots=self.shots, alpha=self.alpha
        )
        self.theta_l = np.arcsin(np.sqrt(self.ae_l))
        self.theta_u = np.arcsin(np.sqrt(self.ae_u))
        self.theta = (self.theta_u + self.theta_l) / 2.0
        self.ae = (self.ae_u + self.ae_l) / 2.0
        end = time.time()
        self.run_time = end - start
        self.schedule_pdf = pd.DataFrame.from_dict(
            self.schedule, columns=["shots"], orient="index"
        )
        self.schedule_pdf = self.schedule_pdf.reset_index().rename(
            columns={"index": "m_k"}
        )
        self.oracle_calls = np.sum(
            self.schedule_pdf["shots"] * (2 * self.schedule_pdf["m_k"] + 1)
        )
        self.max_oracle_depth = np.max(2 * self.schedule_pdf["m_k"] + 1)
        self.quantum_time = sum(self.quantum_times)
        return self.ae
