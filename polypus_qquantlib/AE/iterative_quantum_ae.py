"""
Clase IQAE (Iterative Quantum Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/iterative_quantum_ae.py``. Dado un oráculo
:math:`\\mathcal{A}`, estima la **probabilidad** :math:`a = \\sin^2\\theta` de
medir el estado ``target`` en los qubits ``index`` de
:math:`\\mathcal{A}|0\\rangle`, con un intervalo :math:`[a_l, a_u]` que
contiene el valor real con probabilidad al menos :math:`1-\\alpha`, según:

    *Grinko, D., Gacon, J., Zoufal, C. et al.
    Iterative Quantum Amplitude Estimation
    npj Quantum Inf 7, 52 (2021).
    https://doi.org/10.1038/s41534-021-00379-1*

En cada iteración se mide :math:`\\mathcal{G}^k\\mathcal{A}|0\\rangle`, cuya
probabilidad es :math:`\\sin^2((2k+1)\\theta) = (1-\\cos(K\\theta))/2` con
:math:`K = 4k+2`, y el intervalo de :math:`\\theta` se estrecha; ``k`` se
elige a partir del intervalo de la iteración anterior (``find_next_k``).

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
  Si ``run_kwargs`` incluye ``seed``, la ejecución ``j`` usa ``seed + j``.
* ``shots`` es el número de medidas por iteración del algoritmo y debe ser
  ``>= 1``. No hay modo exacto: se mide siempre con ``measure_hits``,
  que no admite ``shots=0``.
* Los aciertos se redondean (``round``) en lugar de truncarse (``int``).
* ``find_next_k`` acepta ``K >= ratio * K_i`` (como el paper y Qiskit); el
  original exigía ``K > ratio * K_i``.
* Si el algoritmo sale por la salvaguarda contra el bucle infinito sin llegar
  a la precisión pedida, se emite un ``RuntimeWarning``. El comportamiento es
  el mismo que en el original: se devuelve el intervalo alcanzado.
* ``compute_info``: :math:`L_{max} = \\arcsin((2/N \\ln(2T/\\alpha))^{1/4})`
  (en el original la potencia estaba fuera del arcsin y aparecía
  :math:`\\epsilon` en lugar de :math:`\\alpha`).
* ``schedule`` y ``circuit_statistics`` se vacían al empezar ``iqae`` y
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

__all__ = ["IQAE"]


class IQAE:
    """
    Iterative Quantum Amplitude Estimation (IQAE).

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
        Medidas en cada iteración (``>= 1``). Por defecto 100.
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
    def find_next_k(
        k: int, theta_lower: float, theta_upper: float, flag: bool, ratio: float = 2
    ):
        """Algoritmo 2 del paper de IQAE: calcula el siguiente ``k``.

        Busca el mayor :math:`K = 4k+2 \\geq` ``ratio`` :math:`\\cdot K_i` tal
        que :math:`K\\theta_l` y :math:`K\\theta_u` caigan en el mismo
        semiplano (:math:`[0,\\pi]` o :math:`[\\pi, 2\\pi]` módulo
        :math:`2\\pi`). Si no lo hay, devuelve el ``k`` de entrada.

        Parameters
        ----------
        k : int
            Aplicaciones del operador de Grover en la iteración actual.
        theta_lower : float
            Cota inferior de :math:`\\theta`.
        theta_upper : float
            Cota superior de :math:`\\theta`.
        flag : bool
            Semiplano actual: True para el superior, False para el inferior.
        ratio : float
            Amplificación mínima entre iteraciones consecutivas.

        Returns
        -------
        k : int
            Aplicaciones del operador de Grover para la siguiente iteración.
        flag : bool
            Semiplano en el que quedan :math:`K\\theta_l` y :math:`K\\theta_u`.
        """
        # This is K_i in the paper
        bigk_i = 4 * k + 2
        theta_min = bigk_i * theta_lower
        theta_max = bigk_i * theta_upper
        # This K_max in the paper
        bigk_max = np.floor(np.pi / (theta_upper - theta_lower))
        # This is K in the paper
        big_k = bigk_max - np.mod(bigk_max - 2, 4)
        while big_k >= ratio * bigk_i:
            q_ = big_k / bigk_i
            if (np.mod(q_ * theta_max, 2 * np.pi) <= np.pi) and (
                np.mod(q_ * theta_min, 2 * np.pi) <= np.pi
            ):
                # This K_next in the paper
                bigk_next = big_k
                flag = True
                k_next = (bigk_next - 2) / 4
                return [int(k_next), flag]
            if (np.mod(q_ * theta_max, 2 * np.pi) >= np.pi) and (
                np.mod(q_ * theta_min, 2 * np.pi) >= np.pi
            ):
                # This K_next in the paper
                bigk_next = big_k
                flag = False
                k_next = (bigk_next - 2) / 4
                return [int(k_next), flag]

            big_k = big_k - 4
        return [int(k), flag]

    @staticmethod
    def invert_sector(a_min: float, a_max: float, flag: bool = True):
        """Invierte :math:`a = (1-\\cos\\theta)/2` para el par ``(a_min, a_max)``.

        El resultado está en :math:`[0, \\pi]` si ``flag`` es True y en
        :math:`[\\pi, 2\\pi]` si es False.

        Parameters
        ----------
        a_min : float
            Cota inferior de la probabilidad medida.
        a_max : float
            Cota superior de la probabilidad medida.
        flag : bool
            Semiplano: True para el superior, False para el inferior.

        Returns
        -------
        theta_min : float
            Cota inferior del ángulo.
        theta_max : float
            Cota superior del ángulo.
        """
        theta_1 = np.minimum(np.arccos(1 - 2 * a_min), np.arccos(1 - 2 * a_max))
        theta_2 = np.maximum(np.arccos(1 - 2 * a_min), np.arccos(1 - 2 * a_max))
        if flag:
            theta_min = theta_1
            theta_max = theta_2
        else:
            theta_min = 2 * np.pi - theta_2
            theta_max = 2 * np.pi - theta_1

        return [theta_min, theta_max]

    @staticmethod
    def compute_info(epsilon: float = 0.01, shots: int = 100, alpha: float = 0.05):
        """Valores teóricos (cotas asintóticas) del IQAE.

        Parameters
        ----------
        epsilon : float
            Precisión.
        shots : int
            Medidas en cada iteración.
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        info : dict
            ``big_t`` (máximo de rondas :math:`T`), ``n_grover`` (máximo de
            llamadas al operador de Grover), ``n_max`` (máximo de shots por
            ronda), ``n_oracle`` (máximo de llamadas al oráculo),
            ``big_l`` (:math:`L_{max}`) y ``k_max``.
        """
        # Maximum number of rounds: T in paper
        big_t = np.ceil(np.log2(np.pi / (8 * epsilon)))
        # Total number of Grover operator calls
        n_grover = int(
            50 * np.log(2 / alpha * np.log2(np.pi / (4 * epsilon))) / epsilon
        )
        # Maximum number of shots at each round
        n_max = int(
            32
            * np.log(2 / alpha * np.log2(np.pi / (4 * epsilon)))
            / (1 - 2 * np.sin(np.pi / 14)) ** 2
        )
        # This is the number of calls to the oracle operator (A)
        n_oracle = 2 * n_grover + n_max * (big_t + 1)
        # This is L_max in the paper: arcsin((2/N ln(2T/alpha))^(1/4))
        big_l = np.arcsin((2 / shots * np.log(2 * big_t / alpha)) ** 0.25)
        k_max = big_l / epsilon / 2

        info = {
            "big_t": big_t, "n_grover": n_grover, "n_max": n_max,
            "n_oracle": n_oracle, "big_l": big_l, "k_max": k_max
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
            Medidas en cada iteración.
        alpha : float
            Probabilidad de fallo.
        """
        print("-------------------------------------------------------------")
        print("epsilon: ", epsilon)
        print("alpha: ", alpha)
        print("N: ", shots)
        print("-------------------------------------------------------------")

        info_dict = IQAE.compute_info(epsilon, shots, alpha)

        print("-------------------------------------------------------------")
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Maximum number of shots per round needed: ", info_dict["n_max"])
        print("Maximum number of amplifications: ", info_dict["k_max"])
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

    def quantum_step(self, k: int) -> polypus.Circuit:
        """Circuito :math:`\\mathcal{G}^k\\mathcal{A}` de una iteración.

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

    def iqae(self, epsilon: float = 0.01, shots: int = 100, alpha: float = 0.05):
        """Algoritmo 1 del paper de IQAE.

        Devuelve un intervalo para la probabilidad que, con probabilidad al
        menos :math:`1-\\alpha`, contiene el valor real y cuya semianchura en
        :math:`\\theta` es como mucho ``epsilon``. Si las iteraciones caen en
        el caso que llevaría a un bucle infinito, se detiene, avisa con un
        ``RuntimeWarning`` y devuelve el intervalo alcanzado (más ancho).

        Rellena ``self.schedule`` (``k`` -> shots acumulados) y
        ``self.circuit_statistics`` (``k`` -> estadísticas del circuito más
        ``n_shots``).

        Parameters
        ----------
        epsilon : float
            Precisión.
        shots : int
            Medidas en cada iteración (``>= 1``).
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
        i = 0
        k = int(0)
        flag = True
        [theta_l, theta_u] = [0.0, np.pi / 2]
        # This is T the number of rounds in the paper
        big_t = int(np.ceil(np.log2(np.pi / (8 * epsilon))) + 1)
        #####################################################
        h_k = 0
        n_effective = 0
        j = 0  # pure counter
        # For avoiding infinite loop
        failure_test = True
        while (theta_u - theta_l > 2 * epsilon) and failure_test:
            i = i + 1
            k_old = k
            [k, flag] = self.find_next_k(k_old, theta_l, theta_u, flag)
            big_k = 4 * k + 2

            # The IQAE algorithm has a failure that can lead to infinite
            # loops. In order to avoid it we are going to establish
            # the following condition for executing it. The number of
            # revolution of the 2 angles when apply k MUST BE the same

            # Number of revolutions that the 2 angles will execute
            rounds_theta_l = np.floor(big_k * theta_l / (2 * np.pi))
            rounds_theta_u = np.floor(big_k * theta_u / (2 * np.pi))

            if int(rounds_theta_l) == int(rounds_theta_u):
                #####################################################
                # Quantum Routine and Measurement
                step_seed = None if seed is None else seed + j
                hits, circuit = self.run_step(k, shots, seed=step_seed)
                #####################################################
                # Aggregate results from different iterations
                if k == k_old:
                    h_k = h_k + hits
                    n_effective = n_effective + shots
                    i = i - 1
                else:
                    h_k = hits
                    n_effective = shots
                a_ = h_k / n_effective
                if k not in self.circuit_statistics:
                    self.circuit_statistics[k] = circuit_statistics(circuit)
                self.circuit_statistics[k]["n_shots"] = n_effective
                self.schedule[k] = n_effective

                # Compute the rest
                epsilon_a = IQAE.chebysev_bound(n_effective, alpha / big_t)
                a_max = np.minimum(a_ + epsilon_a, 1.0)
                a_min = np.maximum(a_ - epsilon_a, 0.0)

                [theta_min, theta_max] = self.invert_sector(a_min, a_max, flag)

                theta_l = (
                    2 * np.pi * np.floor(big_k * theta_l / (2 * np.pi)) + theta_min
                ) / big_k

                theta_u = (
                    2 * np.pi * np.floor(big_k * theta_u / (2 * np.pi)) + theta_max
                ) / big_k
                j = j + 1
            else:
                # In this case algorithm will begin an infinite loop
                failure_test = False
                warnings.warn(
                    "IQAE stopped without reaching the requested precision: "
                    f"theta_u - theta_l = {theta_u - theta_l:.3e} > "
                    f"2 * epsilon = {2 * epsilon:.3e} (k = {k}, K = {big_k}: "
                    "theta_l and theta_u fall in different turns). The returned "
                    "bounds are still valid, but the interval is "
                    "wider.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        [a_l, a_u] = [np.sin(theta_l) ** 2, np.sin(theta_u) ** 2]
        return [a_l, a_u]

    def run(self):
        """Ejecuta el IQAE con los atributos de la clase.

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
        [self.ae_l, self.ae_u] = self.iqae(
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
