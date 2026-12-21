"""
Clase RQAE (Real Quantum Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/real_quantum_ae.py``. Dado un oráculo
:math:`\\mathcal{A}`, estima la **amplitud** (real y con signo)
:math:`\\alpha = \\langle \\text{target}|\\mathcal{A}|0\\rangle` de un estado
de la base computacional, con un intervalo :math:`[\\alpha_l, \\alpha_u]` de
semianchura como mucho ``epsilon`` que contiene el valor real con
probabilidad al menos :math:`1-\\gamma`, según:

    *Manzano, A., Musso, D., Leitao, A.
    Real Quantum Amplitude Estimation
    EPJ Quantum Technol. 10, 2 (2023)
    https://doi.org/10.1140/epjqt/s40507-023-00159-0*

A diferencia de los demás AE (que estiman la probabilidad
:math:`|\\alpha|^2`), RQAE es sensible al **signo** de :math:`\\alpha`.

Cómo funciona. Con un qubit auxiliar se construye el *oráculo desplazado*
(ver ``shifted_oracle``): la amplitud del estado :math:`|0\\rangle_c|t\\rangle`
es :math:`(\\alpha + s)/2` y la de :math:`|1\\rangle_c|t\\rangle` es
:math:`(\\alpha - s)/2`, con :math:`s` una amplitud de referencia conocida.
Internamente el algoritmo trabaja con :math:`x = \\alpha/2` y con el
*shift* :math:`b = s/2` (la amplitud de :math:`|0\\rangle_c|t\\rangle` es
:math:`x + b`), y con la precisión ``epsilon/2``; al final multiplica por 2.

* Primer paso (signo): :math:`P(0,t) - P(1,t) = 4xb`, que da una primera
  estimación de :math:`x` con signo.
* Pasos siguientes: se toma :math:`b = -x_{min}`, de modo que la amplitud
  :math:`x + b \\geq 0`, y se amplifica con Grover :math:`k` veces sobre
  :math:`|0\\rangle_c|t\\rangle` para estrechar el intervalo.

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
  Si ``run_kwargs`` incluye ``seed``, la ejecución ``j`` usa ``seed + j``.
* Se mide siempre con ``measure_hits`` y los shots del algoritmo (no hay modo
  exacto). En el primer paso los dos estados se cuentan en las mismas medidas.
* Polypus no sabe controlar un circuito: el oráculo controlado del oráculo
  desplazado se construye con ``polypus_qquantlib.utils.circuit_tools.controlled``
  (una vez, y se reutiliza). Es la parte más cara del circuito.
* ``index`` debe contener **todos** los qubits del oráculo (en cualquier
  orden) y ``target`` tener la misma longitud; si no, ``ValueError``. El
  original lo suponía sin comprobarlo y con un subconjunto de qubits
  devolvía valores sin sentido (la amplitud de un subregistro no está
  definida: son varias amplitudes).
* ``q`` (``ratio``) debe ser ``> 1``; si no, ``ValueError`` (con ``q = 1`` el
  original dividía por cero). También se validan ``epsilon`` y ``gamma``.
* ``schedule`` y ``circuit_statistics`` se vacían al empezar ``rqae`` y
  ``quantum_times`` al empezar ``run``, para que una segunda ejecución no
  arrastre datos de la anterior.
* ``circuit_statistics`` se rellena (``k`` -> estadísticas del circuito más
  ``n_shots``); en el original se quedaba vacío.
* No se construye el operador de Grover del oráculo sin desplazar (el
  original lo creaba y no lo usaba). No hay ``mcz_qlm``: si se pasa, se ignora.
* Docstrings corregidos.
* Parámetros (``rqae_parameters``): los del paper. El original usaba
  :math:`\\epsilon^p = \\tfrac{1}{2}\\sin^2(\\pi/(4(q+2)))` en lugar de
  :math:`\\tfrac{1}{2}\\sin^2(\\pi/(2(q+2)))` y otro shift inicial, lo que
  multiplicaba por ~15 los shots de cada ronda (por ~20 las llamadas al
  oráculo) sin mejorar la garantía. ``k_max`` y ``big_t`` dan lo mismo que
  en el original; ``big_t`` es real, como en el paper.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import pandas as pd
import polypus

from polypus_qquantlib.AA.amplitude_amplification import grover
from polypus_qquantlib.utils.circuit_tools import circuit_statistics, controlled
from polypus_qquantlib.utils.data_extracting import measure_hits
from polypus_qquantlib.utils.utils import check_list_type, load_qn_gate

__all__ = ["RQAE"]


class RQAE:
    """
    Real Quantum Amplitude Estimation (RQAE).

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\\mathcal{A}`. Sus amplitudes deben ser reales.
    target : list of ints
        Estado de la base cuya amplitud se estima (bit más significativo
        primero). Debe tener un bit por qubit del oráculo.
    index : list of ints
        Qubits del oráculo que forman el registro de ``target``: deben ser
        **todos** los qubits del oráculo.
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
    q : kwargs, float
        Ratio de amplificación (``q`` en el paper): ``> 1``. Por defecto 2.
    epsilon : kwargs, float
        Precisión: semianchura buscada del intervalo de la amplitud, en
        :math:`(0, 1)`. Por defecto 0.01.
    gamma : kwargs, float
        Probabilidad de fallo: el intervalo contiene la amplitud real con
        probabilidad al menos :math:`1-\\gamma`. En :math:`(0, 1)`. Por
        defecto 0.05.
    save_circuits : kwargs, bool
        Si es True, guarda en ``circuit_dict`` el circuito de cada paso.
        Por defecto False.
    """

    def __init__(self, oracle: polypus.Circuit, target: list, index: list, **kwargs):
        # Setting attributes
        self._oracle = oracle
        self._controlled_oracle = None
        self._target = check_list_type(target, int)
        self._index = check_list_type(index, int)
        self._check_register(self._oracle, self._target, self._index)

        # Dónde se ejecutan los circuitos
        self.infrastructure = kwargs.get("infrastructure", "local")
        self.backend = kwargs.get("backend", "polypus")
        self.run_kwargs = dict(kwargs.get("run_kwargs", None) or {})

        # Parámetros del algoritmo
        self.epsilon = kwargs.get("epsilon", 0.01)
        self.gamma = kwargs.get("gamma", 0.05)
        # Amplification Ratio: q in the paper
        self.ratio = kwargs.get("q", 2)
        self._check_parameters(self.ratio, self.epsilon, self.gamma)
        self.save_circuits = kwargs.get("save_circuits", False)

        # Oráculo desplazado (se construye en cada paso con su shift)
        self._shifted_oracle = None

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
        self.circuit_dict = {}
        self.info = None

    #####################################################################
    @property
    def oracle(self):
        """Oráculo :math:`\\mathcal{A}`."""
        return self._oracle

    @oracle.setter
    def oracle(self, value):
        self._oracle = value
        self._controlled_oracle = None

    @property
    def target(self):
        """Estado objetivo (bit más significativo primero)."""
        return self._target

    @target.setter
    def target(self, value):
        self._target = check_list_type(value, int)

    @property
    def index(self):
        """Qubits del registro objetivo (todos los del oráculo)."""
        return self._index

    @index.setter
    def index(self, value):
        self._index = check_list_type(value, int)

    @property
    def controlled_oracle(self) -> polypus.Circuit:
        """Oráculo controlado (control = qubit ``n``), construido una vez."""
        if self._controlled_oracle is None:
            self._controlled_oracle = controlled(self._oracle)
        return self._controlled_oracle

    @property
    def shifted_oracle(self):
        """Último oráculo desplazado construido (``polypus.Circuit``)."""
        return self._shifted_oracle

    @shifted_oracle.setter
    def shifted_oracle(self, shift):
        r"""Construye el oráculo desplazado para una amplitud de referencia.

        Con ``n`` qubits en el oráculo, el circuito tiene ``n + 1``; el
        auxiliar :math:`c` es el qubit ``n``:

        1. :math:`H` en :math:`c`.
        2. Con :math:`c = 1`: :math:`R_y(2\arccos s)` en ``index[0]`` y una
           máscara de ``cx`` que lleva :math:`|0\rangle` a :math:`|t\rangle`,
           de modo que esa rama queda :math:`s|t\rangle + \sqrt{1-s^2}|\ldots\rangle`.
        3. Con :math:`c = 0`: el oráculo :math:`\mathcal{A}`.
        4. :math:`H` en :math:`c`.

        Resultado: :math:`\frac{\alpha + s}{2}|0\rangle_c|t\rangle +
        \frac{\alpha - s}{2}|1\rangle_c|t\rangle + \ldots`.

        Parameters
        ----------
        shift : float
            Amplitud de referencia :math:`s \in [-1, 1]` (el doble del
            *shift* :math:`b` del algoritmo, como en el original).
        """
        n_qubits = self._oracle.num_qubits
        aux = n_qubits
        n_bits = len(self.target)
        circuit = polypus.Circuit(n_qubits + 1)
        circuit.h(aux)
        circuit.cry(aux, self.index[0], float(2 * np.arccos(shift)))
        # index[k] es el bit k de Int_lsb: le corresponde target[n_bits-1-k]
        for k, qubit in enumerate(self.index):
            if self.target[n_bits - 1 - k] == 1:
                circuit.cx(aux, qubit)
        circuit.x(aux)
        circuit.compose(self.controlled_oracle)
        circuit.x(aux)
        circuit.h(aux)
        self._shifted_oracle = circuit

    #####################################################################
    @staticmethod
    def _check_register(oracle, target, index):
        n_qubits = oracle.num_qubits
        if sorted(index) != list(range(n_qubits)):
            raise ValueError(
                "RQAE estimates the amplitude of a basis state: index must "
                f"contain all the qubits of the oracle (0..{n_qubits - 1}), "
                f"in any order (received {[int(i) for i in index]})"
            )
        if len(target) != len(index):
            raise ValueError(
                f"target ({len(target)} bits) must have one bit per qubit of "
                f"index ({len(index)} qubits)"
            )

    @staticmethod
    def _check_parameters(ratio: float, epsilon: float, gamma: float):
        if not ratio > 1:
            raise ValueError(f"q (amplification ratio) must be > 1 (received {ratio})")
        if not 0 < epsilon < 1:
            raise ValueError(f"epsilon must be in (0, 1) (received {epsilon})")
        if not 0 < gamma < 1:
            raise ValueError(f"gamma must be in (0, 1) (received {gamma})")

    @staticmethod
    def rqae_parameters(ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05):
        """Parámetros del algoritmo para ``q``, ``epsilon`` y ``gamma``.

        Son los del Teorema 3.1 y el Algoritmo 1 del paper
        (arXiv:2204.13641v2), con :math:`x = \\pi/(2(q+2))`:

        .. math::
            \\epsilon^p = \\tfrac{1}{2}\\sin^2 x, \\quad
            b_1 = \\tfrac{1}{2}\\sin x, \\quad
            T = \\log_q\\left(q^2\\,\\dfrac{\\arcsin\\sqrt{2\\epsilon^p}}
            {\\arcsin(2\\epsilon')}\\right), \\quad
            k_{max} = \\left\\lceil \\dfrac{1}{2}\\,
            \\dfrac{\\arcsin\\sqrt{2\\epsilon^p}}{\\arcsin(2\\epsilon')}
            - \\dfrac{1}{2}\\right\\rceil,

        :math:`\\gamma_i = \\gamma/T` y
        :math:`N_i = \\lceil \\ln(2T/\\gamma)/(2(\\epsilon^p)^2) \\rceil`.
        :math:`T` es real (el paper prueba que el número de rondas
        :math:`I < T`, así que :math:`\\sum_i \\gamma_i = \\gamma I/T < \\gamma`).

        El algoritmo trabaja con la amplitud interna :math:`x = \\alpha/2`
        (el oráculo desplazado da :math:`(\\alpha + s)/2`), que es la
        :math:`a` del paper; por eso la precisión interna es
        :math:`\\epsilon' =` ``epsilon/2``.

        El original usaba :math:`\\epsilon^p = \\tfrac{1}{2}\\sin^2(\\pi/(4(q+2)))`
        y :math:`b_1 = \\epsilon^p/\\sin(\\pi/(2(q+2)))` (con :math:`T` y
        :math:`k_{max}` reescritos para dar el mismo valor): unas 15 veces más
        shots por ronda sin ganar nada en la garantía.

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q`` (``> 1``).
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.

        Returns
        -------
        dict
            ``theoretical_epsilon`` (:math:`\\epsilon^p`, error de
            probabilidad por ronda), ``k_max``, ``big_t`` (cota del número de
            rondas, real), ``gamma_i`` (:math:`\\gamma/T`), ``n_i`` (shots por
            ronda), ``shift`` (:math:`b_1`) y ``epsilon_internal``
            (``epsilon/2``).
        """
        epsilon = 0.5 * epsilon
        angle = np.pi / (2.0 * (ratio + 2))
        # Bound for the error of the probability at each step: epsilon^p
        theoretical_epsilon = 0.5 * np.sin(angle) ** 2
        # arcsin(sqrt(2 epsilon^p)) = angle
        fan = np.arcsin(np.sqrt(2 * theoretical_epsilon))
        # Maximum amplification
        k_max = int(np.ceil(0.5 * fan / np.arcsin(2 * epsilon) - 0.5))
        # Bound for the number of iterations (real number)
        big_t = np.log(ratio * ratio * fan / np.arcsin(2 * epsilon)) / np.log(ratio)
        # Maximum probability failure at each step
        gamma_i = gamma / big_t
        # This is shots for each iteration: Ni in the paper
        n_i = int(
            np.ceil(1 / (2 * theoretical_epsilon**2) * np.log(2 * big_t / gamma))
        )
        # Shift of the first step: b_1
        shift = 0.5 * np.sin(angle)
        return {
            "theoretical_epsilon": theoretical_epsilon, "k_max": k_max,
            "big_t": big_t, "gamma_i": gamma_i, "n_i": n_i, "shift": shift,
            "epsilon_internal": epsilon,
        }

    @staticmethod
    def compute_info(
        ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05, **kwargs
    ):
        """Valores teóricos del RQAE.

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.

        Returns
        -------
        info : dict
            ``theoretical_epsilon``, ``k_max``, ``big_t`` (máximo de rondas),
            ``gamma_i``, ``n_i`` (shots por ronda), ``n_grover`` (máximo de
            llamadas al operador de Grover) y ``n_oracle`` (máximo de
            llamadas al oráculo).
        """
        RQAE._check_parameters(ratio, epsilon, gamma)
        par = RQAE.rqae_parameters(ratio, epsilon, gamma)
        bigk_max = 2 * par["k_max"] + 1
        n_i = par["n_i"]
        # Total number of Grover operator calls
        n_grover = int(n_i / 2 * bigk_max * (1 + ratio / (ratio - 1)))
        # This is the number of calls to the oracle operator (A)
        n_oracle = 2 * n_grover + n_i

        info = {
            "theoretical_epsilon": par["theoretical_epsilon"],
            "k_max": par["k_max"], "big_t": par["big_t"],
            "gamma_i": par["gamma_i"], "n_i": n_i,
            "n_grover": n_grover, "n_oracle": n_oracle,
        }
        return info

    @staticmethod
    def display_information(
        ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05, **kwargs
    ):
        """Muestra los valores de ``compute_info`` para unos parámetros.

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.
        """
        info_dict = RQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma)

        print("-------------------------------------------------------------")
        print("Maximum number of amplifications: ", info_dict["k_max"])
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Number of shots per round: ", info_dict["n_i"])
        print("Maximum number of Grover operator calls: ", info_dict["n_grover"])
        print("Maximum number of Oracle operator calls: ", info_dict["n_oracle"])
        print("-------------------------------------------------------------")

    @staticmethod
    def chebysev_bound(n_samples: int, gamma: float):
        """Semianchura del intervalo de Chernoff-Hoeffding.

        .. math::
            \\epsilon_p = \\sqrt{\\dfrac{1}{2N}\\ln\\left(\\dfrac{2}{\\gamma}\\right)}

        Con :math:`N` muestras, la frecuencia observada está a menos de
        :math:`\\epsilon_p` de la probabilidad real con probabilidad al menos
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

    #####################################################################
    def _extended_register(self):
        """``target`` e ``index`` del registro con el auxiliar (``c = 0``)."""
        aux = self._oracle.num_qubits
        # target_ext[0] corresponde a index_ext[-1] (el auxiliar)
        return [0] + list(self.target), list(self.index) + [aux]

    def _measure(self, circuit, targets, shots, seed):
        run_kwargs = dict(self.run_kwargs)
        if seed is not None:
            run_kwargs["seed"] = int(seed)
        _, index_ext = self._extended_register()
        start = time.time()
        hits = measure_hits(
            circuit,
            targets,
            index_ext,
            shots,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **run_kwargs,
        )
        self.quantum_times.append(time.time() - start)
        return hits

    def _record(self, k, circuit, shots):
        """Acumula los shots de ``k`` en ``schedule`` y ``circuit_statistics``."""
        self.schedule[k] = self.schedule.get(k, 0) + shots
        if k not in self.circuit_statistics:
            self.circuit_statistics[k] = circuit_statistics(circuit)
        self.circuit_statistics[k]["n_shots"] = self.schedule[k]
        if self.save_circuits:
            name = "first_step" if k == 0 else "step_{}".format(k)
            self.circuit_dict.update({name: circuit})

    def quantum_step(self, shift: float, k: int) -> polypus.Circuit:
        """Circuito de un paso: :math:`\\mathcal{G}^k` sobre el oráculo desplazado.

        :math:`\\mathcal{G}` es el operador de Grover del oráculo desplazado
        (con amplitud de referencia ``2*shift``) que amplifica
        :math:`|0\\rangle_c|t\\rangle`. La probabilidad de medir ese estado es
        :math:`\\sin^2((2k+1)\\arcsin(\\alpha/2 + b))`, con :math:`b` = ``shift``.

        Parameters
        ----------
        shift : float
            Shift :math:`b` del paso.
        k : int
            Aplicaciones del operador de Grover.

        Returns
        -------
        polypus.Circuit
        """
        self.shifted_oracle = 2 * shift
        target_ext, index_ext = self._extended_register()
        grover_oracle = grover(self.shifted_oracle, target_ext, index_ext)
        circuit = polypus.Circuit(self.shifted_oracle.num_qubits)
        circuit.compose(self.shifted_oracle)
        circuit.compose(load_qn_gate(grover_oracle, int(k)))
        return circuit

    def first_step(self, shift: float, shots: int, gamma: float, seed=None):
        """Primer paso del RQAE: primera estimación (con signo).

        Mide el oráculo desplazado con amplitud de referencia ``2*shift``:
        :math:`P(0,t) - P(1,t) = 4 x b`, con :math:`x = \\alpha/2` y
        :math:`b` = ``shift``.

        Parameters
        ----------
        shift : float
            Shift :math:`b` del primer paso.
        shots : int
            Medidas (``>= 1``).
        gamma : float
            Probabilidad de fallo del paso.
        seed : int, optional
            Semilla de esta ejecución (sustituye a la de ``run_kwargs``).

        Returns
        -------
        [amplitude_min, amplitude_max] : list of floats
            Cotas de la amplitud interna :math:`x = \\alpha/2`.
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        self.shifted_oracle = 2 * shift
        circuit = self.shifted_oracle
        target_ext, _ = self._extended_register()
        target_diff = [1] + list(self.target)
        hits_sum, hits_diff = self._measure(
            circuit, [target_ext, target_diff], shots, seed
        )
        self._record(0, circuit, shots)
        probability_sum = hits_sum / shots
        probability_diff = hits_diff / shots

        epsilon_probability = RQAE.chebysev_bound(shots, gamma)
        amplitude_max = np.minimum(
            (probability_sum - probability_diff) / (4 * shift)
            + epsilon_probability / (2 * np.abs(shift)),
            1.0,
        )
        amplitude_min = np.maximum(
            (probability_sum - probability_diff) / (4 * shift)
            - epsilon_probability / (2 * np.abs(shift)),
            -1.0,
        )
        return [amplitude_min, amplitude_max], circuit

    def run_step(self, shift: float, shots: int, gamma: float, k: int, seed=None):
        """Paso del RQAE con ``k`` amplificaciones: estrecha el intervalo.

        Mide :math:`\\mathcal{G}^k` aplicado al oráculo desplazado, donde
        :math:`\\mathcal{G}` amplifica :math:`|0\\rangle_c|t\\rangle`, cuya
        amplitud es :math:`\\sin\\theta = x + b`.

        Parameters
        ----------
        shift : float
            Shift :math:`b` del paso.
        shots : int
            Medidas (``>= 1``).
        gamma : float
            Probabilidad de fallo del paso.
        k : int
            Aplicaciones del operador de Grover.
        seed : int, optional
            Semilla de esta ejecución (sustituye a la de ``run_kwargs``).

        Returns
        -------
        [amplitude_min, amplitude_max] : list of floats
            Cotas de la amplitud interna :math:`x = \\alpha/2`.
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        circuit = self.quantum_step(shift, k)
        target_ext, _ = self._extended_register()
        hits = self._measure(circuit, target_ext, shots, seed)
        self._record(k, circuit, shots)
        probability_sum = hits / shots

        epsilon_probability = RQAE.chebysev_bound(shots, gamma)
        probability_max = min(probability_sum + epsilon_probability, 1)
        probability_min = max(probability_sum - epsilon_probability, 0)
        angle_max = np.arcsin(np.sqrt(probability_max)) / (2 * k + 1)
        angle_min = np.arcsin(np.sqrt(probability_min)) / (2 * k + 1)
        amplitude_max = np.sin(angle_max) - shift
        amplitude_min = np.sin(angle_min) - shift
        return [amplitude_min, amplitude_max], circuit

    def rqae(self, ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05):
        """Algoritmo RQAE completo (Algoritmo 1 del paper).

        Devuelve un intervalo para la amplitud :math:`\\alpha` que, con
        probabilidad al menos :math:`1-\\gamma`, contiene el valor real y
        cuya semianchura es como mucho ``epsilon``.

        Rellena ``self.schedule`` (``k`` -> shots acumulados; el primer paso
        es ``k = 0``) y ``self.circuit_statistics`` (``k`` -> estadísticas
        del circuito más ``n_shots``).

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q`` (``> 1``).
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.

        Returns
        -------
        [amplitude_min, amplitude_max] : list of floats
            Cotas de la amplitud :math:`\\alpha`.
        """
        self._check_parameters(ratio, epsilon, gamma)
        self._check_register(self._oracle, self.target, self.index)
        self.schedule = {}
        self.circuit_statistics = {}
        self.circuit_dict = {}
        seed = self.run_kwargs.get("seed", None)
        j = 0  # contador de ejecuciones (para la semilla)

        par = RQAE.rqae_parameters(ratio, epsilon, gamma)
        epsilon = par["epsilon_internal"]
        k_max = par["k_max"]
        gamma_i = par["gamma_i"]
        n_i = par["n_i"]

        #####################################
        # First step
        [amplitude_min, amplitude_max], _ = self.first_step(
            shift=par["shift"], shots=n_i, gamma=gamma_i,
            seed=None if seed is None else seed + j,
        )
        j += 1
        epsilon_amplitude = (amplitude_max - amplitude_min) / 2

        # Consecutive steps
        while epsilon_amplitude > epsilon:
            k = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            k = min(k, k_max)
            shift = -amplitude_min
            if shift > 0:
                shift = min(shift, 0.5)
            if shift < 0:
                shift = max(shift, -0.5)
            [amplitude_min, amplitude_max], _ = self.run_step(
                shift=shift, shots=n_i, gamma=gamma_i, k=k,
                seed=None if seed is None else seed + j,
            )
            j += 1
            epsilon_amplitude = (amplitude_max - amplitude_min) / 2

        return [2 * amplitude_min, 2 * amplitude_max]

    def run(self):
        """Ejecuta el RQAE con los atributos de la clase.

        Returns
        -------
        float
            Estimación de la amplitud :math:`\\alpha`: :math:`(\\alpha_l +
            \\alpha_u)/2` (puede ser negativa). Rellena también ``ae_l``,
            ``ae_u``, ``info``, ``schedule_pdf``, ``oracle_calls``,
            ``max_oracle_depth``, ``run_time`` y ``quantum_time``.
        """
        start = time.time()
        self.quantum_times = []
        [self.ae_l, self.ae_u] = self.rqae(
            ratio=self.ratio, epsilon=self.epsilon, gamma=self.gamma
        )
        # Here we write the bounds of the method
        self.info = RQAE.compute_info(
            ratio=self.ratio, epsilon=self.epsilon, gamma=self.gamma
        )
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
