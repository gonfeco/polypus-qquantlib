"""
Clase BAYESQAE (Bayesian Quantum Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/bayesian_ae.py``. Dado un oráculo :math:`\\mathcal{A}`,
estima la **probabilidad** :math:`a = \\sin^2\\theta` de medir el estado
``target`` en los qubits ``index`` de :math:`\\mathcal{A}|0\\rangle`, según:

    *Alexandra Ramôa and Luis Paulo Santos
    Bayesian Quantum Amplitude Estimation
    https://arxiv.org/abs/2412.04394 (2024)*

La distribución de :math:`\\theta` se representa con partículas ponderadas
(Sequential Monte Carlo). Se parte de un prior, se mide :math:`\\mathcal{A}`
(calentamiento, :math:`m=0`) y, en cada iteración:

1. se elige el control :math:`m_k` (aplicaciones de Grover) que minimiza la
   varianza esperada del posterior (la *utilidad* del experimento), probando
   ``n_evals`` controles al azar dentro de una ventana que se amplía
   (``k_0``, ``R``, ``T``);
2. se mide :math:`\\mathcal{G}^{m_k}\\mathcal{A}|0\\rangle`;
3. se actualiza el posterior con el teorema de Bayes y, si el tamaño efectivo
   de la muestra cae por debajo de ``threshold``, se remuestrea y se perturban
   las partículas con un kernel (Metropolis o Liu-West).

Se para cuando el intervalo creíble de nivel :math:`1-\\alpha` cumple
:math:`a_u - a_l \\leq 2\\epsilon` o tras ``max_iterations`` iteraciones.

**Medidas.** Cada circuito se mide exactamente las veces que le asigna el
algoritmo: ``warm_shots`` en el calentamiento y ``bayes_shots`` en cada
iteración, y :math:`h_k` son las cuentas reales (``measure_hits``). No hay
modo exacto ni un ``shots`` de ejecución aparte: pasar ``shots`` da
``ValueError``.

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
* Sin ``shots``: en el original las iteraciones se ejecutaban con ``shots``
  y se registraban como ``round(p * bayes_shots)``, de modo que el algoritmo
  podía creer que tenía más medidas de las que se habían hecho. Aquí se mide
  con ``warm_shots``/``bayes_shots`` y se registran las cuentas.
  ``quantum_measure_step`` y ``fake_quantum_measure_step`` devuelven aciertos
  (entero) en lugar de una probabilidad.
* **Corrección del kernel de Metropolis:** la propuesta se acepta con
  probabilidad :math:`\\min(1, L_{new}/L_{old})`. En el original se conservaba
  la partícula vieja con probabilidad :math:`\\min(1, L_{old}/L_{new})`, así
  que nunca se aceptaban movimientos a peor y el posterior se estrechaba en
  cada remuestreo (intervalos demasiado optimistas).
* **Corrección del kernel de Liu-West:** las partículas se reflejan a
  :math:`[0, \\pi/2]`. En el original podían salirse y, como
  :math:`\\sin^2` no es monótona fuera de ese intervalo, los intervalos de
  :math:`a` salían invertidos (:math:`a_l > a_u`) con :math:`a` pequeño.
  Metropolis usa la misma reflexión (en el original lanzaba ``ValueError`` si
  la propuesta caía por debajo de :math:`-\\pi`).
* **Corrección de** ``confidence_intervals``: siempre cuantiles ponderados de
  colas iguales en :math:`\\theta`. Con pesos distintos el original ordenaba
  por peso (no era ni colas iguales ni HPD) y fallaba si una partícula pesaba
  más de :math:`1-\\delta/2`.
* Las actualizaciones bayesianas trabajan con log-verosimilitudes
  (log-sum-exp): con ``bayes_shots`` o :math:`m` grandes la verosimilitud del
  original se anulaba en coma flotante y los pesos salían NaN.
* Prior configurable: ``prior="theta"`` (uniforme en :math:`\\theta`, como el
  original) o ``prior="a"`` (uniforme en :math:`a`, como el paper).
* ``seed``: una semilla controla toda la parte clásica (prior, controles,
  remuestreo, kernels y modo ``fake``) y la ejecución (la ejecución ``j`` usa
  ``seed + j``). El original usaba ``np.random`` global.
* El bucle hace exactamente ``max_iterations`` iteraciones (el original hacía
  una más) y avisa con un ``RuntimeWarning`` si termina sin la precisión
  pedida.
* Se rellenan ``schedule`` (``m_k`` -> ``bayes_shots`` acumulados),
  ``circuit_statistics`` (salvo en modo ``fake``), ``theta_l``, ``theta_u`` y
  ``theta``. ``pdf_theta``/``pdf_weights`` conservan la columna ``prior``.
* ``print_info=None`` (o 0) desactiva los mensajes por pantalla.
* El valor por defecto de ``alpha_lw`` es 0.9 también en ``LW_kernel``.
* No hay ``mcz_qlm``: la puerta multicontrolada siempre se construye con el
  multiplexor (ver ``polypus_qquantlib.AA``). Si se pasa, se ignora.

Los nombres públicos son los del original (incluido ``weighted_expectaction``).

Autores del original: Gonzalo Ferro Costas & Alexandra Ramôa
"""

import time
import warnings

import numpy as np
import pandas as pd
import polypus
from scipy.special import logsumexp, xlogy

from polypus_qquantlib.AA.amplitude_amplification import grover
from polypus_qquantlib.AE.mlae_utils import likelihood  # noqa: F401  (API del original)
from polypus_qquantlib.utils.circuit_tools import circuit_statistics
from polypus_qquantlib.utils.data_extracting import measure_hits
from polypus_qquantlib.utils.utils import (
    check_list_type,
    load_qn_gate,
)

_NO_SHOTS = (
    "BAYESQAE does not accept shots: each circuit is measured with the shots of "
    "the algorithm (warm_shots in the warm-up, bayes_shots in the iterations)"
)

__all__ = [
    "BAYESQAE",
    "fold_first_quadrant",
    "posterior_weights",
    "ess",
    "Metropolis_kernel",
    "LW_kernel",
    "bayesian_update",
    "weighted_expectaction",
    "average_expectation",
    "variance_function",
    "confidence_intervals",
]

_KERNELS = ("Metro", "LW")
_PRIORS = ("theta", "a")


def _get_rng(kwargs):
    """``np.random.Generator`` de ``kwargs["rng"]`` o uno nuevo sin semilla."""
    rng = kwargs.get("rng", None)
    return np.random.default_rng() if rng is None else rng


class BAYESQAE:
    """
    Bayesian Quantum Amplitude Estimation (BAYESQAE).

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
        Configuración del algoritmo (valores por defecto del original; entre
        paréntesis, los del paper cuando difieren):

    infrastructure : kwargs, str
        Infraestructura de Polypus (``"local"``, ``"cunqa"``, ``"qmio"``).
        Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus (``"polypus"``, ``"aer"``...). Por defecto
        ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``n_qpus``...).
    seed : kwargs, int
        Semilla de la parte clásica y de la ejecución (la ejecución ``j`` usa
        ``seed + j``; si ``run_kwargs`` trae ``seed``, esa es la base de la
        ejecución). Por defecto ``None`` (no reproducible).
    epsilon : kwargs, float
        Precisión: se para cuando :math:`a_u - a_l \\leq 2\\epsilon`.
        Por defecto 1e-3.
    alpha : kwargs, float
        Nivel del intervalo creíble (:math:`1-\\alpha`). Por defecto 0.05.
    max_iterations : kwargs, int
        Máximo de iteraciones tras el calentamiento. Por defecto 500.
    utility_function : kwargs, callable
        Función :math:`f(\\theta_i, W_i)` cuya esperanza se minimiza para
        elegir el control. Por defecto ``variance_function``.
    n_evals : kwargs, int
        Controles probados en cada iteración. Por defecto 50.
    k_0 : kwargs, int
        Ventana inicial de controles: :math:`[0, k_0 \\cdot n_{evals})`.
        Por defecto 2 (paper: 1).
    R, T : kwargs, int
        Si el control elegido está entre los ``R`` mayores probados ``T``
        veces, la ventana pasa a :math:`[m_{max}, 2m_{max})`. Por defecto 3.
    particles : kwargs, int
        Partículas del SMC. Por defecto 1000 (paper: 5000).
    prior : kwargs, str
        ``"theta"`` (uniforme en :math:`\\theta\\in[0,\\pi/2]`, por defecto) o
        ``"a"`` (uniforme en :math:`a\\in[0,1]`, como el paper).
    threshold : kwargs, float
        Se remuestrea si el tamaño efectivo de la muestra es menor que
        ``threshold * particles``. Por defecto 0.5.
    kernel : kwargs, str
        Kernel de perturbación: ``"Metro"`` (por defecto) o ``"LW"``.
    alpha_lw : kwargs, float
        Parámetro del kernel de Liu-West. Por defecto 0.9.
    c : kwargs, float
        Escala de la propuesta de Metropolis. Por defecto 2.38.
    warm_shots : kwargs, int
        Medidas del calentamiento (:math:`m=0`). Por defecto 1 (paper: 50).
    bayes_shots : kwargs, int
        Medidas de cada iteración. Por defecto 1.
    control_bayes_shots : kwargs, int
        Medidas de los experimentos hipotéticos con que se calcula la
        utilidad. Por defecto 1.
    fake : kwargs, bool
        Si ``True``, no se ejecutan circuitos: la probabilidad se muestrea de
        una binomial con :math:`\\sin^2((2m+1)\\theta_{good})` y
        ``warm_shots``/``bayes_shots`` medidas. Útil porque simular muchos
        Grover es caro.
    theta_good : kwargs, float
        :math:`\\theta` real para el modo ``fake``.
    save_smc_prob : kwargs, int
        Cada cuántas iteraciones se guardan las partículas en ``pdf_theta``
        y ``pdf_weights``. Por defecto 10.
    print_info : kwargs, int
        Cada cuántas iteraciones se imprime el estado (``None`` o 0: nunca).
        Por defecto 10.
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
        self.seed = kwargs.get("seed", None)

        # Condición de parada
        self.epsilon = kwargs.get("epsilon", 1.0e-3)
        self.alpha = kwargs.get("alpha", 0.05)
        self.max_iterations = kwargs.get("max_iterations", 500)
        # Utilidad y control
        self.utility_function = kwargs.get("utility_function", variance_function)
        self.n_evals = kwargs.get("n_evals", 50)
        self.k_0 = kwargs.get("k_0", 2)
        self.R = kwargs.get("R", 3)
        self.T = kwargs.get("T", 3)
        # Partículas
        self.particles = kwargs.get("particles", 1000)
        self.prior = kwargs.get("prior", "theta")
        self.threshold = kwargs.get("threshold", 0.5)
        self.kernel = kwargs.get("kernel", "Metro")
        self.alpha_lw = kwargs.get("alpha_lw", 0.9)
        self.c = kwargs.get("c", 2.38)
        # Guardado y mensajes
        self.save_smc_prob = kwargs.get("save_smc_prob", 10)
        self.print_info = kwargs.get("print_info", 10)
        # Shots: solo los del algoritmo
        if "shots" in kwargs:
            raise ValueError(_NO_SHOTS)
        self.warm_shots = kwargs.get("warm_shots", 1)
        self.bayes_shots = kwargs.get("bayes_shots", 1)
        self.control_bayes_shots = kwargs.get("control_bayes_shots", 1)
        # Simulación sin circuitos
        self.fake = kwargs.get("fake", False)
        self.theta_good = kwargs.get("theta_good", None)

        self._check_parameters(self._configuration())

        # Operador de Grover
        self._grover_oracle = grover(self._oracle, self.target, self.index)

        # Resultados
        self.ae_l = None
        self.ae_u = None
        self.ae = None
        self.theta_l = None
        self.theta_u = None
        self.theta = None

        self.circuit_statistics = None
        self.time_pdf = None
        self.run_time = None
        self.schedule = {}
        self.oracle_calls = None
        self.max_oracle_depth = None
        self.schedule_pdf = None
        self.quantum_times = []
        self.quantum_time = None

        # Distribuciones SMC guardadas
        self.pdf_theta = None
        self.pdf_weights = None

        # Evolución del algoritmo
        self.outcome_list = None
        self.control_list = None
        self.shots_list = None
        self.mean_a = None
        self.lower_a = None
        self.upper_a = None
        self.pdf_estimation = None

        # Estado interno de optimize_control
        self.m_min = None
        self.m_max = None
        self.first_interval = True
        self.interval_change_counter = 0

        # Generador de la parte clásica y contador de ejecuciones
        self._rng = np.random.default_rng(self.seed)
        self._n_runs = 0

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
    def _configuration(self, **kwargs):
        """Atributos del algoritmo, sobrescritos por ``kwargs``."""
        if "shots" in kwargs:
            raise ValueError(_NO_SHOTS)
        names = [
            "epsilon", "alpha", "max_iterations", "utility_function",
            "n_evals", "k_0", "R", "T", "particles", "prior", "threshold",
            "kernel", "alpha_lw", "c", "save_smc_prob", "print_info",
            "warm_shots", "bayes_shots", "control_bayes_shots",
            "fake", "theta_good",
        ]
        return {name: kwargs.get(name, getattr(self, name)) for name in names}

    def _check_parameters(self, conf):
        if not conf["epsilon"] > 0:
            raise ValueError("epsilon must be > 0")
        if not 0 < conf["alpha"] < 1:
            raise ValueError("alpha must be in (0, 1)")
        if int(conf["max_iterations"]) < 0:
            raise ValueError("max_iterations must be >= 0")
        for name in ("n_evals", "k_0", "R", "T", "particles", "warm_shots",
                     "bayes_shots", "control_bayes_shots"):
            if int(conf[name]) < 1:
                raise ValueError(f"{name} must be >= 1")
        if conf["kernel"] not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}")
        if conf["prior"] not in _PRIORS:
            raise ValueError(f"prior must be one of {_PRIORS}")
        if conf["fake"] and conf["theta_good"] is None:
            raise ValueError("fake=True necesita theta_good")

    def _execution_seed(self):
        """Semilla de la siguiente ejecución (``None`` si no hay semilla)."""
        base = self.run_kwargs.get("seed", self.seed)
        return None if base is None else int(base) + self._n_runs

    #####################################################################
    def quantum_step(self, m_k: int) -> polypus.Circuit:
        """Circuito :math:`\\mathcal{G}^{m_k}\\mathcal{A}`.

        Parameters
        ----------
        m_k : int
            Aplicaciones del operador de Grover.

        Returns
        -------
        polypus.Circuit
        """
        circuit = polypus.Circuit(self.oracle.num_qubits)
        circuit.compose(self.oracle)
        circuit.compose(load_qn_gate(self._grover_oracle, int(m_k)))
        return circuit

    def quantum_measure_step(self, m_k: int, n_k: int, seed=None):
        """Mide :math:`\\mathcal{G}^{m_k}\\mathcal{A}|0\\rangle`.

        Parameters
        ----------
        m_k : int
            Aplicaciones del operador de Grover.
        n_k : int
            Medidas (``>= 1``).
        seed : int, optional
            Semilla de esta ejecución (sustituye a la de ``run_kwargs``).

        Returns
        -------
        h_k : int
            Veces que se midió el estado objetivo.
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        circuit = self.quantum_step(m_k)
        run_kwargs = dict(self.run_kwargs)
        if seed is not None:
            run_kwargs["seed"] = int(seed)
        h_k = measure_hits(
            circuit,
            self.target,
            self.index,
            n_k,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **run_kwargs,
        )
        return h_k, circuit

    def fake_quantum_measure_step(self, m_k: int, n_k: int, theta_good=None, rng=None):
        """Simula la medida sin circuito (experimento binomial).

        Parameters
        ----------
        m_k : int
            Aplicaciones del operador de Grover.
        n_k : int
            Medidas (``>= 1``).
        theta_good : float
            :math:`\\theta` real.
        rng : numpy.random.Generator, optional
            Generador de números aleatorios (por defecto, el de la clase).

        Returns
        -------
        h_k : int
            Aciertos simulados (binomial).
        """
        if theta_good is None:
            raise ValueError("theta_good parameter needed for fake simulation")
        rng = self._rng if rng is None else rng
        p_m = np.sin((2 * int(m_k) + 1) * theta_good) ** 2
        if int(n_k) != n_k or int(n_k) < 1:
            raise ValueError(f"n_k must be an integer >= 1 (received {n_k!r})")
        return int(rng.binomial(int(n_k), p_m))

    def _measure(self, m_k, n_k, conf):
        """Aciertos del objetivo con ``m_k`` Grover y ``n_k`` medidas."""
        start = time.time()
        if conf["fake"]:
            h_k = self.fake_quantum_measure_step(m_k, n_k, conf["theta_good"])
        else:
            h_k, circuit = self.quantum_measure_step(
                m_k, n_k, seed=self._execution_seed()
            )
            if m_k not in self.circuit_statistics:
                self.circuit_statistics[m_k] = circuit_statistics(circuit)
        self._n_runs += 1
        self.quantum_times.append(time.time() - start)
        return h_k

    def optimize_control(self, thetas, weights, control_bayes_shots, **kwargs):
        """Control :math:`m_k` que minimiza la utilidad esperada.

        Prueba ``n_evals`` controles al azar en :math:`[m_{min}, m_{max})`
        (al principio :math:`[0, k_0 n_{evals})`) y devuelve el de menor
        ``average_expectation``. Cada vez que el elegido está entre los ``R``
        mayores probados suma un acierto; con ``T`` aciertos la ventana pasa
        a :math:`[m_{max}, 2m_{max})` (algoritmo 8 del paper).

        Parameters
        ----------
        thetas : numpy array
            Partículas del prior.
        weights : numpy array
            Pesos del prior.
        control_bayes_shots : int
            Medidas de los experimentos hipotéticos.
        kwargs : ``n_evals``, ``k_0``, ``R``, ``T``, ``utility_function``,
            ``rng``.

        Returns
        -------
        m_opt : int
            Control óptimo.
        """
        rng = kwargs.get("rng", self._rng)
        n_evals = int(kwargs.get("n_evals", self.n_evals))
        k_0 = int(kwargs.get("k_0", self.k_0))
        window_r = kwargs.get("R", self.R)
        window_t = kwargs.get("T", self.T)
        if "utility_function" not in kwargs:
            kwargs = dict(kwargs, utility_function=self.utility_function)

        if self.first_interval:
            self.m_min = 0
            self.m_max = k_0 * n_evals
        test_controls = rng.integers(self.m_min, self.m_max, n_evals)
        values_ = [
            average_expectation(thetas, weights, int(m_), control_bayes_shots, **kwargs)
            for m_ in test_controls
        ]
        m_opt = int(test_controls[np.argmin(values_)])
        # ¿Está entre los R mayores controles probados?
        if np.sum(test_controls >= m_opt) <= window_r:
            self.interval_change_counter = self.interval_change_counter + 1
        if window_t == self.interval_change_counter:
            if self.first_interval:
                self.first_interval = False
            self.m_min = self.m_max
            self.m_max = 2 * self.m_min
            self.interval_change_counter = 0
        return m_opt

    def _record(self, m_k, n_k, h_k):
        """Guarda el experimento: ``h_k`` aciertos en ``n_k`` medidas."""
        self.control_list.append(int(m_k))
        self.shots_list.append(int(n_k))
        self.outcome_list.append(int(h_k))
        self.schedule[int(m_k)] = self.schedule.get(int(m_k), 0) + int(n_k)
        if int(m_k) in self.circuit_statistics:
            self.circuit_statistics[int(m_k)]["n_shots"] = self.schedule[int(m_k)]

    def _estimate(self, thetas, weights, alpha):
        """Media e intervalo creíble de :math:`a` del posterior."""
        theta_l, theta_u = confidence_intervals(thetas, weights, alpha)
        a_l = np.sin(theta_l) ** 2
        a_u = np.sin(theta_u) ** 2
        self.lower_a.append(a_l)
        self.upper_a.append(a_u)
        self.mean_a.append(float((np.sin(thetas) ** 2) @ weights))
        return a_l, a_u

    def bayesqae(self, **kwargs):
        """Algoritmo BAE.

        Parameters
        ----------
        kwargs : dictionary
            Cualquier parámetro de la clase, para sobrescribirlo en esta
            ejecución.

        Returns
        -------
        a_m : float
            Media del posterior de :math:`a`.
        a_l : float
            Cota inferior del intervalo creíble.
        a_u : float
            Cota superior del intervalo creíble.
        """
        conf = self._configuration(**kwargs)
        self._check_parameters(conf)
        # Estado interno
        self.first_interval = True
        self.interval_change_counter = 0
        self.quantum_times = []
        self.schedule = {}
        self.circuit_statistics = {}
        self._rng = np.random.default_rng(self.seed)
        self._n_runs = 0

        smc_conf = {
            "threshold": conf["threshold"],
            "kernel": conf["kernel"],
            "c": conf["c"],
            "alpha_lw": conf["alpha_lw"],
            "n_evals": conf["n_evals"],
            "k_0": conf["k_0"],
            "R": conf["R"],
            "T": conf["T"],
            "utility_function": conf["utility_function"],
            "rng": self._rng,
        }
        alpha = conf["alpha"]
        epsilon = conf["epsilon"]
        max_iterations = int(conf["max_iterations"])
        save_smc_prob = conf["save_smc_prob"]
        print_info = conf["print_info"]

        # Prior
        particles = int(conf["particles"])
        if conf["prior"] == "theta":
            theta_prior = self._rng.uniform(0.0, 0.5 * np.pi, particles)
        else:
            theta_prior = np.arcsin(np.sqrt(self._rng.uniform(0.0, 1.0, particles)))
        weights_prior = np.ones(particles) / particles
        saved_theta = {"prior": theta_prior}
        saved_weights = {"prior": weights_prior}

        self.outcome_list = []
        self.control_list = []
        self.shots_list = []
        self.mean_a = []
        self.lower_a = []
        self.upper_a = []

        ################## WARM UP ###################
        h_0 = self._measure(0, conf["warm_shots"], conf)
        self._record(0, conf["warm_shots"], h_0)
        theta_posterior, weights_posterior = bayesian_update(
            theta_prior, weights_prior,
            self.control_list, self.shots_list, self.outcome_list,
            **smc_conf,
        )
        saved_theta["WarmPosterior"] = theta_posterior
        saved_weights["WarmPosterior"] = weights_posterior
        a_l, a_u = self._estimate(theta_posterior, weights_posterior, alpha)

        ################## LOOP ########################
        counter = 0
        while (a_u - a_l > 2 * epsilon) and counter < max_iterations:
            optimal_control = self.optimize_control(
                theta_posterior, weights_posterior,
                conf["control_bayes_shots"], **smc_conf,
            )
            h_m = self._measure(optimal_control, conf["bayes_shots"], conf)
            self._record(optimal_control, conf["bayes_shots"], h_m)
            theta_posterior, weights_posterior = bayesian_update(
                theta_posterior, weights_posterior,
                self.control_list, self.shots_list, self.outcome_list,
                **smc_conf,
            )
            a_l, a_u = self._estimate(theta_posterior, weights_posterior, alpha)
            if save_smc_prob and counter % save_smc_prob == 0:
                saved_theta[f"c_{counter}"] = theta_posterior
                saved_weights[f"c_{counter}"] = weights_posterior
            if print_info and counter % print_info == 0:
                print(
                    f"{counter}: optimal_control: {optimal_control}. "
                    f"output:{self.outcome_list[-1]}, interval: {0.5 * (a_u - a_l)}"
                )
            counter = counter + 1

        if a_u - a_l > 2 * epsilon:
            warnings.warn(
                "BAYESQAE stopped without reaching the requested precision after "
                f"max_iterations = {max_iterations} iterations "
                f"(a_u - a_l = {a_u - a_l:.3e} > 2 * epsilon = {2 * epsilon:.3e}).",
                RuntimeWarning,
                stacklevel=2,
            )
        saved_theta["final_posterior"] = theta_posterior
        saved_weights["final_posterior"] = weights_posterior
        self.pdf_theta = pd.DataFrame(saved_theta)
        self.pdf_weights = pd.DataFrame(saved_weights)
        return self.mean_a[-1], self.lower_a[-1], self.upper_a[-1]

    def run(self):
        """Ejecuta BAE con los atributos de la clase.

        Returns
        -------
        float
            Estimación de :math:`a` (media del posterior). Rellena también
            ``ae_l``, ``ae_u``, ``theta_l``, ``theta_u``, ``theta``,
            ``schedule_pdf`` (``m_k``, ``shots``, ``h_k`` de cada paso),
            ``oracle_calls``, ``max_oracle_depth``, ``run_time``,
            ``quantum_time`` y ``pdf_estimation``.
        """
        start = time.time()
        self.ae, self.ae_l, self.ae_u = self.bayesqae()
        self.run_time = time.time() - start
        self.theta_l = np.arcsin(np.sqrt(self.ae_l))
        self.theta_u = np.arcsin(np.sqrt(self.ae_u))
        self.theta = np.arcsin(np.sqrt(self.ae))
        self.schedule_pdf = pd.DataFrame(
            [self.control_list, self.shots_list, self.outcome_list],
            index=["m_k", "shots", "h_k"],
        ).T
        self.oracle_calls = np.sum(
            self.schedule_pdf["shots"] * (2 * self.schedule_pdf["m_k"] + 1)
        )
        self.max_oracle_depth = np.max(2 * self.schedule_pdf["m_k"] + 1)
        self.quantum_time = sum(self.quantum_times)
        self.pdf_estimation = pd.DataFrame(
            [self.mean_a, self.lower_a, self.upper_a],
            index=["mean", "lower", "upper"],
        ).T
        return self.ae


#########################################################################
# Funciones del SMC
#########################################################################


def fold_first_quadrant(theta):
    """Refleja ángulos a :math:`[0, \\pi/2]` conservando :math:`\\sin^2`.

    La verosimilitud :math:`\\sin^2((2m+1)\\theta)` es simétrica respecto a
    :math:`0` y :math:`\\pi/2` y tiene periodo :math:`\\pi`, así que
    :math:`\\theta \\to \\theta \\bmod \\pi` y luego
    :math:`\\theta \\to \\pi-\\theta` si pasa de :math:`\\pi/2`.

    Parameters
    ----------
    theta : numpy array
        Ángulos cualesquiera.

    Returns
    -------
    numpy array
        Ángulos en :math:`[0, \\pi/2]`.
    """
    theta_ = np.mod(theta, np.pi)
    return np.where(theta_ > 0.5 * np.pi, np.pi - theta_, theta_)


def _log_likelihood(thetas, m_k, n_k, o_k):
    """Log-verosimilitud con :math:`0\\log 0 = 0` (vectorizada en ``thetas``)."""
    angle = (2 * m_k + 1) * np.asarray(thetas)
    return xlogy(o_k, np.sin(angle) ** 2) + xlogy(n_k - o_k, np.cos(angle) ** 2)


def _reweight(thetas, weights, m_k, n_k, o_k):
    """Pesos del posterior y log de la evidencia :math:`\\sum_i L_i W_i`."""
    with np.errstate(divide="ignore"):
        log_w = np.log(weights) + _log_likelihood(thetas, m_k, n_k, o_k)
    log_evidence = logsumexp(log_w)
    if not np.isfinite(log_evidence):
        # Resultado imposible con todas las partículas: el posterior no
        # está definido; se devuelven los pesos de entrada.
        return np.asarray(weights, dtype=float).copy(), -np.inf
    return np.exp(log_w - log_evidence), log_evidence


def posterior_weights(thetas, weights, m_k, n_k, o_k):
    """Pesos del posterior tras un experimento :math:`(m_k, n_k, o_k)`.

    :math:`W^{post}_i \\propto L(\\theta_i | o_k; m_k, n_k) W_i`, calculado
    con log-verosimilitudes para que no desborde. Si el resultado es imposible
    con todas las partículas, devuelve los pesos de entrada.

    Parameters
    ----------
    thetas : numpy array
        Partículas del prior.
    weights : numpy array
        Pesos del prior.
    m_k : int
        Aplicaciones del operador de Grover.
    n_k : int
        Medidas del experimento.
    o_k : int
        Aciertos del experimento.

    Returns
    -------
    posterior_weights_ : numpy array
        Pesos normalizados del posterior.
    """
    return _reweight(thetas, weights, m_k, n_k, o_k)[0]


def ess(weights):
    """Tamaño efectivo de la muestra: :math:`(\\sum W)^2 / \\sum W^2`.

    Parameters
    ----------
    weights : numpy array
        Pesos.

    Returns
    -------
    float
    """
    return np.sum(weights) ** 2 / np.sum(weights**2)


def Metropolis_kernel(theta, m_k, n_k, o_k, **kwargs):  # noqa: N802  (nombre del original)
    """Kernel de Metropolis para perturbar las partículas tras remuestrear.

    Propuesta :math:`\\theta' \\sim N(\\theta, c\\,\\sigma_\\theta)`, reflejada
    a :math:`[0, \\pi/2]`, que se acepta con probabilidad
    :math:`\\min(1, L(\\theta')/L(\\theta))`, con :math:`L` la verosimilitud de
    todos los experimentos. Deja invariante el posterior (prior uniforme en
    :math:`\\theta`).

    Parameters
    ----------
    theta : numpy array
        Partículas (con pesos iguales).
    m_k, n_k, o_k : list
        Controles, medidas y aciertos de todos los experimentos.
    kwargs : ``c`` (escala, por defecto 2.38), ``rng``.

    Returns
    -------
    new_theta : numpy array
        Partículas perturbadas.
    """
    rng = _get_rng(kwargs)
    c_ = kwargs.get("c", 2.38)
    theta = np.asarray(theta, dtype=float)
    new_theta = fold_first_quadrant(rng.normal(theta, c_ * theta.std()))

    like_old = sum(_log_likelihood(theta, m, n, o) for m, n, o in zip(m_k, n_k, o_k))
    like_new = sum(_log_likelihood(new_theta, m, n, o) for m, n, o in zip(m_k, n_k, o_k))
    with np.errstate(invalid="ignore"):
        delta = like_new - like_old
    # -inf - (-inf) = nan: ambas imposibles, se conserva la vieja
    delta = np.where(np.isnan(delta), -np.inf, delta)
    accept_probability = np.exp(np.minimum(delta, 0.0))
    accept = rng.random(theta.size) < accept_probability
    return np.where(accept, new_theta, theta)


def LW_kernel(theta, **kwargs):  # noqa: N802  (nombre del original)
    """Kernel de Liu-West para perturbar las partículas tras remuestrear.

    :math:`\\theta' \\sim N(\\alpha\\theta + (1-\\alpha)\\bar\\theta,
    \\sqrt{1-\\alpha^2}\\,\\sigma_\\theta)`, reflejada a :math:`[0, \\pi/2]`.

    Parameters
    ----------
    theta : numpy array
        Partículas (con pesos iguales).
    kwargs : ``alpha_lw`` (por defecto 0.9), ``rng``.

    Returns
    -------
    new_theta : numpy array
        Partículas perturbadas.
    """
    rng = _get_rng(kwargs)
    alpha_lw = kwargs.get("alpha_lw", 0.9)
    theta = np.asarray(theta, dtype=float)
    mean_ = np.mean(theta)
    new_mean = alpha_lw * theta + (1.0 - alpha_lw) * mean_
    new_std = np.sqrt(1.0 - alpha_lw**2) * theta.std()
    return fold_first_quadrant(rng.normal(new_mean, new_std))


def bayesian_update(thetas, weights, m_k, n_k, o_k, resample=True, **kwargs):
    """Posterior SMC tras el último experimento, con remuestreo opcional.

    Los pesos se actualizan con el último experimento (``m_k[-1]``,
    ``n_k[-1]``, ``o_k[-1]``). Si ``resample`` y el tamaño efectivo de la
    muestra es menor que ``threshold * len(thetas)``, se remuestrea (pesos
    iguales) y se perturba con el kernel elegido; Metropolis usa todos los
    experimentos.

    Parameters
    ----------
    thetas : numpy array
        Partículas del prior.
    weights : numpy array
        Pesos del prior.
    m_k, n_k, o_k : list
        Controles, medidas y aciertos de todos los experimentos.
    resample : bool
        Permite remuestrear.
    kwargs : ``threshold`` (0.5), ``kernel`` (``"Metro"`` o ``"LW"``),
        ``c``, ``alpha_lw``, ``rng``.

    Returns
    -------
    new_thetas : numpy array
        Partículas del posterior.
    posterior_weights_ : numpy array
        Pesos del posterior.
    """
    threshold = kwargs.get("threshold", 0.5)
    kernel = kwargs.get("kernel", "Metro")
    thetas = np.asarray(thetas, dtype=float)
    posterior_weights_ = posterior_weights(thetas, weights, m_k[-1], n_k[-1], o_k[-1])

    if not resample or ess(posterior_weights_) >= threshold * len(posterior_weights_):
        return thetas, posterior_weights_

    rng = _get_rng(kwargs)
    thetas_ = rng.choice(thetas, p=posterior_weights_, size=len(thetas))
    posterior_weights_ = np.ones(len(thetas)) / len(thetas)
    if kernel == "Metro":
        new_thetas = Metropolis_kernel(thetas_, m_k, n_k, o_k, **kwargs)
    elif kernel == "LW":
        new_thetas = LW_kernel(thetas_, **kwargs)
    else:
        raise ValueError("Plese select a kernel for resampling: Metro or LW")
    return new_thetas, posterior_weights_


def weighted_expectaction(thetas, weights, m_k, n_k, o_k, **kwargs):
    """Utilidad condicionada a un resultado, ponderada por su probabilidad.

    .. math::
        P(o_k; m_k) \\cdot E_{P(\\theta|o_k; m_k)}[f(\\theta)],
        \\quad P(o_k; m_k) = \\sum_i L(\\theta_i|o_k; m_k, n_k) W_i

    El posterior hipotético se calcula sin remuestrear.

    Parameters
    ----------
    thetas : numpy array
        Partículas del prior.
    weights : numpy array
        Pesos del prior.
    m_k : int
        Control del experimento hipotético.
    n_k : int
        Medidas del experimento hipotético.
    o_k : int
        Aciertos del experimento hipotético.
    kwargs : ``utility_function`` (obligatorio).

    Returns
    -------
    float
    """
    utility_function = kwargs.get("utility_function", None)
    if utility_function is None:
        raise ValueError("Provide a utility_function")
    post_weights, log_evidence = _reweight(thetas, weights, m_k, n_k, o_k)
    outcome_probability = np.exp(log_evidence)
    if outcome_probability == 0.0:
        return 0.0
    return utility_function(np.asarray(thetas, dtype=float), post_weights) * outcome_probability


def average_expectation(thetas, weights, m_k, n_k, **kwargs):
    """Utilidad de un experimento: :math:`\\sum_{o=0}^{n_k}` ``weighted_expectaction``.

    Es la esperanza de :math:`f` en el posterior, promediada sobre todos los
    resultados posibles del experimento :math:`(m_k, n_k)`.

    Parameters
    ----------
    thetas : numpy array
        Partículas del prior.
    weights : numpy array
        Pesos del prior.
    m_k : int
        Control del experimento hipotético.
    n_k : int
        Medidas del experimento hipotético.
    kwargs : ``utility_function`` (obligatorio).

    Returns
    -------
    float
    """
    return float(np.sum([
        weighted_expectaction(thetas, weights, m_k, n_k, o_k, **kwargs)
        for o_k in range(int(n_k) + 1)
    ]))


def variance_function(thetas, weights, **kwargs):
    """Varianza de :math:`\\theta` bajo la distribución SMC.

    Parameters
    ----------
    thetas : numpy array
        Partículas.
    weights : numpy array
        Pesos (normalizados).

    Returns
    -------
    float
    """
    mean_expectation = thetas @ weights
    return ((thetas - mean_expectation) ** 2) @ weights


def confidence_intervals(thetas, weights, delta):
    """Intervalo creíble de colas iguales de nivel :math:`1-\\delta` en :math:`\\theta`.

    Ordena las partículas por :math:`\\theta`, acumula los pesos y devuelve
    los cuantiles :math:`\\delta/2` y :math:`1-\\delta/2`: la primera
    partícula con masa acumulada mayor que :math:`\\delta/2` y la primera con
    masa acumulada al menos :math:`1-\\delta/2`. Así, fuera del intervalo
    queda como mucho :math:`\\delta/2` de masa por cada lado, y repetir una
    partícula equivale a sumar su peso. (Con pesos iguales, el original
    tomaba como extremo superior la partícula anterior a esta.) Si una
    partícula concentra casi toda la masa, el intervalo se reduce a ella.
    Con :math:`\\theta\\in[0,\\pi/2]` se traslada directamente a
    :math:`a = \\sin^2\\theta`.

    Parameters
    ----------
    thetas : numpy array
        Partículas.
    weights : numpy array
        Pesos.
    delta : float
        :math:`1-\\delta` es el nivel del intervalo.

    Returns
    -------
    theta_l : float
        Cota inferior.
    theta_u : float
        Cota superior.
    """
    thetas = np.asarray(thetas, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(thetas, kind="stable")
    sorted_thetas = thetas[order]
    cumulative = np.cumsum(weights[order])
    total = cumulative[-1]
    if abs(total - 1.0) > 1e-12:
        cumulative = cumulative / total
    last = len(thetas) - 1
    i_l = min(int(np.searchsorted(cumulative, 0.5 * delta, side="right")), last)
    i_u = min(int(np.searchsorted(cumulative, 1.0 - 0.5 * delta, side="left")), last)
    return sorted_thetas[i_l], sorted_thetas[i_u]
