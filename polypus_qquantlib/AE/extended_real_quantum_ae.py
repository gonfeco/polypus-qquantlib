"""
Clase eRQAE (extended RQAE) en Polypus.

Port de ``QQuantLib/AE/extended_real_quantum_ae.py``. Es una variante de RQAE
(ver :class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE`) en la que el
usuario **guía** la evolución del algoritmo con dos listas (*schedules*) de
la misma longitud: una para las amplificaciones :math:`k` y otra para las
probabilidades de fallo :math:`\\gamma_i` de cada paso (un enfoque parecido
al de MLAE). Las listas se generan con las funciones de este módulo:

1. ``schedule_exponential_constant``: :math:`k` exponencial, :math:`\\gamma_i`
   constante (tipo ``"exp_const"``).
2. ``schedule_exponential_exponential``: :math:`k` y :math:`\\gamma_i`
   exponenciales (``"exp_exp"``).
3. ``schedule_linear_linear``: :math:`k` y :math:`\\gamma_i` lineales
   (``"linear_linear"``).
4. ``schedule_linear_constant``: :math:`k` lineal, :math:`\\gamma_i`
   constante (``"linear_const"``).

y se eligen con ``select_schedule`` a partir del kwarg ``erqae_schedule``::

    {"type": type, "ratio_slope_k": ratio_slope_k, "ratio_slope_gamma": ratio_slope_gamma}

En el paso :math:`i` la amplificación que se usa, :math:`k_{exp}`, sale del
intervalo actual (como en RQAE); el schedule fija cuántos shots se hacen: los
necesarios para que el siguiente paso pueda usar al menos la amplificación
programada :math:`k_{i+1}`,

.. math::
    \\epsilon^p_i = \\tfrac{1}{2}\\sin^2\\left(\\dfrac{\\pi}{4}
    \\dfrac{2k_i+1}{2k_{i+1}+3}\\right), \\qquad
    N_i = \\left\\lceil\\dfrac{1}{2(\\epsilon^p_i)^2}\\ln\\dfrac{2}{\\gamma_i}\\right\\rceil

(no menos precisión de la necesaria para terminar ya). Cuando se acaba el
schedule se hace un último paso con la precisión necesaria para llegar a
``epsilon``. Las cotas dependen del schedule elegido: **no hay cotas
teóricas**.

Diferencias con el original:

* Las del port de RQAE: Polypus (``infrastructure``, ``backend``,
  ``run_kwargs``; con ``seed``, la ejecución ``j`` usa ``seed + j``),
  ``index`` = todo el registro, ``epsilon`` y ``gamma`` en :math:`(0, 1)`,
  ``circuit_statistics`` se rellena.
* **Fallo corregido:** el original no vaciaba ``schedule`` ni
  ``quantum_times`` al empezar: una segunda ejecución sumaba los shots de la
  anterior. Ahora se vacían ``schedule``, ``circuit_statistics`` y
  ``circuit_dict`` en ``erqae`` y ``quantum_times`` en ``run``.
* Los schedules se calculan de nuevo en ``run`` (con ``erqae_schedule``,
  ``epsilon`` y ``gamma`` actuales); el original solo lo hacía en
  ``__init__``.
* Un schedule con menos de dos pasos (p. ej. ``exp_exp`` con un ``epsilon``
  grosero) da ``ValueError`` con un mensaje claro (el original fallaba con
  ``IndexError``). Las dos listas deben tener la misma longitud.
* El kwarg ``q`` no se usa (se acepta y se ignora, como en el original).
* Docstrings corregidos.

Las funciones de schedule son las del original, sin cambios (calculan la
amplificación máxima con el ``epsilon`` del usuario, no con ``epsilon/2``:
es solo una guía, el algoritmo comprueba la precisión con el intervalo).

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import pandas as pd

from polypus_qquantlib.AE.real_quantum_ae import RQAE

__all__ = [
    "eRQAE",
    "schedule_exponential_constant",
    "schedule_exponential_exponential",
    "schedule_linear_linear",
    "schedule_linear_constant",
    "select_schedule",
]


def schedule_exponential_constant(epsilon=1.0e-2, gamma=0.05, ratio=2):
    """
    Schedule exponencial para la amplificación y constante para gamma.

    Parameters
    ----------
    epsilon : float
        Precisión buscada.
    gamma : float
        Probabilidad de fallo total.
    ratio : float
        Ratio de amplificación (:math:`k_{i+1} = ratio \\cdot k_i`).

    Returns
    -------
    k_list : list
        Amplificación (aplicaciones del operador de Grover) de cada paso; el
        primero es 0 (paso del signo) y el último la amplificación máxima.
    gamma_list : list
        Probabilidad de fallo de cada paso (:math:`\\gamma` / número de pasos).
    """
    # This is the maximum amplification of the algorithm
    # it depends of the desired epsilon
    bigk_max_next = 0.5 / np.arcsin(2 * epsilon) - 2.0
    k_max_next = np.ceil((bigk_max_next - 1) / 2)

    # The first step allways must be 0 because in the first step
    # we do not amplify. We want the sign
    k_ = 0
    # We want a exponential schedule for the amplification
    k_next = ratio
    bigk_next = 2 * k_next + 1
    k_list = [k_]
    while bigk_next < bigk_max_next:
        k_ = k_next
        k_next = k_ * ratio
        bigk_next = 2 * k_next + 1
        k_list.append(int(np.ceil(k_)))
    # We add the maximum amplification to the schedule
    k_list.append(k_max_next)
    # For the gamma we want a constant schedule
    gamma_i = gamma / len(k_list)
    gamma_list = [gamma_i] * len(k_list)
    return k_list, gamma_list


def schedule_exponential_exponential(epsilon, gamma, ratio_epsilon, ratio_gamma):
    """
    Schedule exponencial para la amplificación y para gamma.

    Parameters
    ----------
    epsilon : float
        Precisión buscada.
    gamma : float
        Probabilidad de fallo total.
    ratio_epsilon : float
        Ratio de amplificación (se usa su valor absoluto).
    ratio_gamma : float
        Ratio de gamma. Positivo: gamma pequeña al principio y creciente;
        negativo: gamma grande al principio y decreciente.

    Returns
    -------
    k_list : list
        Amplificación de cada paso (el primero es 0). A diferencia de los
        demás schedules, no se añade la amplificación máxima al final.
    gamma_list : list
        Probabilidad de fallo de cada paso (suman ``gamma``).
    """
    # This is the maximum amplification of the algorithm
    # it depends of the desired epsilon
    bigk_max_next = 0.5 / np.arcsin(2 * epsilon) - 2.0
    # The first step allways must be 0 because in the first step
    # we do not amplify. We want the sign
    k_ = 0
    # We want a exponential schedule for the amplification
    k_next = np.abs(ratio_epsilon)
    bigk_next = 2 * k_next + 1
    k_list = [k_]
    while bigk_next < bigk_max_next:
        k_ = k_next
        k_next = k_ * np.abs(ratio_epsilon)
        bigk_next = 2 * k_next + 1
        k_list.append(k_)
    #Schedule for gamma: we want exponential schedule
    gamma_i = [np.abs(ratio_gamma) ** i for i in range(len(k_list))]
    cte = np.sum(gamma_i) / gamma
    gamma_list = [gm / cte for gm in gamma_i]
    if ratio_gamma < 0:
        gamma_list.reverse()
    return k_list, gamma_list


def schedule_linear_linear(epsilon, gamma, slope_epsilon, slope_gamma):
    """
    Schedule lineal para la amplificación y para gamma.

    Parameters
    ----------
    epsilon : float
        Precisión buscada.
    gamma : float
        Probabilidad de fallo total.
    slope_epsilon : float
        Pendiente de la amplificación (positiva).
    slope_gamma : float
        Pendiente de gamma. Positiva: gamma pequeña al principio y creciente;
        negativa: gamma grande al principio y decreciente.

    Returns
    -------
    k_list : list
        Amplificación de cada paso (el primero es 0, el último la máxima).
    gamma_list : list
        Probabilidad de fallo de cada paso (suman ``gamma``).
    """
    # This is the maximum amplification of the algorithm
    # it depends of the desired epsilon
    bigk_max_next = 0.5 / np.arcsin(2 * epsilon) - 2.0
    k_max_next = np.ceil((bigk_max_next - 1) / 2)

    # The first step allways must be 0 because in the first step
    # we do not amplify. We want the sign
    k_ = 0
    k_next = k_ + slope_epsilon
    bigk_next = 2 * k_next + 1
    k_list = [k_]

    while bigk_next < bigk_max_next:
        k_ = k_next
        k_next = k_ + slope_epsilon
        bigk_next = 2 * k_next + 1
        k_list.append(k_)

    k_list.append(k_max_next)
    #Schedule for gamma: we want a linear schedule
    gamma_i = [np.abs(slope_gamma) * i + 1  for i in range(len(k_list))]
    cte = np.sum(gamma_i) / gamma
    gamma_list = [gm / cte for gm in gamma_i]
    if slope_gamma < 0:
        gamma_list.reverse()
    return k_list, gamma_list


def schedule_linear_constant(epsilon, gamma, slope_epsilon):
    """
    Schedule lineal para la amplificación y constante para gamma.

    Parameters
    ----------
    epsilon : float
        Precisión buscada.
    gamma : float
        Probabilidad de fallo total.
    slope_epsilon : float
        Pendiente de la amplificación (positiva).

    Returns
    -------
    k_list : list
        Amplificación de cada paso (el primero es 0, el último la máxima).
    gamma_list : list
        Probabilidad de fallo de cada paso (:math:`\\gamma` / número de pasos).
    """
    # This is the maximum amplification of the algorithm
    # it depends of the desired epsilon
    bigk_max_next = 0.5 / np.arcsin(2 * epsilon) - 2.0
    k_max_next = np.ceil((bigk_max_next - 1) / 2)

    # The first step allways must be 0 because in the first step
    # we do not amplify. We want the sign
    k_ = 0
    k_next = k_ + slope_epsilon
    bigk_next = 2 * k_next + 1
    k_list = [k_]

    while bigk_next < bigk_max_next:
        k_ = k_next
        k_next = k_ + slope_epsilon
        bigk_next = 2 * k_next + 1
        k_list.append(k_)

    k_list.append(k_max_next)
    # For the gamma we want a constant schedule
    gamma_i = gamma / len(k_list)
    gamma_list = [gamma_i] * len(k_list)
    return k_list, gamma_list


def select_schedule(erqae_schedule, epsilon, gamma):
    """
    Selector de schedules.

    Parameters
    ----------
    erqae_schedule : dict
        ``{"type": type, "ratio_slope_k": ..., "ratio_slope_gamma": ...}``
        con ``type`` en ``"exp_const"``, ``"exp_exp"``, ``"linear_linear"``
        o ``"linear_const"``.
    epsilon : float
        Precisión buscada.
    gamma : float
        Probabilidad de fallo total.

    Returns
    -------
    k_list : list
        Amplificación de cada paso.
    gamma_list : list
        Probabilidad de fallo de cada paso.
    """
    if not isinstance(erqae_schedule, dict):
        raise TypeError("erqae_schedule MUST BE a dictionary")

    schedule_type = erqae_schedule["type"]
    ratio_slope_k = erqae_schedule["ratio_slope_k"]
    ratio_slope_gamma = erqae_schedule["ratio_slope_gamma"]

    if schedule_type == "exp_const":
        k_list, gamma_list = schedule_exponential_constant(
            epsilon, gamma, ratio_slope_k)
    elif schedule_type == "exp_exp":
        k_list, gamma_list = schedule_exponential_exponential(
            epsilon, gamma, ratio_slope_k, ratio_slope_gamma)
    elif schedule_type == "linear_linear":
        k_list, gamma_list = schedule_linear_linear(
            epsilon, gamma, ratio_slope_k, ratio_slope_gamma)
    elif schedule_type == "linear_const":
        k_list, gamma_list = schedule_linear_constant(
            epsilon, gamma, ratio_slope_k)
    else:
        raise ValueError("Not valid schedule_type provided")
    return k_list, gamma_list


class eRQAE(RQAE):
    """
    extended Real Quantum Amplitude Estimation (eRQAE).

    Mismos argumentos que :class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE`
    (salvo ``q``, que no se usa) más ``erqae_schedule``:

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
        ``infrastructure``, ``backend``, ``run_kwargs``, ``epsilon`` (por
        defecto 0.01), ``gamma`` (por defecto 0.05), ``save_circuits`` y:

    erqae_schedule : kwargs, dict
        Configuración del schedule (obligatoria):
        ``{"type": ..., "ratio_slope_k": ..., "ratio_slope_gamma": ...}``
        (ver ``select_schedule``).
    """

    def __init__(self, oracle, target: list, index: list, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop("q", None)  # eRQAE no usa el ratio de amplificación
        super().__init__(oracle, target, index, **kwargs)
        self.erqae_schedule = kwargs.get("erqae_schedule", None)
        if self.erqae_schedule is None:
            raise ValueError("erqae_schedule kwargs CAN NOT BE NONE")
        self.schedule_k, self.schedule_gamma = select_schedule(
            self.erqae_schedule, self.epsilon, self.gamma)

    #####################################################################
    @staticmethod
    def compute_info(
        ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05, **kwargs
    ):
        """Sin cotas teóricas: dependen del schedule (todo ``None``).

        Returns
        -------
        info : dict
            ``theoretical_epsilon``, ``k_max``, ``big_t``, ``gamma_i``,
            ``n_grover`` y ``n_oracle``, todos ``None``.
        """
        return {
            "theoretical_epsilon": None, "k_max": None, "big_t": None,
            "gamma_i": None, "n_grover": None, "n_oracle": None,
        }

    @staticmethod
    def display_information(
        ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05, **kwargs
    ):
        """Avisa de que no hay cotas teóricas (dependen del schedule)."""
        info_dict = eRQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma)
        print("-------------------------------------------------------------")
        print("BE AWARE: In extended RQAE the bounds depend on the selected schedule")
        print("No information is provided.")
        print("Maximum number of amplifications: ", info_dict["k_max"])
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Maximum number of Grover operator calls: ", info_dict["n_grover"])
        print("Maximum number of Oracle operator calls: ", info_dict["n_oracle"])
        print("-------------------------------------------------------------")

    @staticmethod
    def _check_schedules(schedule_k, schedule_gamma):
        if len(schedule_k) == 0:
            raise ValueError("The amplification schedule is empty!!")
        if len(schedule_gamma) == 0:
            raise ValueError("The gamma schedule is empty!!")
        if len(schedule_k) != len(schedule_gamma):
            raise ValueError(
                "schedule_k ({}) and schedule_gamma ({}) must have the same "
                "length".format(len(schedule_k), len(schedule_gamma))
            )
        if len(schedule_k) < 2:
            raise ValueError(
                "The schedule needs at least two steps (the first one, k=0, "
                "and the next one); got k schedule {}. Use a smaller epsilon "
                "or a smaller ratio/slope for k".format(list(schedule_k))
            )

    #####################################################################
    def _step(self, epsilon_amplitude, amplitude_min, epsilon_step_p, gamma_step,
              k_current, seed):
        """Ejecuta un paso amplificado (común al bucle y al paso final)."""
        k_exp = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
        bigk_exp = 2 * k_exp + 1
        bigk_current = 2 * k_current + 1
        n_step = int(np.ceil(1 / (2 * epsilon_step_p**2) * np.log(2 / gamma_step)))
        if bigk_exp < bigk_current:
            raise ValueError("bigk_exp: {} is lower than: bigk_current: {}".format(
                bigk_exp, bigk_current))
        shift = -amplitude_min
        if shift > 0:
            shift = min(shift, 0.5)
        if shift < 0:
            shift = max(shift, -0.5)
        [amplitude_min, amplitude_max], _ = self.run_step(
            shift=shift, shots=n_step, gamma=gamma_step, k=k_exp, seed=seed
        )
        return amplitude_min, amplitude_max

    def erqae(
        self, epsilon: float = 0.01, gamma: float = 0.05,
        schedule_k: list = None, schedule_gamma: list = None
    ):
        """Algoritmo eRQAE completo.

        Devuelve un intervalo para la amplitud :math:`\\alpha` de
        semianchura como mucho ``epsilon``. Rellena ``self.schedule``
        (``k`` -> shots acumulados; el primer paso es ``k = 0``) y
        ``self.circuit_statistics``.

        Parameters
        ----------
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo total (la reparte ``schedule_gamma``).
        schedule_k : list
            Amplificación programada de cada paso.
        schedule_gamma : list
            Probabilidad de fallo de cada paso.

        Returns
        -------
        [amplitude_min, amplitude_max] : list of floats
            Cotas de la amplitud :math:`\\alpha`.
        """
        schedule_k = [] if schedule_k is None else list(schedule_k)
        schedule_gamma = [] if schedule_gamma is None else list(schedule_gamma)
        self._check_schedules(schedule_k, schedule_gamma)
        if not 0 < epsilon < 1:
            raise ValueError(f"epsilon must be in (0, 1) (received {epsilon})")
        if not 0 < gamma < 1:
            raise ValueError(f"gamma must be in (0, 1) (received {gamma})")
        self._check_register(self._oracle, self.target, self.index)
        self.schedule = {}
        self.circuit_statistics = {}
        self.circuit_dict = {}
        seed = self.run_kwargs.get("seed", None)
        j = 0  # contador de ejecuciones (para la semilla)

        epsilon = 0.5 * epsilon

        ############### First Step #######################
        shift = 0.5  # shift [-0.5, 0.5]
        # Precision of the first step from the next scheduled amplification
        bigk_next = 2 * schedule_k[1] + 1
        epsilon_first_p = np.abs(shift) * np.sin(0.5 * np.pi / (bigk_next + 2))
        epsilon_first_p_min = 0.5 * np.sin(0.5 * np.arcsin(2 * epsilon)) ** 2
        epsilon_first_p = max(epsilon_first_p, epsilon_first_p_min)
        gamma_first = schedule_gamma[0]
        n_first = int(np.ceil(np.log(2 / gamma_first) / (2 * epsilon_first_p**2)))
        [amplitude_min, amplitude_max], _ = self.first_step(
            shift=shift, shots=n_first, gamma=gamma_first,
            seed=None if seed is None else seed + j,
        )
        j += 1
        epsilon_amplitude = (amplitude_max - amplitude_min) / 2

        ############### Consecutive Steps #######################
        i = 1
        while (epsilon_amplitude > epsilon) and (i < len(schedule_k) - 1):
            k_exp = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            bigk_exp = 2 * k_exp + 1
            bigk_next = 2 * schedule_k[i + 1] + 1
            bigk_current = 2 * schedule_k[i] + 1
            # Precision needed for reaching the next scheduled amplification
            epsilon_step_p = 0.5 * np.sin(
                0.25 * np.pi * bigk_current / (bigk_next + 2)) ** 2
            # Precision enough for finishing in this step
            epsilon_step_p_min = 0.5 * np.sin(
                0.5 * bigk_exp * np.arcsin(2 * epsilon)) ** 2
            epsilon_step_p = max(epsilon_step_p, epsilon_step_p_min)
            amplitude_min, amplitude_max = self._step(
                epsilon_amplitude, amplitude_min, epsilon_step_p, schedule_gamma[i],
                schedule_k[i], None if seed is None else seed + j,
            )
            j += 1
            epsilon_amplitude = (amplitude_max - amplitude_min) / 2
            i = i + 1

        ############### Final Step #######################
        if epsilon_amplitude > epsilon:
            k_exp = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            bigk_exp = 2 * k_exp + 1
            # Precision for finishing in this step
            epsilon_step_p = 0.5 * np.sin(
                0.5 * bigk_exp * np.arcsin(2 * epsilon)) ** 2
            amplitude_min, amplitude_max = self._step(
                epsilon_amplitude, amplitude_min, epsilon_step_p, schedule_gamma[i],
                schedule_k[i], None if seed is None else seed + j,
            )
            j += 1

        return [2 * amplitude_min, 2 * amplitude_max]

    def run(self):
        """Ejecuta el eRQAE con los atributos de la clase.

        Los schedules se calculan de nuevo con ``erqae_schedule``,
        ``epsilon`` y ``gamma``.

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
        self.schedule_k, self.schedule_gamma = select_schedule(
            self.erqae_schedule, self.epsilon, self.gamma)
        [self.ae_l, self.ae_u] = self.erqae(
            epsilon=self.epsilon, gamma=self.gamma,
            schedule_k=self.schedule_k, schedule_gamma=self.schedule_gamma,
        )
        self.info = eRQAE.compute_info(epsilon=self.epsilon, gamma=self.gamma)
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
