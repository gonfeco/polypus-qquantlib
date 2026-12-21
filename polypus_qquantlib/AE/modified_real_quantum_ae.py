"""
Clase mRQAE (modified Real Quantum Amplitude Estimation) en Polypus.

Port de ``QQuantLib/AE/modified_real_quantum_ae.py``. Igual que RQAE, estima
la **amplitud** (real y con signo)
:math:`\\alpha = \\langle \\text{target}|\\mathcal{A}|0\\rangle` de un estado de
la base computacional, con un intervalo :math:`[\\alpha_l, \\alpha_u]` de
semianchura como mucho ``epsilon`` que contiene el valor real con
probabilidad al menos :math:`1-\\gamma`. Es la versión de RQAE ajustada para
competir con mIQAE, según el Apéndice B (Teorema B.1 y Algoritmo 1) de:

    *Manzano, A., Ferro, G., Leitao, A., Vázquez, C., Gómez, A.
    Alternative pipeline for option pricing using quantum computers
    EPJ Quantum Technol. 12, 28 (2025)
    https://doi.org/10.1140/epjqt/s40507-025-00328-3*

Los circuitos son los del RQAE (oráculo desplazado y operador de Grover
sobre :math:`|0\\rangle_c|t\\rangle`): la clase hereda de
:class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE` y solo cambia la parte
clásica. En el RQAE la probabilidad de fallo y los shots de cada ronda son
fijos; en el mRQAE dependen de la amplificación :math:`k` del paso:

.. math::
    \\gamma_i = \\dfrac{\\gamma}{2}\\,\\dfrac{q-1}{q}\\,
    \\dfrac{2k_i+1}{2k_{max}+1}, \\qquad
    N_i = \\left\\lceil \\dfrac{1}{2\\epsilon^p(q,k_i)^2}
    \\ln\\dfrac{2}{\\gamma_i} \\right\\rceil,

.. math::
    \\epsilon^p(q, 0) = \\tfrac{1}{2}\\sin\\left(\\dfrac{\\pi}{2(q+2)}\\right),
    \\qquad
    \\epsilon^p(q, k) = \\tfrac{1}{2}\\sin^2\\left(
    \\dfrac{\\pi}{4\\left(q + \\frac{2}{2k+1}\\right)}\\right) \\; (k > 0),

con :math:`b_1 = 1/2` en el primer paso. Así los pasos poco amplificados
(baratos) se hacen con menos confianza y los muy amplificados (caros) con
más, y el número de llamadas al oráculo pasa a ser
:math:`\\mathcal{O}(\\frac{1}{\\epsilon}\\log\\frac{1}{\\gamma})`.

Los parámetros son **los del artículo** (también los del original). El
:math:`\\pi/4` de :math:`\\epsilon^p(q,k)` viene del Lema 3 del artículo
(:math:`\\arcsin a - \\arcsin b \\le 2\\arcsin(a-b)`), que es una cota
holgada: la garantía es rigurosa, aunque con más shots de los necesarios.

Diferencias con el original (las mismas que en el port de RQAE):

* Simulador: ``infrastructure``, ``backend`` y ``run_kwargs`` en lugar de
  ``qpu``. Si ``run_kwargs`` incluye ``seed``, la ejecución ``j`` usa
  ``seed + j``.
* Medidas siempre con ``measure_hits`` y los shots del algoritmo.
* ``index`` debe contener **todos** los qubits del oráculo y ``target`` tener
  la misma longitud; si no, ``ValueError``.
* ``q`` debe ser ``> 1`` (con ``q = 1`` el original dividía por cero en
  :math:`\\gamma_i`); ``epsilon`` y ``gamma`` en :math:`(0, 1)`.
* ``schedule``, ``circuit_statistics`` y ``circuit_dict`` se vacían al
  empezar ``mrqae`` y ``quantum_times`` al empezar ``run``.
* ``circuit_statistics`` se rellena (``k`` -> estadísticas + ``n_shots``).
* Docstrings corregidos (el original hablaba de RQAE e IQAE).

Como hereda de ``RQAE``, la clase conserva el método ``rqae`` (el algoritmo
RQAE con los mismos circuitos); ``run`` ejecuta ``mrqae``.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import pandas as pd

from polypus_qquantlib.AE.real_quantum_ae import RQAE

__all__ = ["mRQAE"]


class mRQAE(RQAE):
    """
    modified Real Quantum Amplitude Estimation (mRQAE).

    Mismos argumentos que :class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE`:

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
        ``infrastructure``, ``backend``, ``run_kwargs``, ``q`` (ratio de
        amplificación, ``> 1``, por defecto 2), ``epsilon`` (por defecto
        0.01), ``gamma`` (por defecto 0.05) y ``save_circuits``.
    """

    #####################################################################
    @staticmethod
    def epsilon_probability(ratio: float, k: int) -> float:
        """Error de probabilidad :math:`\\epsilon^p(q, k)` de un paso (ec. 63).

        .. math::
            \\epsilon^p(q, 0) = \\tfrac{1}{2}\\sin\\left(\\dfrac{\\pi}{2(q+2)}\\right),
            \\qquad
            \\epsilon^p(q, k) = \\tfrac{1}{2}\\sin^2\\left(
            \\dfrac{\\pi}{4\\left(q + \\frac{2}{2k+1}\\right)}\\right)
            \\; (k > 0).

        El primer paso (:math:`k=0`) estima :math:`P(0,t)-P(1,t)` con
        :math:`b_1 = 1/2`; los siguientes, una probabilidad amplificada.

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        k : int
            Aplicaciones del operador de Grover en el paso.

        Returns
        -------
        float
        """
        if k == 0:
            return 0.5 * np.sin(np.pi / (2 * (ratio + 2)))
        return 0.5 * np.sin(np.pi / (4 * (ratio + 2 / (2 * k + 1)))) ** 2

    @staticmethod
    def gamma_step(ratio: float, gamma: float, k: int, k_max: int) -> float:
        """Probabilidad de fallo del paso, :math:`\\gamma_i` (ec. 61).

        .. math::
            \\gamma_i = \\dfrac{\\gamma}{2}\\,\\dfrac{q-1}{q}\\,
            \\dfrac{2k+1}{2k_{max}+1}

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        gamma : float
            Probabilidad de fallo total.
        k : int
            Aplicaciones del operador de Grover en el paso.
        k_max : int
            Máximo de aplicaciones.

        Returns
        -------
        float
        """
        return 0.5 * gamma * (ratio - 1) * (2 * k + 1) / (ratio * (2 * k_max + 1))

    @staticmethod
    def mrqae_parameters(ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05):
        """Parámetros globales del algoritmo (Teorema B.1 y Algoritmo 1).

        Con la precisión interna :math:`\\epsilon' =` ``epsilon/2`` (el
        algoritmo trabaja con :math:`x = \\alpha/2`):

        .. math::
            \\epsilon^p(q,\\infty) = \\tfrac{1}{2}\\sin^2\\left(\\dfrac{\\pi}{4q}\\right),
            \\quad
            k_{max} = \\left\\lceil \\dfrac{\\arcsin\\sqrt{2\\epsilon^p(q,\\infty)}}
            {\\arcsin(2\\epsilon')} - \\dfrac{1}{2}\\right\\rceil,
            \\quad
            T = \\log_q\\left(q^2\\,\\dfrac{2\\arcsin\\sqrt{2\\epsilon^p(q,\\infty)}}
            {\\arcsin(2\\epsilon')}\\right).

        Primer paso: :math:`b_1 = 1/2`, :math:`\\epsilon_1 = |b_1|\\sin(\\pi/(2(q+2)))`
        (:math:`= \\epsilon^p(q,0)`), :math:`\\gamma_1 = \\gamma_i(k=0)` y
        :math:`N_1 = \\lceil \\ln(2/\\gamma_1)/(2\\epsilon_1^2)\\rceil`. Si la
        precisión pedida es tan grosera que :math:`\\epsilon_1 < 2\\epsilon'|b_1|`,
        se usa :math:`\\epsilon_1 = 2\\epsilon'|b_1|` y :math:`\\gamma_1 = \\gamma`:
        el primer paso ya basta (como en el original).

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
            ``epsilon_internal``, ``epsilon_infinity``, ``k_max``, ``big_t``,
            ``shift_0`` (:math:`b_1`), ``epsilon_0``, ``gamma_0`` y ``n_0``.
        """
        epsilon = 0.5 * epsilon
        # Maximum amplification
        epsilon_infinity = 0.5 * np.sin(np.pi / (4 * ratio)) ** 2
        fan = np.arcsin(np.sqrt(2 * epsilon_infinity))
        k_max = int(np.ceil(fan / np.arcsin(2 * epsilon) - 0.5))
        # Maximum number of iterations (real number)
        big_t = np.log(2.0 * ratio * ratio * fan / np.arcsin(2.0 * epsilon)) / np.log(ratio)
        # First step
        shift_0 = 0.5
        epsilon_0 = np.abs(shift_0) * np.sin(np.pi / (2 * (ratio + 2)))
        if epsilon_0 < 2 * epsilon * np.abs(shift_0):
            epsilon_0 = 2 * epsilon * np.abs(shift_0)
            gamma_0 = gamma
        else:
            gamma_0 = mRQAE.gamma_step(ratio, gamma, 0, k_max)
        n_0 = int(np.ceil(np.log(2.0 / gamma_0) / (2 * epsilon_0**2)))
        return {
            "epsilon_internal": epsilon, "epsilon_infinity": epsilon_infinity,
            "k_max": k_max, "big_t": big_t, "shift_0": shift_0,
            "epsilon_0": epsilon_0, "gamma_0": gamma_0, "n_0": n_0,
        }

    @staticmethod
    def compute_info(
        ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05, **kwargs
    ):
        """Valores teóricos del mRQAE (Teorema B.1).

        La cota de llamadas al operador de Grover es la de la propiedad vi)
        del teorema:

        .. math::
            N_{Grover} < \\dfrac{(2k_{max}+1)}{4\\epsilon^p(q,0)^2}
            \\dfrac{q}{q-1}
            \\ln\\left(\\dfrac{4\\sqrt{e}\\, q^{q/(q-1)}}{\\gamma(q-1)}\\right),

        donde aquí :math:`\\epsilon^p(q,0) = \\tfrac{1}{2}\\sin^2(\\pi/(4(q+2)))`
        (ec. 98 del artículo: el peor :math:`\\epsilon^p(q,k)`). Las llamadas
        al oráculo son :math:`2N_{Grover} + N_1`.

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
            ``epsilon_infinity``, ``epsilon_p`` (el de la ec. 98),
            ``epsilon_0``, ``k_max``, ``n_0`` (shots del primer paso),
            ``n_grover``, ``n_oracle`` y ``big_t`` (máximo de rondas).
        """
        RQAE._check_parameters(ratio, epsilon, gamma)
        par = mRQAE.mrqae_parameters(ratio, epsilon, gamma)
        bigk_max = 2 * par["k_max"] + 1
        # Maximum number of grover calls
        epsilon_p = 0.5 * np.sin(np.pi / (4 * (ratio + 2))) ** 2
        coef_0 = bigk_max * (ratio / (ratio - 1)) / (4 * epsilon_p**2)
        inside_log = ratio ** (ratio / (ratio - 1)) / (gamma * (ratio - 1))
        n_grover = coef_0 * np.log(4 * np.sqrt(np.e) * inside_log)
        # Shots for first iteration (without the coarse-precision branch)
        epsilon_0 = 0.5 * np.sin(np.pi / (2 * (ratio + 2)))
        gamma_0 = mRQAE.gamma_step(ratio, gamma, 0, par["k_max"])
        shots_first_step = np.ceil(np.log(2 / gamma_0) / (2 * epsilon_0**2))
        # Maximum number of oracle calls
        n_oracle = 2 * n_grover + shots_first_step

        info = {
            "epsilon_infinity": par["epsilon_infinity"],
            "epsilon_p": epsilon_p, "epsilon_0": epsilon_0,
            "k_max": par["k_max"], "n_0": shots_first_step,
            "n_grover": n_grover, "n_oracle": n_oracle,
            "big_t": par["big_t"],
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
        info_dict = mRQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma)
        print("-------------------------------------------------------------")
        print("Maximum number of amplifications: ", info_dict["k_max"])
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Maximum number of Grover operator calls: ", info_dict["n_grover"])
        print("Maximum number of Oracle operator calls: ", info_dict["n_oracle"])
        print("epsilon infinity: ", info_dict["epsilon_infinity"])
        print("Maximum number of shots for first step: ", info_dict["n_0"])
        print("-------------------------------------------------------------")

    #####################################################################
    def mrqae(self, ratio: float = 2, epsilon: float = 0.01, gamma: float = 0.05):
        """Algoritmo mRQAE completo (Algoritmo 1 del artículo).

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

        par = mRQAE.mrqae_parameters(ratio, epsilon, gamma)
        epsilon = par["epsilon_internal"]
        k_max = par["k_max"]

        ############### First Step #######################
        [amplitude_min, amplitude_max], _ = self.first_step(
            shift=par["shift_0"], shots=par["n_0"], gamma=par["gamma_0"],
            seed=None if seed is None else seed + j,
        )
        j += 1
        epsilon_amplitude = (amplitude_max - amplitude_min) / 2

        ############### Consecutive Steps #######################
        while epsilon_amplitude > epsilon:
            # amplification of the step
            k = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            k = min(k, k_max)
            # shift of the step
            shift = -amplitude_min
            if shift > 0:
                shift = min(shift, 0.5)
            if shift < 0:
                shift = max(shift, -0.5)
            # precision, failure probability and shots of the step
            epsilon_p = mRQAE.epsilon_probability(ratio, k)
            gamma_i = mRQAE.gamma_step(ratio, gamma, k, k_max)
            n_i = int(np.ceil(np.log(2.0 / gamma_i) / (2 * epsilon_p**2)))
            [amplitude_min, amplitude_max], _ = self.run_step(
                shift=shift, shots=n_i, gamma=gamma_i, k=k,
                seed=None if seed is None else seed + j,
            )
            j += 1
            epsilon_amplitude = (amplitude_max - amplitude_min) / 2

        return [2 * amplitude_min, 2 * amplitude_max]

    def run(self):
        """Ejecuta el mRQAE con los atributos de la clase.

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
        [self.ae_l, self.ae_u] = self.mrqae(
            ratio=self.ratio, epsilon=self.epsilon, gamma=self.gamma
        )
        # Here we write the bounds of the method
        self.info = mRQAE.compute_info(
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
