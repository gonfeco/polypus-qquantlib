"""
Clase sRQAE (RQAE with shots) en Polypus.

Port de ``QQuantLib/AE/shots_real_quantum_ae.py``. Es una variante de RQAE
(ver :class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE`) en la que el
**usuario da el número de shots** de cada ejecución (como en IQAE y mIQAE),
en lugar de que el algoritmo los fije:

* Cada paso (el primero, sin amplificar, y los siguientes con :math:`k`
  aplicaciones del operador de Grover) se ejecuta en tandas de ``shots``
  medidas. Tras cada tanda se acumulan las cuentas de **ese mismo circuito**
  y se recalcula el intervalo.
* Se pasa a una amplificación nueva en cuanto el intervalo lo permite
  (:math:`K_{nuevo} \\geq q K_{actual}`, con :math:`K = 2k+1`), o cuando se
  llega al máximo de shots del paso, ``shots_max`` (el :math:`N_i` del RQAE),
  que lo garantiza.

Con pocos shots por tanda se gastan menos llamadas al oráculo que en RQAE,
pero las cotas dependen de los shots y **no hay cotas teóricas**: el
intervalo se vuelve a evaluar tras cada tanda con la misma :math:`\\gamma_i`,
así que la probabilidad de fallo no está garantizada por debajo de
:math:`\\gamma` (ver el notebook *07-02*).

Parámetros (sin artículo propio): :math:`\\epsilon^p` es el del paper de
RQAE, :math:`\\tfrac{1}{2}\\sin^2(\\pi/(2(q+2)))` (el mismo que el port de
RQAE); el resto, los del original:
shift del primer paso :math:`b_1 = \\epsilon^p/\\sin(\\pi/(2(q+2)))`
(:math:`= \\tfrac{1}{2}\\sin(\\pi/(2(q+2)))`),
:math:`k_{max} = \\lceil \\tfrac{\\pi}{2}/\\arcsin(2\\epsilon') - \\tfrac{1}{2}\\rceil`,
:math:`T = \\lceil \\log_q(q^2\\pi/\\arcsin(2\\epsilon')) \\rceil`,
:math:`\\gamma_i = \\gamma/T` y
:math:`N_{max} = \\lceil \\ln(2T/\\gamma)/(2(\\epsilon^p)^2) \\rceil`, con
:math:`\\epsilon' =` ``epsilon/2``.

Diferencias con el original:

* Las del port de RQAE: Polypus (``infrastructure``, ``backend``,
  ``run_kwargs``; con ``seed``, la ejecución ``j`` usa ``seed + j``),
  ``index`` = todo el registro, ``q > 1``, ``epsilon`` y ``gamma`` en
  :math:`(0, 1)`, ``schedule``/``circuit_statistics``/``circuit_dict`` se
  vacían en cada ejecución y ``circuit_statistics`` se rellena.
* ``shots`` debe ser un entero ``>= 1``.
* **Fallo corregido:** en los pasos amplificados, al repetir el mismo
  :math:`k` el original recalculaba el *shift* en cada tanda y sumaba las
  cuentas de circuitos distintos (con shifts distintos), lo que no es
  válido. En el port el shift se fija al empezar cada :math:`k` y solo se
  acumulan cuentas del mismo circuito.
* **Fallo corregido:** con :math:`q > 3` las tandas del primer paso se
  anotaban en ``schedule`` con la :math:`k` calculada (p. ej. 1) en vez de
  con :math:`k = 0`, lo que falseaba ``oracle_calls``.
* ``compute_info`` devuelve los parámetros del algoritmo (``k_max``,
  ``big_t``, ``gamma_i``, ``shots_max``...); las cotas (``n_grover``,
  ``n_oracle``) siguen siendo ``None`` porque dependen de los shots. El
  original devolvía todo ``None``.
* :math:`\\epsilon^p`: el original usaba :math:`\\tfrac{1}{2}\\sin^2(\\pi/(4(q+2)))`
  (el valor del RQAE original de QQuantLib, que sale de una cota más
  holgada). Con el del paper el shift del primer paso es unas 4 veces mayor
  (la señal :math:`P(0,t)-P(1,t) = 4xb_1` también) y ``shots_max`` unas 15
  veces menor: el primer paso pasa de miles de shots a unos cientos, sin
  peor cobertura (validado con simulaciones de cobertura). La garantía de salto
  :math:`K \\geq qK_{actual}` al llegar a ``shots_max`` se mantiene.
* Las tandas se ejecutan con los métodos nuevos ``first_step_hits`` y
  ``run_step_hits`` (cuentas medidas); ``first_step`` y ``run_step`` son los
  de RQAE (devuelven cotas). En el original ``first_step`` y ``run_step``
  devolvían probabilidades.
* Docstrings corregidos.

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import pandas as pd

from polypus_qquantlib.AE.real_quantum_ae import RQAE

__all__ = ["sRQAE"]


class sRQAE(RQAE):
    """
    RQAE with shots (sRQAE): el usuario fija los shots de cada ejecución.

    Mismos argumentos que :class:`~polypus_qquantlib.AE.real_quantum_ae.RQAE`
    más ``shots``:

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

    q : kwargs, float
        Ratio de amplificación, ``> 1``. Por defecto **3** (como en el
        original).
    shots : kwargs, int
        Shots de cada ejecución (``>= 1``). Por defecto 100.
    """

    def __init__(self, oracle, target: list, index: list, **kwargs):
        kwargs = dict(kwargs)
        kwargs.setdefault("q", 3)
        super().__init__(oracle, target, index, **kwargs)
        self.shots = kwargs.get("shots", 100)
        self._check_shots(self.shots)
        self.shots = int(self.shots)

    #####################################################################
    @staticmethod
    def _check_shots(shots):
        if isinstance(shots, bool) or int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be an integer >= 1 (received {shots})")

    @staticmethod
    def srqae_parameters(ratio: float = 3, epsilon: float = 0.01, gamma: float = 0.05):
        """Parámetros del algoritmo.

        Con la precisión interna :math:`\\epsilon' =` ``epsilon/2``:

        .. math::
            \\epsilon^p = \\tfrac{1}{2}\\sin^2\\left(\\dfrac{\\pi}{2(q+2)}\\right),
            \\quad
            k_{max} = \\left\\lceil \\dfrac{\\pi/2}{\\arcsin(2\\epsilon')}
            - \\dfrac{1}{2} \\right\\rceil,
            \\quad
            T = \\left\\lceil \\log_q\\left(\\dfrac{q^2\\pi}{\\arcsin(2\\epsilon')}
            \\right)\\right\\rceil,

        :math:`\\gamma_i = \\gamma/T`, máximo de shots por paso
        :math:`N_{max} = \\lceil \\ln(2T/\\gamma)/(2(\\epsilon^p)^2)\\rceil` y
        shift del primer paso :math:`b_1 = \\epsilon^p/\\sin(\\pi/(2(q+2)))`.
        :math:`\\epsilon^p` es el del paper de RQAE (el original usaba
        :math:`\\pi/(4(q+2))`); el resto, como en el original.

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
            ``theoretical_epsilon``, ``k_max``, ``big_t``, ``gamma_i``,
            ``shots_max``, ``shift`` y ``epsilon_internal``.
        """
        epsilon = 0.5 * epsilon
        theoretical_epsilon = 0.5 * np.sin(np.pi / (2.0 * (ratio + 2))) ** 2
        k_max = int(np.ceil(0.5 * np.pi / np.arcsin(2 * epsilon) - 0.5))
        big_t = np.ceil(
            np.log(ratio * ratio * np.pi / np.arcsin(2 * epsilon)) / np.log(ratio)
        )
        gamma_i = gamma / big_t
        shots_max = int(
            np.ceil(1 / (2 * theoretical_epsilon**2) * np.log(2 * big_t / gamma))
        )
        shift = theoretical_epsilon / np.sin(np.pi / (2 * (ratio + 2)))
        return {
            "theoretical_epsilon": theoretical_epsilon, "k_max": k_max,
            "big_t": big_t, "gamma_i": gamma_i, "shots_max": shots_max,
            "shift": shift, "epsilon_internal": epsilon,
        }

    @staticmethod
    def compute_info(
        ratio: float = 3, epsilon: float = 0.01, gamma: float = 0.05,
        shots: int = 100, **kwargs
    ):
        """Parámetros del sRQAE (no hay cotas teóricas: dependen de los shots).

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.
        shots : int
            Shots de cada ejecución (no cambia los parámetros).

        Returns
        -------
        info : dict
            ``theoretical_epsilon``, ``k_max``, ``big_t``, ``gamma_i``,
            ``shots_max`` (máximo de shots por paso) y ``n_grover`` y
            ``n_oracle`` (``None``: no hay cotas).
        """
        RQAE._check_parameters(ratio, epsilon, gamma)
        par = sRQAE.srqae_parameters(ratio, epsilon, gamma)
        return {
            "theoretical_epsilon": par["theoretical_epsilon"],
            "k_max": par["k_max"], "big_t": par["big_t"],
            "gamma_i": par["gamma_i"], "shots_max": par["shots_max"],
            "n_grover": None, "n_oracle": None,
        }

    @staticmethod
    def display_information(
        ratio: float = 3, epsilon: float = 0.01, gamma: float = 0.05,
        shots: int = 100, **kwargs
    ):
        """Muestra los parámetros de ``compute_info`` (sin cotas).

        Parameters
        ----------
        ratio : float
            Ratio de amplificación ``q``.
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo.
        shots : int
            Shots de cada ejecución.
        """
        info_dict = sRQAE.compute_info(
            ratio=ratio, epsilon=epsilon, gamma=gamma, shots=shots)
        print("-------------------------------------------------------------")
        print("BE AWARE: In RQAE with shots the bounds depend on the shots")
        print("No bounds are provided.")
        print("Maximum number of amplifications: ", info_dict["k_max"])
        print("Maximum number of rounds: ", info_dict["big_t"])
        print("Maximum number of shots per step: ", info_dict["shots_max"])
        print("Maximum number of Grover operator calls: ", info_dict["n_grover"])
        print("Maximum number of Oracle operator calls: ", info_dict["n_oracle"])
        print("-------------------------------------------------------------")

    #####################################################################
    def first_step_hits(self, shift: float, shots: int, seed=None):
        """Una tanda del primer paso: cuentas de :math:`|0\\rangle_c|t\\rangle`
        y :math:`|1\\rangle_c|t\\rangle` (mismas medidas).

        Parameters
        ----------
        shift : float
            Shift :math:`b` del primer paso.
        shots : int
            Medidas (``>= 1``).
        seed : int, optional
            Semilla de esta ejecución.

        Returns
        -------
        (hits_sum, hits_diff) : tuple of ints
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        self.shifted_oracle = 2 * shift
        circuit = self.shifted_oracle
        target_ext, _ = self._extended_register()
        hits_sum, hits_diff = self._measure(
            circuit, [target_ext, [1] + list(self.target)], shots, seed
        )
        self._record(0, circuit, shots)
        return (hits_sum, hits_diff), circuit

    def run_step_hits(self, shift: float, shots: int, k: int, seed=None):
        """Una tanda de un paso amplificado: cuentas de :math:`|0\\rangle_c|t\\rangle`.

        Parameters
        ----------
        shift : float
            Shift :math:`b` del paso.
        shots : int
            Medidas (``>= 1``).
        k : int
            Aplicaciones del operador de Grover.
        seed : int, optional
            Semilla de esta ejecución.

        Returns
        -------
        hits : int
        circuit : polypus.Circuit
            Circuito ejecutado.
        """
        circuit = self.quantum_step(shift, k)
        target_ext, _ = self._extended_register()
        hits = self._measure(circuit, target_ext, shots, seed)
        self._record(k, circuit, shots)
        return hits, circuit

    def srqae(
        self, epsilon: float = 0.01, gamma: float = 0.05,
        user_shots: int = 100, ratio: float = 3.0
    ):
        """Algoritmo sRQAE completo.

        Devuelve un intervalo para la amplitud :math:`\\alpha` de
        semianchura como mucho ``epsilon``. Rellena ``self.schedule``
        (``k`` -> shots acumulados; el primer paso es ``k = 0``) y
        ``self.circuit_statistics``.

        Parameters
        ----------
        epsilon : float
            Precisión en la amplitud.
        gamma : float
            Probabilidad de fallo de referencia (no garantizada).
        user_shots : int
            Shots de cada ejecución (``>= 1``).
        ratio : float
            Ratio de amplificación ``q`` (``> 1``).

        Returns
        -------
        [amplitude_min, amplitude_max] : list of floats
            Cotas de la amplitud :math:`\\alpha`.
        """
        self._check_parameters(ratio, epsilon, gamma)
        self._check_shots(user_shots)
        user_shots = int(user_shots)
        self._check_register(self._oracle, self.target, self.index)
        self.schedule = {}
        self.circuit_statistics = {}
        self.circuit_dict = {}
        seed = self.run_kwargs.get("seed", None)
        j = 0  # contador de ejecuciones (para la semilla)

        par = sRQAE.srqae_parameters(ratio, epsilon, gamma)
        epsilon = par["epsilon_internal"]
        k_max = par["k_max"]
        gamma_i = par["gamma_i"]
        shots_max = par["shots_max"]

        ################ FIRST STEP ###################
        shift = par["shift"]
        shots = min(shots_max, user_shots)
        h_plus, h_minus, n_effective = 0, 0, 0
        big_k = 1
        epsilon_amplitude = 0.5
        while (big_k < ratio) and (epsilon_amplitude > epsilon):
            if shots < 1:
                # Inalcanzable: con shots_max el intervalo ya permite K >= q
                raise RuntimeError("sRQAE: first step without shots left")
            (hits_plus, hits_minus), _ = self.first_step_hits(
                shift=shift, shots=shots, seed=None if seed is None else seed + j
            )
            j += 1
            # combine the executions of the same circuit
            h_plus += hits_plus
            h_minus += hits_minus
            n_effective += shots
            p_plus = h_plus / n_effective
            p_minus = h_minus / n_effective
            epsilon_probability = RQAE.chebysev_bound(n_effective, gamma_i)
            amplitude_max = np.minimum(
                (p_plus - p_minus) / (4 * shift)
                + epsilon_probability / (2 * np.abs(shift)),
                0.5,
            )
            amplitude_min = np.maximum(
                (p_plus - p_minus) / (4 * shift)
                - epsilon_probability / (2 * np.abs(shift)),
                -0.5,
            )
            epsilon_amplitude = (amplitude_max - amplitude_min) / 2
            k = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            big_k = 2 * k + 1
            shots = min(shots_max - n_effective, user_shots)

        ################ NEXT STEPS ###################
        k_old = 0
        big_k_old = 1
        h_k = 0
        n_effective = 0
        while epsilon_amplitude > epsilon:
            k = int(np.floor(np.pi / (4 * np.arcsin(2 * epsilon_amplitude)) - 0.5))
            k = min(k, k_max)
            big_k = 2 * k + 1
            if big_k < big_k_old * ratio:
                # Same amplification: more shots of the SAME circuit (same shift)
                k = k_old
                shots = min(shots_max - n_effective, user_shots)
                if shots < 1:
                    # Inalcanzable: con shots_max el intervalo ya permite K >= q K_old
                    raise RuntimeError("sRQAE: step without shots left")
            else:
                # New amplification: new circuit
                h_k = 0
                n_effective = 0
                shots = min(shots_max, user_shots)
                shift = -amplitude_min
                if shift > 0:
                    shift = min(shift, 0.5)
                if shift < 0:
                    shift = max(shift, -0.5)
            hits, _ = self.run_step_hits(
                shift=shift, shots=shots, k=k, seed=None if seed is None else seed + j
            )
            j += 1
            h_k += hits
            n_effective += shots
            p_sum = h_k / n_effective

            epsilon_probability = RQAE.chebysev_bound(n_effective, gamma_i)
            probability_max = min(p_sum + epsilon_probability, 1)
            probability_min = max(p_sum - epsilon_probability, 0)
            angle_max = np.arcsin(np.sqrt(probability_max)) / (2 * k + 1)
            angle_min = np.arcsin(np.sqrt(probability_min)) / (2 * k + 1)
            amplitude_max = np.sin(angle_max) - shift
            amplitude_min = np.sin(angle_min) - shift
            epsilon_amplitude = (amplitude_max - amplitude_min) / 2
            k_old = k
            big_k_old = 2 * k_old + 1

        return [2 * amplitude_min, 2 * amplitude_max]

    def run(self):
        """Ejecuta el sRQAE con los atributos de la clase.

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
        [self.ae_l, self.ae_u] = self.srqae(
            epsilon=self.epsilon, gamma=self.gamma, user_shots=self.shots,
            ratio=self.ratio,
        )
        self.info = sRQAE.compute_info(
            ratio=self.ratio, epsilon=self.epsilon, gamma=self.gamma, shots=self.shots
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
