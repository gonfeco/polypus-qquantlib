"""
Quantum Phase Estimation clásica (CQPE, con la QFT inversa) en Polypus.

Port de ``QQuantLib/PE/classical_qpe.py``. Referencias:

    *Brassard, G., Hoyer, P., Mosca, M., & Tapp, A. (2000).
    Quantum amplitude amplification and estimation.
    AMS Contemporary Mathematics Series, 305.
    https://arxiv.org/abs/quant-ph/0005055v1*

    *NEASQC deliverable: D5.1: Review of state-of-the-art for Pricing
    and Computation of VaR*

Es una QPE genérica: dado un estado inicial :math:`|\\Psi\\rangle` y una
unitaria :math:`U`, mide la distribución de las fases de :math:`U` sobre
:math:`|\\Psi\\rangle`. Si :math:`|\\Psi\\rangle = \\sum_l c_l |u_l\\rangle` con
:math:`U|u_l\\rangle = e^{2\\pi i \\lambda_l}|u_l\\rangle`, la distribución de
``lambda`` tiene picos en cada :math:`\\lambda_l` con peso :math:`|c_l|^2`. La
resolución es :math:`2^{-m}`, con ``m = auxiliar_qbits_number``, y cada
ejecución aplica :math:`U` :math:`2^m - 1` veces (controlada).

Circuito (qubits ``0..n-1``: registro de :math:`U`; ``n..n+m-1``: auxiliares):

1. ``initial_state`` sobre el registro.
2. La ventana sobre los auxiliares (por defecto :math:`H^{\\otimes m}`).
3. El auxiliar ``k`` controla :math:`U^{2^k}` (el último, :math:`U^{-2^{m-1}}`
   si ``last_control_change``): el auxiliar ``k`` es el bit ``k`` del
   exponente.
4. QFT inversa sobre los auxiliares y medida: ``lambda = Int_lsb / 2^m``.

Para estimar una probabilidad con el operador de Grover se usa ``CQPEAE``
(``polypus_qquantlib.AE.ae_classical_qpe``).

Diferencias con el original:

* Simulador: en lugar del argumento ``qpu`` de myQLM se usan ``infrastructure``,
  ``backend`` y ``run_kwargs`` (los argumentos de ``polypus.run_quantum_circuit``).
* Polypus no puede controlar un circuito (no hay ``.ctrl()``): la unitaria
  controlada se construye con ``polypus_qquantlib.utils.circuit_tools.controlled``
  o se pasa ya construida en ``controlled_unitary_operator`` (por ejemplo,
  ``controlled_grover``, mucho más barata para un operador de Grover).
* Qubits en little-endian: el auxiliar ``k`` es el bit ``k`` de ``Int_lsb`` y
  ``lambda`` se calcula con ``Int_lsb`` (en el original, con ``Int``). La
  distribución de ``lambda`` es la misma.
* ``shots`` por defecto 0 (exacto), igual que ``get_results``; ya no se avisa
  por pantalla. Con ``shots`` > 0 se mide ese número de veces.
* ``run()`` vacía ``quantum_times`` al empezar.
* El docstring documenta todos los kwargs (el original documentaba
  ``cbits_number``, que no existía).

Autores del original: Gonzalo Ferro Costas & Alberto Manzano Herrero
"""

import time

import numpy as np
import polypus

from polypus_qquantlib.DL.data_loading import uniform_distribution
from polypus_qquantlib.PE.windows_pe import window_selector
from polypus_qquantlib.utils.circuit_tools import adjoint, controlled
from polypus_qquantlib.utils.data_extracting import get_results
from polypus_qquantlib.utils.utils import load_qn_gate

__all__ = ["CQPE"]


class CQPE:
    """
    Quantum Phase Estimation clásica, con la QFT inversa.

    Parameters
    ----------
    kwargs : dictionary
        Configuración del algoritmo:

    initial_state : kwargs, polypus.Circuit
        Circuito de ``n`` qubits que prepara el estado :math:`|\\Psi\\rangle`
        sobre el que se aplica la unitaria. Obligatorio.
    unitary_operator : kwargs, polypus.Circuit
        Unitaria :math:`U` de ``n`` qubits cuyas fases se estiman (por
        ejemplo, un operador de Grover). Obligatorio.
    controlled_unitary_operator : kwargs, polypus.Circuit
        :math:`U` controlada, de ``n + 1`` qubits: los de :math:`U` con los
        mismos índices y el control en el qubit ``n`` (convención de
        ``circuit_tools.controlled``). Opcional: por defecto
        ``controlled(unitary_operator)``. Si se pasa, se usa esta y
        ``unitary_operator`` solo da el número de qubits.
    auxiliar_qbits_number : kwargs, int
        Número ``m`` de qubits auxiliares (resolución :math:`2^{-m}` en
        ``lambda``). Obligatorio, ``>= 1``.
    window : kwargs, None, str o polypus.Circuit
        Ventana con la que se inicializan los auxiliares (ver
        ``polypus_qquantlib.PE.windows_pe``). ``None`` (por defecto):
        uniforme, :math:`H^{\\otimes m}`. Un str: ``"cosine"``, ``"sine"`` o
        ``"kaiser"`` (y sus alias). Un ``polypus.Circuit`` de ``m`` qubits:
        ventana propia; entonces ``last_control_change`` es obligatorio.
    last_control_change : kwargs, bool
        Solo con una ventana propia. ``True`` si la ventana usa el exponente
        con signo (el último auxiliar es el bit de signo y controla
        :math:`U^{-2^{m-1}}`); ``False`` si es sin signo.
    kaiser_alpha : kwargs, float
        :math:`\\alpha` de la ventana de Kaiser. Obligatorio con
        ``window="kaiser"``.
    shots : kwargs, int
        Medidas del circuito. ``0`` (por defecto, como en ``get_results``):
        probabilidades exactas (solo ``infrastructure="local"``).
    complete : kwargs, bool
        Con ``shots`` > 0, incluir en ``result`` también los valores de
        ``lambda`` no observados (con probabilidad 0). Por defecto ``False``.
    infrastructure : kwargs, str
        Infraestructura de Polypus (``"local"``, ``"cunqa"``, ``"qmio"``).
        Por defecto ``"local"``.
    backend : kwargs, str
        Backend de Polypus (``"polypus"``, ``"aer"``...). Por defecto
        ``"polypus"``.
    run_kwargs : kwargs, dict
        Argumentos extra para ``polypus.run_quantum_circuit`` (``n_qpus``,
        ``seed``...).

    Attributes
    ----------
    circuit : polypus.Circuit
        Circuito de la QPE (sin medidas), construido en ``run``.
    registers : list of int
        Qubits del registro de :math:`U` (``0..n-1``).
    q_aux : list of int
        Qubits auxiliares (``n..n+m-1``); ``q_aux[k]`` es el bit ``k``.
    meas_qbits : list of int
        Qubits medidos (``q_aux``).
    result : pandas DataFrame
        Distribución medida: ``States``, ``Int_lsb``, ``Probability``,
        ``Int`` y ``lambda`` (``Int_lsb / 2^m``, en :math:`[0, 1)`).
    quantum_times : list of float
        Tiempo de la ejecución cuántica (se vacía al empezar ``run``).
    """

    def __init__(self, **kwargs):
        """
        Method for initializing the class
        """
        self.kwargs = kwargs
        self.initial_state = self.kwargs.get("initial_state", None)
        self.q_gate = self.kwargs.get("unitary_operator", None)
        if (self.initial_state is None) or (self.q_gate is None):
            raise ValueError(
                "initial_state and unitary_operator keys should be provided"
            )
        if self.initial_state.num_qubits != self.q_gate.num_qubits:
            raise ValueError(
                "initial_state and unitary_operator must have the same number "
                f"of qubits ({self.initial_state.num_qubits} != "
                f"{self.q_gate.num_qubits})"
            )
        self.controlled_q_gate = self.kwargs.get("controlled_unitary_operator", None)
        if self.controlled_q_gate is None:
            self.controlled_q_gate = controlled(self.q_gate)
        elif self.controlled_q_gate.num_qubits != self.q_gate.num_qubits + 1:
            raise ValueError(
                "controlled_unitary_operator must have one qubit more than "
                "unitary_operator (the control, in the last position)"
            )

        # Number of auxiliary qubits for estimating the phase
        self.auxiliar_qbits_number = self.kwargs.get("auxiliar_qbits_number", None)
        if self.auxiliar_qbits_number is None:
            raise ValueError("Auxiliary number of qubits not provided")
        if int(self.auxiliar_qbits_number) != self.auxiliar_qbits_number or \
                self.auxiliar_qbits_number < 1:
            raise ValueError("auxiliar_qbits_number must be an integer >= 1")
        self.auxiliar_qbits_number = int(self.auxiliar_qbits_number)

        # Where the circuit is executed
        self.infrastructure = self.kwargs.get("infrastructure", "local")
        self.backend = self.kwargs.get("backend", "polypus")
        self.run_kwargs = dict(self.kwargs.get("run_kwargs", None) or {})

        # Shots: same default as get_results (0 = exact probabilities)
        self.shots = self.kwargs.get("shots", None)
        if self.shots is None:
            self.shots = 0
        if isinstance(self.shots, (bool, np.bool_)) or \
                int(self.shots) != self.shots or self.shots < 0:
            raise ValueError(f"shots must be an integer >= 0 (got {self.shots!r})")
        self.shots = int(self.shots)
        self.complete = self.kwargs.get("complete", False)

        # Window function
        self.window = self.kwargs.get("window", None)
        if self.window is None:
            self.window_gate = uniform_distribution(self.auxiliar_qbits_number)
            self.last_control_change = False
        elif isinstance(self.window, polypus.Circuit):
            if self.window.num_qubits != self.auxiliar_qbits_number:
                raise ValueError(
                    "The window circuit must have auxiliar_qbits_number qubits"
                )
            self.window_gate = self.window
            self.last_control_change = self.kwargs.get("last_control_change", None)
            if self.last_control_change is None:
                raise ValueError(
                    "If you provide a window circuit, the last_control_change "
                    "key CAN NOT BE NONE"
                )
        elif isinstance(self.window, str):
            self.window_gate, self.last_control_change = window_selector(
                self.window, **self.kwargs
            )
        else:
            raise ValueError("window must be None, a str or a polypus.Circuit")

        # Quantum routine for QPE
        self.q_aux = None
        self.registers = None
        self.meas_qbits = None
        self.result = None
        self.quantum_times = []
        self.circuit = None

    def run(self):
        """
        Builds the quantum phase estimation circuit, executes it and stores
        the distribution of ``lambda`` in ``self.result``.
        """
        self.quantum_times = []
        n_qubits = self.q_gate.num_qubits
        m_aux = self.auxiliar_qbits_number
        self.registers = list(range(n_qubits))
        self.q_aux = list(range(n_qubits, n_qubits + m_aux))

        qpe = polypus.Circuit(n_qubits + m_aux)
        # Initial state on the registers
        qpe.compose(self.initial_state, qubits=self.registers)
        # Window function on the auxiliary qubits
        qpe.compose(self.window_gate, qubits=self.q_aux)
        # Auxiliary qubit k controls U^(2^k)
        for k, aux in enumerate(self.q_aux[:-1]):
            qpe.compose(
                load_qn_gate(self.controlled_q_gate, 2**k),
                qubits=self.registers + [aux],
            )
        # The last control depends on the type of window function
        last_gate = self.controlled_q_gate
        if self.last_control_change:
            last_gate = adjoint(last_gate)
        qpe.compose(
            load_qn_gate(last_gate, 2 ** (m_aux - 1)),
            qubits=self.registers + [self.q_aux[-1]],
        )
        # Inverse QFT on the auxiliary qubits
        qpe.compose(
            polypus.circuits.templates.qft(m_aux, inverse=True),
            qubits=self.q_aux,
        )
        self.circuit = qpe

        start = time.time()
        self.meas_qbits = list(self.q_aux)
        self.result = get_results(
            self.circuit,
            shots=self.shots,
            qubits=self.meas_qbits,
            complete=self.complete,
            infrastructure=self.infrastructure,
            backend=self.backend,
            **self.run_kwargs,
        )
        end = time.time()
        self.quantum_times.append(end - start)
        # get_results only gives amplitudes when all the qubits are measured
        self.result = self.result.drop(columns="Amplitude", errors="ignore")
        # Auxiliary qubit k is bit k of the phase integer: use Int_lsb
        self.result["lambda"] = self.result["Int_lsb"] / 2**m_aux
