"""
Clase general AE para resolver problemas de estimación de amplitud con los
algoritmos del paquete **AE** de polypus_qquantlib.

Port de ``QQuantLib/AE/ae_class.py``. La clase recibe el oráculo, el
``target``, el ``index``, el tipo de algoritmo (``ae_type``) y un único
diccionario de kwargs con la configuración de **todos** los algoritmos: cada
algoritmo toma las claves que necesita (y usa sus valores por defecto para las
que falten).

Convenio de resultados (el del original, sin cambios, porque hay librerías por
encima que dependen de él): ``ae_pdf`` contiene ``ae``, ``ae_l`` y ``ae_u``
**tal como los devuelve cada algoritmo**. En MLAE, CQPEAE, IQAE, mIQAE, MCAE y
BAYESQAE son la **probabilidad** :math:`a`; en RQAE, mRQAE, sRQAE y eRQAE son
la **amplitud** (real y con signo) :math:`\\sqrt{a}`.

Diferencias con el original:

* Simulador: ``infrastructure``, ``backend`` y ``run_kwargs`` (se pasan tal
  cual a cada algoritmo) en lugar de ``qpu``.
* ``IQPEAE`` no está portado (descartado): pedirlo da ``ValueError``.
* CQPEAE se configura, como los demás algoritmos, con ``epsilon`` y
  ``alpha`` (el CQPEAE original solo usaba ``auxiliar_qbits_number``). El
  CQPEAE del port exige ``auxiliar_qbits_number`` **o** ``epsilon``: si el
  diccionario trae los dos, ``AE`` usa ``epsilon``, ignora
  ``auxiliar_qbits_number`` y lo avisa con un ``UserWarning``. ``alpha`` se
  pasa tal cual (con ``alpha`` CQPEAE añade qubits auxiliares para garantizar
  la probabilidad de éxito).
* MCAE, igual que CQPEAE, exige ``shots`` **o** ``epsilon`` (con ``alpha``
  se determinan mutuamente): si el diccionario trae los dos, ``AE`` usa
  ``epsilon`` (los shots salen de :math:`N = \\lceil\\ln(2/\\alpha)/(2\\epsilon^2)
  \\rceil`), ignora ``shots`` y lo avisa con un ``UserWarning``.
* BAYESQAE (port) no admite ``shots`` (mide con ``warm_shots`` y
  ``bayes_shots``): ``AE`` quita ``shots`` del diccionario antes de crearlo,
  sin aviso, para que un diccionario compartido sirva también para BAYESQAE.
* Al cambiar ``ae_type`` se vacían todos los resultados (el original dejaba
  ``max_oracle_depth``, ``schedule_pdf``, ``quantum_times``, ``quantum_time``
  y ``run_time`` de la ejecución anterior).
* ``oracle``, ``target`` e ``index`` obligatorios: ``ValueError`` si faltan
  (el original usaba ``text_is_none``). El mensaje de ``ae_type`` desconocido
  lista todos los algoritmos.

Autores del original: Alberto Pedro Manzano Herrero & Gonzalo Ferro
"""

import warnings

import pandas as pd

from polypus_qquantlib.AE.ae_classical_qpe import CQPEAE
from polypus_qquantlib.AE.bayesian_ae import BAYESQAE
from polypus_qquantlib.AE.extended_real_quantum_ae import eRQAE
from polypus_qquantlib.AE.iterative_quantum_ae import IQAE
from polypus_qquantlib.AE.maximum_likelihood_ae import MLAE
from polypus_qquantlib.AE.modified_iterative_quantum_ae import mIQAE
from polypus_qquantlib.AE.modified_real_quantum_ae import mRQAE
from polypus_qquantlib.AE.montecarlo_ae import MCAE
from polypus_qquantlib.AE.real_quantum_ae import RQAE
from polypus_qquantlib.AE.shots_real_quantum_ae import sRQAE

__all__ = ["AE", "AE_CLASSES"]

#: Algoritmos disponibles: ``ae_type`` -> clase.
AE_CLASSES = {
    "MLAE": MLAE,
    "CQPEAE": CQPEAE,
    "IQAE": IQAE,
    "mIQAE": mIQAE,
    "RQAE": RQAE,
    "mRQAE": mRQAE,
    "eRQAE": eRQAE,
    "sRQAE": sRQAE,
    "MCAE": MCAE,
    "BAYESQAE": BAYESQAE,
}


class AE:
    """
    Clase para crear y resolver un problema de estimación de amplitud.

    Parameters
    ----------
    oracle : polypus.Circuit
        Oráculo :math:`\\mathcal{A}`.
    target : list of ints
        Estado objetivo (bit más significativo primero).
    index : list of ints
        Qubits del registro de ``target``.
    ae_type : str
        Algoritmo: ``"MLAE"``, ``"CQPEAE"``, ``"IQAE"``, ``"mIQAE"``,
        ``"RQAE"``, ``"mRQAE"``, ``"eRQAE"``, ``"sRQAE"``, ``"MCAE"`` o
        ``"BAYESQAE"``. Puede darse más tarde (atributo ``ae_type``).
    kwargs : dictionary
        Configuración de los algoritmos (se guarda en ``solver_dict`` y se
        pasa entera al algoritmo elegido), incluidos ``infrastructure``,
        ``backend`` y ``run_kwargs``.
    """

    def __init__(self, oracle=None, target=None, index=None, ae_type=None, **kwargs):
        # Setting attributes
        for value, name in ((oracle, "oracle"), (target, "target"), (index, "index")):
            if value is None:
                raise ValueError(f"{name} can not be None")
        self.oracle = oracle
        self.target = target
        self.index = index

        # Processing kwargs
        self.solver_dict = kwargs

        self._ae_type = ae_type
        # attributes created
        self.solver_ae = None
        self._reset_results()

    def _reset_results(self):
        self.ae_pdf = None
        self.oracle_calls = None
        self.max_oracle_depth = None
        self.schedule_pdf = None
        self.quantum_times = []
        self.quantum_time = None
        self.run_time = None

    @property
    def ae_type(self):
        """Algoritmo de estimación de amplitud elegido."""
        return self._ae_type

    @ae_type.setter
    def ae_type(self, stringvalue):
        self._ae_type = stringvalue
        self.solver_ae = None
        self._reset_results()

    def _solver_kwargs(self):
        """kwargs para el algoritmo elegido (casos CQPEAE, MCAE y BAYESQAE)."""
        kwargs = dict(self.solver_dict)
        if (
            self.ae_type == "CQPEAE"
            and kwargs.get("auxiliar_qbits_number", None) is not None
            and kwargs.get("epsilon", None) is not None
        ):
            warnings.warn(
                "AE with CQPEAE: both epsilon and auxiliar_qbits_number were "
                "provided; epsilon = {} is used and auxiliar_qbits_number is "
                "ignored for CQPEAE.".format(kwargs["epsilon"]),
                UserWarning,
                stacklevel=3,
            )
            kwargs.pop("auxiliar_qbits_number")
        if (
            self.ae_type == "MCAE"
            and kwargs.get("shots", None) is not None
            and kwargs.get("epsilon", None) is not None
        ):
            warnings.warn(
                "AE with MCAE: both epsilon and shots were provided; "
                "epsilon = {} is used and shots is ignored for MCAE.".format(
                    kwargs["epsilon"]
                ),
                UserWarning,
                stacklevel=3,
            )
            kwargs.pop("shots")
        if self.ae_type == "BAYESQAE":
            kwargs.pop("shots", None)
        return kwargs

    def create_ae_solver(self):
        """Crea el objeto del algoritmo elegido (atributo ``solver_ae``)."""
        if self.ae_type is None:
            raise ValueError("ae_type attribute can not be None")
        if self.ae_type == "IQPEAE":
            raise ValueError(
                "IQPEAE is not available in polypus_qquantlib (it has not been "
                "ported). Please use one of: {}".format(", ".join(AE_CLASSES))
            )
        if self.ae_type not in AE_CLASSES:
            raise ValueError(
                "AE algorithm IS NOT PROVIDED in ae_type parameter. "
                "Please use one of: {}".format(", ".join(AE_CLASSES))
            )
        self.solver_ae = AE_CLASSES[self.ae_type](
            self.oracle,
            target=self.target,
            index=self.index,
            **self._solver_kwargs()
        )

    def run(self):
        """Crea el algoritmo, lo ejecuta y recoge sus resultados.

        Rellena ``ae_pdf`` (columnas ``ae``, ``ae_l`` y ``ae_u``, tal como las
        devuelve el algoritmo: probabilidad, o amplitud en la familia RQAE),
        ``oracle_calls``, ``max_oracle_depth``, ``schedule_pdf``,
        ``quantum_times``, ``quantum_time`` y ``run_time``.
        """
        # create AE algorithm object
        self.create_ae_solver()
        self.solver_ae.run()
        self.oracle_calls = self.solver_ae.oracle_calls
        self.max_oracle_depth = self.solver_ae.max_oracle_depth
        self.schedule_pdf = self.solver_ae.schedule_pdf

        # Recover amplitude estimation from ae_solver
        self.ae_pdf = pd.DataFrame(
            [self.solver_ae.ae, self.solver_ae.ae_l, self.solver_ae.ae_u],
            index=["ae", "ae_l", "ae_u"],
        ).T
        self.quantum_times = self.solver_ae.quantum_times
        self.quantum_time = self.solver_ae.quantum_time
        self.run_time = self.solver_ae.run_time
