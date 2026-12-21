"""
Equivalente Polypus de ``QQuantLib.utils.data_extracting.get_results``.

Simula un ``polypus.Circuit`` y devuelve los resultados en un DataFrame de
pandas con las mismas columnas que el original.

Convención de las columnas (Polypus es little-endian, como Qiskit):

* ``States``: estado como ``|q_{n-1} ... q_1 q_0>`` (qubit 0 a la derecha).
* ``Int_lsb``: entero leyendo el qubit 0 como bit menos significativo. Es el
  índice ``i`` de ``|i>`` en Polypus. El DataFrame se ordena por esta columna.
* ``Int``: entero leyendo el qubit 0 como bit más significativo (convención
  de myQLM).
* ``Probability``: probabilidad exacta (``shots=0``) o frecuencia observada.
* ``Amplitude``: amplitud (solo con ``shots=0`` y sin ``qubits``).

``measure_hits`` es la única vía por la que los algoritmos AE miden: exige
``shots >= 1`` (los shots que corresponden por el algoritmo) y devuelve el
número de aciertos. ``get_results`` sigue admitiendo ``shots=0`` (exacto) para
el uso general.
"""

import numpy as np
import pandas as pd
import polypus

from polypus_qquantlib.utils.utils import measure_state_probability

__all__ = ["get_results", "measure_hits"]


def _marginal(probabilities, n_qubits, qubits):
    """Marginaliza sobre ``qubits``: el qubit ``qubits[k]`` pasa a ser el bit k."""
    index = np.arange(2**n_qubits)
    sub_index = np.zeros_like(index)
    for k, qubit in enumerate(qubits):
        sub_index |= ((index >> qubit) & 1) << k
    return np.bincount(sub_index, weights=probabilities, minlength=2 ** len(qubits))


def get_results(
    circuit,
    shots: int = 0,
    qubits=None,
    complete: bool = True,
    infrastructure: str = "local",
    backend: str = "polypus",
    **run_kwargs,
):
    """Simula ``circuit`` y devuelve un DataFrame con los resultados.

    Parameters
    ----------
    circuit : polypus.Circuit
        Circuito sin medidas.
    shots : int
        ``0``: probabilidades y amplitudes exactas (``polypus.statevector``).
        ``> 0``: se mide todo el registro con ``polypus.run_quantum_circuit``.
    qubits : list of int
        Qubits que se quieren medir (en ese orden: ``qubits[k]`` es el bit k).
        Por defecto, todos.
    complete : bool
        Con ``shots > 0``, incluye también los estados no observados.
    infrastructure, backend, **run_kwargs
        Se pasan a ``polypus.run_quantum_circuit`` cuando ``shots > 0``.

    Returns
    -------
    pdf : pandas DataFrame
        Columnas ``States``, ``Int_lsb``, ``Probability``, ``Amplitude``
        (si procede) e ``Int``, ordenado por ``Int_lsb``.
    """
    n_qubits = circuit.num_qubits
    qubits = list(range(n_qubits)) if qubits is None else list(qubits)
    amplitudes = None

    if shots:
        measured = polypus.Circuit(n_qubits)
        measured.compose(circuit)
        measured.measure_all()
        run = polypus.run_quantum_circuit(
            measured,
            shots=shots,
            infrastructure=infrastructure,
            backend=backend,
            **run_kwargs,
        )
        full = np.zeros(2**n_qubits)
        for bitstring, count in run.merged_counts.items():
            full[int(bitstring.replace(" ", ""), 2)] += count
        full /= full.sum()
    else:
        state = np.asarray(polypus.statevector(circuit))
        full = np.abs(state) ** 2
        if qubits == list(range(n_qubits)):
            amplitudes = state

    probabilities = _marginal(full, n_qubits, qubits)
    width = len(qubits)
    bits = [format(i, f"0{width}b") for i in range(2**width)]
    pdf = pd.DataFrame(
        {
            "States": [f"|{b}>" for b in bits],
            "Int_lsb": np.arange(2**width),
            "Probability": probabilities,
        }
    )
    if amplitudes is not None:
        pdf["Amplitude"] = amplitudes
    pdf["Int"] = [int(b[::-1], 2) for b in bits]
    if shots and not complete:
        pdf = pdf[pdf["Probability"] > 0].reset_index(drop=True)
    return pdf


def measure_hits(
    circuit,
    target,
    index,
    shots: int,
    infrastructure: str = "local",
    backend: str = "polypus",
    **run_kwargs,
):
    """Mide ``circuit`` ``shots`` veces y cuenta las veces que sale ``target``.

    Es la medida que usan los algoritmos AE: ``shots`` son las medidas que
    corresponden por el algoritmo y deben ser ``>= 1`` (no hay modo exacto).

    Parameters
    ----------
    circuit : polypus.Circuit
        Circuito sin medidas.
    target : list of ints, or list of lists of ints
        Estado buscado (bit más significativo primero). También puede ser
        una lista de estados: entonces se cuentan los aciertos de cada uno
        **en las mismas medidas** (lo necesita el primer paso de RQAE).
    index : list of ints
        Qubits que forman el registro de ``target``.
    shots : int
        Medidas (entero ``>= 1``).
    infrastructure, backend, **run_kwargs
        Se pasan a ``polypus.run_quantum_circuit``.

    Returns
    -------
    int or list of ints
        Aciertos: veces que se midió ``target`` (entre 0 y ``shots``). Si
        ``target`` es una lista de estados, una lista con los aciertos de
        cada uno.
    """
    if isinstance(shots, (bool, np.bool_)) or int(shots) != shots or int(shots) < 1:
        raise ValueError(
            f"AE algorithms need an integer shots >= 1 (received {shots!r})"
        )
    shots = int(shots)
    result = get_results(
        circuit,
        shots=shots,
        qubits=[int(i) for i in index],
        infrastructure=infrastructure,
        backend=backend,
        **run_kwargs,
    )
    if len(target) > 0 and isinstance(target[0], (list, tuple, np.ndarray)):
        return [
            int(round(measure_state_probability(result, state) * shots))
            for state in target
        ]
    probability = measure_state_probability(result, target)
    return int(round(probability * shots))
