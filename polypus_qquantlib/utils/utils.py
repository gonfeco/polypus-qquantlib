"""
Utilidades generales del port de QQuantLib a Polypus.

Equivalentes Polypus de funciones de ``QQuantLib/utils/utils.py``.
"""

import numpy as np
import polypus

__all__ = [
    "bitfield_to_int",
    "check_list_type",
    "load_qn_gate",
    "measure_state_probability",
]


def bitfield_to_int(lista) -> int:
    """Entero cuya representación binaria es ``lista`` (MSB primero).

    Igual que ``bitfield_to_int`` de QQuantLib: ``[1, 0, 0]`` -> 4.
    """
    integer = 0
    for i in range(len(lista)):
        integer += int(lista[-i - 1]) * 2**i
    return int(integer)


def check_list_type(x_input, tipo):
    """Convierte ``x_input`` en un ``np.ndarray`` de tipo ``tipo``.

    Igual que ``check_list_type`` de QQuantLib: la conversión es ``safe``,
    así que, por ejemplo, floats no se aceptan como ints.

    Raises
    ------
    TypeError
        Si los elementos no se pueden convertir de forma segura.
    """
    try:
        y_output = np.array(x_input).astype(tipo, casting="safe")
    except TypeError as error:
        raise TypeError(
            f"Only lists/arrays of {tipo} are accepted"
        ) from error
    return y_output


def measure_state_probability(input_result, target) -> float:
    """Probabilidad del estado ``target`` en un DataFrame de ``get_results``.

    Igual que ``measure_state_probability`` de QQuantLib: busca la fila con
    ``Int_lsb == bitfield_to_int(target)``. Con ``get_results(..., qubits=index)``
    el qubit ``index[k]`` es el bit ``k`` de ``Int_lsb``, así que ``target[0]``
    corresponde a ``index[-1]``, la misma convención que ``grover``.

    Parameters
    ----------
    input_result : pandas.DataFrame
        Resultado de ``polypus_qquantlib.utils.data_extracting.get_results``.
    target : list of ints
        Estado buscado (bit más significativo primero).

    Returns
    -------
    float
        Probabilidad de ``target``; 0.0 si el estado no aparece.
    """
    probability = input_result[
        input_result["Int_lsb"] == bitfield_to_int(target)
    ]["Probability"]
    if len(probability) == 0:
        return 0.0
    return float(probability.values[0])


def load_qn_gate(gate: polypus.Circuit, n_times: int) -> polypus.Circuit:
    """Circuito que aplica ``gate`` ``n_times`` veces seguidas.

    Equivale a ``load_qn_gate`` de QQuantLib. Útil para potencias de un
    operador tipo Grover: ``load_qn_gate(grover(...), k)`` es :math:`G^k`.

    Parameters
    ----------
    gate : polypus.Circuit
        Circuito que se repite.
    n_times : int
        Número de repeticiones (``>= 0``; con 0 devuelve la identidad).
    """
    if n_times < 0:
        raise ValueError("n_times must be >= 0")
    circuit = polypus.Circuit(gate.num_qubits)
    for _ in range(n_times):
        circuit.compose(gate)
    return circuit
