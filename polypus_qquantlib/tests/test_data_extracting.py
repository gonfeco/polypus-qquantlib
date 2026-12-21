"""
Tests de ``polypus_qquantlib.utils.data_extracting``: ``get_results`` admite
``shots=0`` (exacto) y ``measure_hits`` (la medida de los AE) exige
``shots >= 1``.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python polypus_qquantlib/tests/test_data_extracting.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.data_extracting import (  # noqa: E402
    get_results,
    measure_hits,
)
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402


def problem():
    p = np.arange(8) / 28
    return load_probability(p), p


def test_get_results_exact():
    """``shots=0`` sigue dando las probabilidades exactas."""
    circuit, p = problem()
    pdf = get_results(circuit, shots=0)
    assert np.allclose(pdf["Probability"].to_numpy(), p, atol=1e-12)
    assert "Amplitude" in pdf


def test_measure_hits_counts():
    """Devuelve un entero entre 0 y shots, compatible con la probabilidad."""
    circuit, p = problem()
    target, index = [1, 0, 1], [0, 1, 2]
    p_t = p[bitfield_to_int(target)]
    shots = 10**5
    hits = measure_hits(circuit, target, index, shots, seed=1)
    assert isinstance(hits, int) and 0 <= hits <= shots
    assert abs(hits / shots - p_t) <= 5 * np.sqrt(p_t * (1 - p_t) / shots)
    assert measure_hits(circuit, target, index, shots, seed=1) == hits
    assert 0 <= measure_hits(circuit, target, index, 1, seed=2) <= 1


def test_measure_hits_several_states():
    """Con una lista de estados cuenta cada uno en las mismas medidas."""
    circuit, _ = problem()
    index = [0, 1, 2]
    states = [[1, 0, 1], [1, 1, 1], [0, 0, 0]]
    shots = 1000
    hits = measure_hits(circuit, states, index, shots, seed=3)
    assert isinstance(hits, list) and len(hits) == 3
    # Las mismas medidas que pidiendo cada estado por separado con la misma semilla
    assert hits == [measure_hits(circuit, s, index, shots, seed=3) for s in states]
    assert hits[2] == 0  # p = 0
    assert sum(hits) <= shots


def test_measure_hits_rejects_bad_shots():
    """Sin modo exacto: 0, negativos, no enteros y booleanos dan ValueError."""
    circuit, _ = problem()
    for bad in (0, -5, 2.5, True):
        try:
            measure_hits(circuit, [1], [0], bad)
        except ValueError:
            continue
        raise AssertionError(f"shots={bad!r} debería fallar")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"PASSED {name}")
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"FAILED {name}: {type(error).__name__}: {error}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
