"""
Tests de ``polypus_qquantlib.AE.extended_real_quantum_ae`` (eRQAE).

Comprueba:

* que el algoritmo acota la amplitud real (con signo) con semianchura <= epsilon
  con los cuatro tipos de schedule;
* las funciones de schedule (primer paso k=0, gammas que suman gamma, orden);
* los errores (sin schedule, schedule de un solo paso, tipo desconocido...);
* que ``run`` vacía ``schedule`` (el original lo acumulaba entre ejecuciones);
* ``circuit_statistics`` y ``schedule``;
* la cobertura de las cotas (muestreando las probabilidades exactas).

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_extended_real_quantum_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_extended_real_quantum_ae.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polypus_qquantlib.AE.real_quantum_ae as rqae_module  # noqa: E402
from polypus_qquantlib.AE.extended_real_quantum_ae import (  # noqa: E402
    eRQAE,
    select_schedule,
)
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402
from test_modified_real_quantum_ae import (  # noqa: E402
    exact_amplitude,
    problem,
    sampled_measure_hits,
    two_qubit_oracle,
)

SCHEDULES = [
    {"type": "exp_const", "ratio_slope_k": 3.5, "ratio_slope_gamma": None},
    {"type": "exp_exp", "ratio_slope_k": 2.5, "ratio_slope_gamma": 3.5},
    {"type": "exp_exp", "ratio_slope_k": 2.5, "ratio_slope_gamma": -3.5},
    {"type": "linear_linear", "ratio_slope_k": 2.5, "ratio_slope_gamma": 4.5},
    {"type": "linear_linear", "ratio_slope_k": 2.5, "ratio_slope_gamma": -4.5},
    {"type": "linear_const", "ratio_slope_k": 2.5, "ratio_slope_gamma": None},
]


# ---------------------------------------------------------------------------
def test_erqae():
    """La amplitud (negativa) de f queda acotada con todos los schedules."""
    oracle, f, n = problem()
    target = [0, 0, 1, 1]
    a_real = f[bitfield_to_int(target)]
    for j, schedule in enumerate(SCHEDULES):
        erqae = eRQAE(oracle, target, [0, 1, 2, 3], epsilon=0.01, gamma=0.05,
                      erqae_schedule=schedule, run_kwargs={"seed": 10 + j})
        erqae.run()
        assert erqae.ae_l * np.sqrt(2) ** n <= a_real <= erqae.ae_u * np.sqrt(2) ** n
        assert (erqae.ae_u - erqae.ae_l) / 2 <= 0.01


def test_schedules():
    for schedule in SCHEDULES:
        for epsilon in (0.01, 0.001):
            k_list, gamma_list = select_schedule(schedule, epsilon, 0.05)
            assert len(k_list) == len(gamma_list) >= 2
            assert k_list[0] == 0
            assert np.isclose(sum(gamma_list), 0.05)
            assert all(b >= a for a, b in zip(k_list[1:-1], k_list[2:-1]))
            slope = schedule["ratio_slope_gamma"]
            if slope is None:
                assert np.allclose(gamma_list, gamma_list[0])
            elif slope > 0:
                assert gamma_list[0] < gamma_list[-1]
            else:
                assert gamma_list[0] > gamma_list[-1]


def test_errors():
    oracle, _, _ = problem()
    target, index = [0, 0, 1, 1], [0, 1, 2, 3]
    try:
        eRQAE(oracle, target, index)
    except ValueError:
        pass
    else:
        raise AssertionError("sin erqae_schedule debería fallar")
    for bad in ({"type": "nope", "ratio_slope_k": 2, "ratio_slope_gamma": None},):
        try:
            eRQAE(oracle, target, index, erqae_schedule=bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} debería fallar")
    try:
        select_schedule([("type", "exp_const")], 0.01, 0.05)
    except TypeError:
        pass
    else:
        raise AssertionError("un schedule que no es dict debería fallar")
    # exp_exp con epsilon grosero: schedule de un solo paso -> ValueError claro
    coarse = {"type": "exp_exp", "ratio_slope_k": 2.5, "ratio_slope_gamma": 2}
    assert len(select_schedule(coarse, 0.2, 0.05)[0]) == 1
    erqae = eRQAE(oracle, target, index, epsilon=0.2, erqae_schedule=coarse)
    try:
        erqae.run()
    except ValueError as error:
        assert "at least two steps" in str(error)
    else:
        raise AssertionError("un schedule de un solo paso debería fallar")
    # Listas de distinta longitud
    try:
        erqae.erqae(0.01, 0.05, [0, 1, 3], [0.01, 0.01])
    except ValueError:
        pass
    else:
        raise AssertionError("listas de distinta longitud deberían fallar")
    # index parcial y epsilon/gamma fuera de rango
    schedule = SCHEDULES[0]
    for kwargs in ({"epsilon": 0}, {"gamma": 1}):
        try:
            eRQAE(oracle, target, index, erqae_schedule=schedule, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} debería fallar")
    try:
        eRQAE(oracle, [1], [0], erqae_schedule=schedule)
    except ValueError:
        pass
    else:
        raise AssertionError("index parcial debería fallar")
    # q no se usa: se acepta cualquier valor
    eRQAE(oracle, target, index, erqae_schedule=schedule, q=1)


def test_run_twice_same_result():
    """El original acumulaba schedule entre ejecuciones; el port no."""
    oracle, _, _ = problem()
    erqae = eRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                  erqae_schedule=SCHEDULES[0], run_kwargs={"seed": 3})
    first = (erqae.run(), erqae.oracle_calls, erqae.schedule_pdf.copy())
    n_measures = len(erqae.quantum_times)
    second = (erqae.run(), erqae.oracle_calls, erqae.schedule_pdf.copy())
    assert first[0] == second[0] and first[1] == second[1]
    assert first[2].equals(second[2]) and len(erqae.quantum_times) == n_measures


def test_schedule_recomputed_in_run():
    oracle, _, _ = problem()
    erqae = eRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                  erqae_schedule=SCHEDULES[0], run_kwargs={"seed": 4})
    erqae.epsilon = 0.005
    erqae.run()
    assert erqae.schedule_k == select_schedule(SCHEDULES[0], 0.005, 0.05)[0]
    assert (erqae.ae_u - erqae.ae_l) / 2 <= 0.005


def test_circuit_statistics_and_schedule():
    oracle, _, _ = problem()
    erqae = eRQAE(oracle, [0, 0, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                  erqae_schedule=SCHEDULES[3], run_kwargs={"seed": 5})
    erqae.run()
    assert set(erqae.circuit_statistics) == set(erqae.schedule) and 0 in erqae.schedule
    for k, stats in erqae.circuit_statistics.items():
        assert stats["n_shots"] == erqae.schedule[k]
        assert stats["nbqbits"] == oracle.num_qubits + 1
    assert erqae.oracle_calls == sum(s * (2 * k + 1) for k, s in erqae.schedule.items())
    assert erqae.info["n_oracle"] is None


def test_bounds_coverage():
    """Cobertura empírica (eRQAE no tiene cotas teóricas)."""
    rng = np.random.default_rng(2027)
    original = rqae_module.measure_hits
    gamma, epsilon = 0.05, 0.01
    runs, failures, wide = 60, 0, 0
    rqae_module.measure_hits = sampled_measure_hits(rng)
    try:
        for run in range(runs):
            oracle = two_qubit_oracle(*rng.uniform(0, 2 * np.pi, 2))
            target = [int(b) for b in rng.integers(0, 2, 2)]
            alpha = exact_amplitude(oracle, target)
            erqae = eRQAE(oracle, target, [0, 1], epsilon=epsilon, gamma=gamma,
                          erqae_schedule=SCHEDULES[run % len(SCHEDULES)])
            erqae.run()
            failures += not (erqae.ae_l <= alpha <= erqae.ae_u)
            wide += (erqae.ae_u - erqae.ae_l) / 2 > epsilon + 1e-12
    finally:
        rqae_module.measure_hits = original
    assert wide == 0
    assert failures / runs <= gamma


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
