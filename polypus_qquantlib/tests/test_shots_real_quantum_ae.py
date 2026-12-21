"""
Tests de ``polypus_qquantlib.AE.shots_real_quantum_ae`` (sRQAE).

Comprueba:

* que el algoritmo acota la amplitud real (con signo) con semianchura <= epsilon;
* los parámetros (epsilon^p del paper de RQAE; el resto, del original);
* que en un mismo k solo se suman cuentas del mismo circuito (mismo shift);
* que las tandas del primer paso se anotan con k = 0 (también con q > 3);
* ``shots``, ``q``, ``index``, ``schedule``, ``circuit_statistics`` y que
  ``run`` no arrastre datos;
* la cobertura de las cotas (muestreando las probabilidades exactas).

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_shots_real_quantum_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_shots_real_quantum_ae.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polypus_qquantlib.AE.real_quantum_ae as rqae_module  # noqa: E402
from polypus_qquantlib.AE.real_quantum_ae import RQAE  # noqa: E402
from polypus_qquantlib.AE.shots_real_quantum_ae import sRQAE  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402
from test_modified_real_quantum_ae import (  # noqa: E402
    exact_amplitude,
    problem,
    sampled_measure_hits,
    two_qubit_oracle,
)


# ---------------------------------------------------------------------------
def test_srqae():
    """La amplitud (negativa) de f queda acotada."""
    oracle, f, n = problem()
    target = [0, 0, 1, 1]
    srqae = sRQAE(oracle, target, [0, 1, 2, 3], epsilon=0.01, gamma=0.05,
                  shots=100, run_kwargs={"seed": 1})
    srqae.run()
    a_real = f[bitfield_to_int(target)]
    assert srqae.ae_l * np.sqrt(2) ** n <= a_real <= srqae.ae_u * np.sqrt(2) ** n
    assert (srqae.ae_u - srqae.ae_l) / 2 <= 0.01
    assert isinstance(srqae, RQAE)
    assert srqae.ratio == 3 and srqae.shots == 100


def test_parameters():
    """epsilon^p del paper de RQAE (pi/2); el resto, del original."""
    for ratio, epsilon, gamma in ((3, 0.01, 0.05), (2, 0.001, 0.01), (5, 0.02, 0.1)):
        par = sRQAE.srqae_parameters(ratio, epsilon, gamma)
        eps = 0.5 * epsilon
        eps_p = 0.5 * np.sin(np.pi / (2.0 * (ratio + 2))) ** 2
        big_t = np.ceil(np.log(ratio**2 * np.pi / np.arcsin(2 * eps)) / np.log(ratio))
        assert np.isclose(par["theoretical_epsilon"], eps_p)
        assert par["k_max"] == int(np.ceil(0.5 * np.pi / np.arcsin(2 * eps) - 0.5))
        assert par["big_t"] == big_t and np.isclose(par["gamma_i"], gamma / big_t)
        assert par["shots_max"] == int(
            np.ceil(1 / (2 * eps_p**2) * np.log(2 * big_t / gamma)))
        assert np.isclose(par["shift"], eps_p / np.sin(np.pi / (2 * (ratio + 2))))
        assert np.isclose(par["shift"], 0.5 * np.sin(np.pi / (2 * (ratio + 2))))
        info = sRQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma, shots=10)
        assert info["n_grover"] is None and info["n_oracle"] is None
        assert info["shots_max"] == par["shots_max"]


def test_same_shift_for_each_k():
    """Las tandas de un mismo k usan el mismo circuito (mismo shift)."""
    oracle, _, _ = problem()
    srqae = sRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.002, shots=10,
                  run_kwargs={"seed": 2})
    log = []
    original = srqae.quantum_step

    def logged(shift, k):
        log.append((k, shift))
        return original(shift, k)

    srqae.quantum_step = logged
    srqae.run()
    repeated = 0
    for (k1, s1), (k2, s2) in zip(log[:-1], log[1:]):
        if k1 == k2:
            repeated += 1
            assert s1 == s2
    assert repeated > 0  # con 10 shots hay tandas repetidas


def test_first_step_recorded_as_k0():
    """Con q > 3 todas las tandas del primer paso se anotan con k = 0."""
    oracle, _, _ = problem()
    srqae = sRQAE(oracle, [0, 0, 1, 1], [0, 1, 2, 3], epsilon=0.01, q=5, shots=10,
                  run_kwargs={"seed": 3})
    first = []
    original = srqae.first_step_hits

    def logged(shift, shots, seed=None):
        first.append(shots)
        return original(shift, shots, seed)

    srqae.first_step_hits = logged
    srqae.run()
    assert len(first) > 1
    assert srqae.schedule[0] == sum(first)
    assert srqae.oracle_calls == sum(s * (2 * k + 1) for k, s in srqae.schedule.items())


def test_shots_never_exceed_shots_max():
    oracle, _, _ = problem()
    srqae = sRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.005, shots=1000,
                  run_kwargs={"seed": 4})
    srqae.run()
    shots_max = srqae.info["shots_max"]
    assert all(shots <= shots_max for shots in srqae.schedule.values())


def test_bad_parameters():
    oracle, _, _ = problem()
    target, index = [0, 0, 1, 1], [0, 1, 2, 3]
    for kwargs in ({"q": 1}, {"epsilon": 0}, {"gamma": 1}, {"shots": 0},
                   {"shots": 2.5}, {"shots": -3}):
        try:
            sRQAE(oracle, target, index, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} debería fallar")
    for target, index in (([1], [0]), ([0, 1], [0, 1])):
        try:
            sRQAE(oracle, target, index)
        except ValueError:
            continue
        raise AssertionError(f"index={index} debería fallar")


def test_run_twice_same_result():
    oracle, _, _ = problem()
    srqae = sRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.02, shots=50,
                  run_kwargs={"seed": 5})
    first = (srqae.run(), srqae.oracle_calls, srqae.schedule_pdf.copy())
    n_measures = len(srqae.quantum_times)
    second = (srqae.run(), srqae.oracle_calls, srqae.schedule_pdf.copy())
    assert first[0] == second[0] and first[1] == second[1]
    assert first[2].equals(second[2]) and len(srqae.quantum_times) == n_measures


def test_circuit_statistics_and_schedule():
    oracle, _, _ = problem()
    srqae = sRQAE(oracle, [0, 0, 1, 1], [0, 1, 2, 3], epsilon=0.02, shots=50,
                  run_kwargs={"seed": 6})
    srqae.run()
    assert set(srqae.circuit_statistics) == set(srqae.schedule) and 0 in srqae.schedule
    for k, stats in srqae.circuit_statistics.items():
        assert stats["n_shots"] == srqae.schedule[k]
        assert stats["nbqbits"] == oracle.num_qubits + 1
    assert srqae.oracle_calls == sum(s * (2 * k + 1) for k, s in srqae.schedule.items())


def test_bounds_coverage():
    """Cobertura empírica (sRQAE no tiene cotas teóricas)."""
    rng = np.random.default_rng(2026)
    original = rqae_module.measure_hits
    gamma, epsilon = 0.05, 0.01
    runs, failures, wide = 100, 0, 0
    rqae_module.measure_hits = sampled_measure_hits(rng)
    try:
        for _ in range(runs):
            oracle = two_qubit_oracle(*rng.uniform(0, 2 * np.pi, 2))
            target = [int(b) for b in rng.integers(0, 2, 2)]
            alpha = exact_amplitude(oracle, target)
            srqae = sRQAE(oracle, target, [0, 1], epsilon=epsilon, gamma=gamma, shots=50)
            srqae.run()
            failures += not (srqae.ae_l <= alpha <= srqae.ae_u)
            wide += (srqae.ae_u - srqae.ae_l) / 2 > epsilon + 1e-12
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
