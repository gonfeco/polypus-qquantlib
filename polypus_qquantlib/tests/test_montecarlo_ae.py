"""
Tests de ``polypus_qquantlib.AE.montecarlo_ae`` (MCAE).

Comprueba:

* la estimación y sus cotas con el problema de los tests de IQAE;
* un ``index`` que es un subconjunto de los qubits del oráculo;
* la reproducibilidad con ``seed`` y que ``run`` no arrastre datos
  (``quantum_times`` se acumulaba en el original);
* ``schedule``, ``schedule_pdf``, ``circuit_statistics``, ``oracle_calls``;
* ``shots`` inválidos;
* ``alpha`` y la cobertura del intervalo de Chernoff-Hoeffding;
* la terna ``epsilon``/``alpha``/``shots``: se da ``shots`` o ``epsilon``,
  el otro se calcula, y las propiedades se mantienen coherentes
  (también la cobertura cuando se da ``epsilon``).

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_montecarlo_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_montecarlo_ae.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

import polypus_qquantlib.AE.montecarlo_ae as mc_module  # noqa: E402
from polypus_qquantlib.AE.montecarlo_ae import MCAE  # noqa: E402
from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402


def problem():
    """Oráculo, target, index y probabilidad real (como en los tests de IQAE)."""
    n = 3
    x = np.arange(2**n)
    p = x / np.sum(x)
    oracle = load_probability(p)
    target = [0, 0, 1]
    index = [0, 1, 2]
    return oracle, target, index, p[bitfield_to_int(target)]


# ---------------------------------------------------------------------------
def test_mcae():
    oracle, target, index, a = problem()
    mcae = MCAE(oracle, target, index, shots=10000, run_kwargs={"seed": 1})
    estimation = mcae.run()
    assert estimation == mcae.ae
    assert mcae.ae_l <= a <= mcae.ae_u
    assert np.isclose(mcae.ae_u - mcae.ae, np.sqrt(np.log(2 / 0.05) / (2 * 10000)))
    assert mcae.alpha == 0.05
    assert abs(mcae.ae - a) < 0.01


def test_index_subset():
    """P(qubit 2 = 1) = p(4) + p(5) + p(6) + p(7) = 22/28."""
    oracle, _, _, _ = problem()
    mcae = MCAE(oracle, [1], [2], shots=20000, run_kwargs={"seed": 2})
    mcae.run()
    assert abs(mcae.ae - 22 / 28) < 0.015
    # Dos qubits (2, 0): estados 4+... con bit2=1 y bit0=1 -> p(5) + p(7) = 12/28
    mcae = MCAE(oracle, [1, 1], [0, 2], shots=20000, run_kwargs={"seed": 3})
    mcae.run()
    assert abs(mcae.ae - 12 / 28) < 0.015
    # target MSB primero: target[0] <-> index[-1] (qubit 2 = 1), target[1] <-> qubit 0 = 0
    # -> estados 4 y 6: 10/28
    mcae = MCAE(oracle, [1, 0], [0, 2], shots=20000, run_kwargs={"seed": 7})
    mcae.run()
    assert abs(mcae.ae - 10 / 28) < 0.015


def test_bounds_clipped():
    """Las cotas se recortan a [0, 1]."""
    oracle = polypus.Circuit(1).x(0)
    mcae = MCAE(oracle, [1], [0], shots=10, run_kwargs={"seed": 4})
    mcae.run()
    assert mcae.ae == 1.0 and mcae.ae_u == 1.0
    assert np.isclose(mcae.ae_l, 1 - np.sqrt(np.log(2 / 0.05) / 20))
    mcae = MCAE(oracle, [0], [0], shots=10, run_kwargs={"seed": 4})
    mcae.run()
    assert mcae.ae == 0.0 and mcae.ae_l == 0.0


def test_run_twice_same_result():
    oracle, target, index, _ = problem()
    mcae = MCAE(oracle, target, index, shots=500, run_kwargs={"seed": 5})
    first = (mcae.run(), mcae.ae_l, mcae.ae_u)
    second = (mcae.run(), mcae.ae_l, mcae.ae_u)
    assert first == second
    assert len(mcae.quantum_times) == 1
    assert mcae.quantum_time == mcae.quantum_times[0] <= mcae.run_time


def test_schedule_and_statistics():
    oracle, target, index, _ = problem()
    mcae = MCAE(oracle, target, index, shots=300, run_kwargs={"seed": 6})
    mcae.run()
    assert mcae.schedule == {0: 300}
    assert list(mcae.schedule_pdf.columns) == ["m_k", "shots"]
    assert mcae.schedule_pdf.values.tolist() == [[0, 300]]
    assert mcae.oracle_calls == 300 and mcae.max_oracle_depth == 1
    assert mcae.circuit_statistics[0]["n_shots"] == 300
    assert mcae.circuit_statistics[0]["nbqbits"] == oracle.num_qubits
    mcae.shots = 50
    mcae.run()
    assert mcae.schedule == {0: 50} and mcae.oracle_calls == 50


def test_bad_shots():
    oracle, target, index, _ = problem()
    for shots in (0, -1, 2.5, True):
        try:
            MCAE(oracle, target, index, shots=shots)
        except ValueError:
            continue
        raise AssertionError(f"shots={shots} debería fallar")
    mcae = MCAE(oracle, target, index, shots=100)
    try:
        mcae.shots = 0
    except ValueError:
        pass
    else:
        raise AssertionError("asignar shots=0 debería fallar")
    assert mcae.shots == 100  # no cambia


def test_shots_or_epsilon_required():
    """Hay que dar shots o epsilon: ni los dos ni ninguno."""
    oracle, target, index, _ = problem()
    for kwargs in ({}, {"alpha": 0.1}, {"shots": 100, "epsilon": 0.1},
                   {"shots": None, "epsilon": None}):
        try:
            MCAE(oracle, target, index, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} debería fallar")
    # Un None cuenta como no dado
    assert MCAE(oracle, target, index, shots=None, epsilon=0.1).shots == 185
    assert MCAE(oracle, target, index, shots=10, epsilon=None).shots == 10


def test_bad_epsilon():
    oracle, target, index, _ = problem()
    for epsilon in (0, -0.1, True):
        try:
            MCAE(oracle, target, index, epsilon=epsilon)
        except ValueError:
            continue
        raise AssertionError(f"epsilon={epsilon} debería fallar")


def test_shots_given():
    """Con shots: epsilon es la semianchura alcanzable."""
    oracle, target, index, _ = problem()
    mcae = MCAE(oracle, target, index, shots=1000, alpha=0.1)
    assert mcae.shots == 1000
    assert np.isclose(mcae.epsilon, np.sqrt(np.log(2 / 0.1) / 2000))


def test_epsilon_given():
    """Con epsilon: N = ceil(ln(2/alpha)/(2 eps^2)) y el intervalo usa los N shots."""
    oracle, target, index, a = problem()
    for epsilon, alpha in ((0.1, 0.05), (0.01, 0.05), (0.02, 0.2), (0.5, 0.5)):
        mcae = MCAE(oracle, target, index, epsilon=epsilon, alpha=alpha)
        n_samples = int(np.ceil(np.log(2 / alpha) / (2 * epsilon**2)))
        assert mcae.shots == n_samples, (epsilon, alpha)
        assert mcae.epsilon == epsilon  # se guarda el pedido
        # N mínimo: con N shots se alcanza epsilon, con N - 1 no
        assert MCAE.chebysev_bound(n_samples, alpha) <= epsilon
        if n_samples > 1:
            assert MCAE.chebysev_bound(n_samples - 1, alpha) > epsilon
    assert MCAE(oracle, target, index, epsilon=0.1).shots == 185  # ln(40)/0.02
    mcae = MCAE(oracle, target, index, epsilon=0.01, run_kwargs={"seed": 9})
    mcae.run()
    assert mcae.schedule == {0: mcae.shots} and mcae.oracle_calls == mcae.shots
    assert mcae.ae_l <= a <= mcae.ae_u
    if mcae.ae_l > 0 and mcae.ae_u < 1:
        assert (mcae.ae_u - mcae.ae_l) / 2 <= 0.01
        assert np.isclose((mcae.ae_u - mcae.ae_l) / 2,
                          MCAE.chebysev_bound(mcae.shots, 0.05))


def test_shots_for_epsilon_inverse():
    """shots_for_epsilon(chebysev_bound(N)) = N (sin subir uno por redondeo)."""
    for alpha in (0.05, 0.2, 1e-3):
        for n_samples in (1, 7, 100, 12345):
            epsilon = MCAE.chebysev_bound(n_samples, alpha)
            assert MCAE.shots_for_epsilon(epsilon, alpha) == n_samples
    assert MCAE.shots_for_epsilon(10.0, 0.05) == 1


def test_setters_keep_consistency():
    oracle, target, index, _ = problem()
    mcae = MCAE(oracle, target, index, shots=1000)
    # shots dado: cambiar alpha recalcula epsilon, shots fijo
    mcae.alpha = 0.2
    assert mcae.shots == 1000
    assert np.isclose(mcae.epsilon, MCAE.chebysev_bound(1000, 0.2))
    # asignar epsilon: pasa a ser el dato, shots se recalcula
    mcae.epsilon = 0.05
    assert mcae.shots == MCAE.shots_for_epsilon(0.05, 0.2)
    # epsilon dado: cambiar alpha recalcula shots, epsilon fijo
    mcae.alpha = 0.01
    assert mcae.epsilon == 0.05
    assert mcae.shots == MCAE.shots_for_epsilon(0.05, 0.01)
    # asignar shots: vuelve a ser el dato
    mcae.shots = 400
    assert np.isclose(mcae.epsilon, MCAE.chebysev_bound(400, 0.01))
    mcae.alpha = 0.05
    assert mcae.shots == 400
    # alpha inválido no cambia nada
    try:
        mcae.alpha = 1.5
    except ValueError:
        pass
    else:
        raise AssertionError("alpha=1.5 debería fallar")
    assert mcae.alpha == 0.05 and mcae.shots == 400


def test_bad_alpha():
    oracle, target, index, _ = problem()
    for alpha in (0, 1, -0.1, 1.5):
        try:
            MCAE(oracle, target, index, shots=100, alpha=alpha)
        except ValueError:
            continue
        raise AssertionError(f"alpha={alpha} debería fallar")


def test_alpha_width():
    """La semianchura es sqrt(ln(2/alpha)/(2N)) (antes del recorte a [0, 1])."""
    oracle, target, index, _ = problem()
    for alpha in (0.2, 0.05, 0.001):
        for shots in (100, 1000):
            mcae = MCAE(oracle, target, index, shots=shots, alpha=alpha,
                        run_kwargs={"seed": 8})
            mcae.run()
            width = np.sqrt(np.log(2 / alpha) / (2 * shots))
            assert np.isclose(MCAE.chebysev_bound(shots, alpha), width)
            if mcae.ae_l > 0 and mcae.ae_u < 1:
                assert np.isclose((mcae.ae_u - mcae.ae_l) / 2, width)


def test_bounds_coverage():
    """P(a fuera de [a_l, a_u]) <= alpha (Hoeffding), con alpha = 0.05 y 0.2,
    dando shots o dando epsilon."""
    rng = np.random.default_rng(2028)
    original = mc_module.measure_hits

    def binomial_hits(circuit, target, index, shots, **kwargs):
        return int(rng.binomial(shots, binomial_hits.p))

    runs = 3000
    mc_module.measure_hits = binomial_hits
    try:
        oracle, target, index, _ = problem()
        for alpha in (0.05, 0.2):
            failures = 0
            for _ in range(runs):
                binomial_hits.p = rng.uniform(0, 1)
                if rng.uniform() < 0.5:
                    shots = int(rng.integers(1, 2000))
                    mcae = MCAE(oracle, target, index, shots=shots, alpha=alpha)
                else:
                    epsilon = rng.uniform(0.02, 0.5)
                    mcae = MCAE(oracle, target, index, epsilon=epsilon, alpha=alpha)
                    assert MCAE.chebysev_bound(mcae.shots, alpha) <= epsilon
                mcae.run()
                failures += not (mcae.ae_l <= binomial_hits.p <= mcae.ae_u)
            assert failures / runs <= alpha
    finally:
        mc_module.measure_hits = original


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
