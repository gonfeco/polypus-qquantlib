"""
Tests de ``polypus_qquantlib.AE.maximum_likelihood_ae`` (MLAE).

Incluye el test del original de QQuantLib (``test_maximum_likelihood``)
adaptado a Polypus, más comprobaciones de las probabilidades de cada paso,
de que no hay modo exacto (cada paso se mide con sus ``n_k`` shots), del
schedule y de las estadísticas.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_maximum_likelihood.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_maximum_likelihood.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from polypus_qquantlib.AE.maximum_likelihood_ae import MLAE  # noqa: E402
from polypus_qquantlib.AE.mlae_utils import cost_function  # noqa: E402
from polypus_qquantlib.DL.data_loading import (  # noqa: E402
    load_array,
    load_pf,
    load_probability,
)


# ---------------------------------------------------------------------------
# Datos (igual que en el test original de QQuantLib)
# ---------------------------------------------------------------------------


def get_histogram(p, a, b, nbin):
    """Centros de los bins de [a, b] y probabilidad normalizada en ellos."""
    step = (b - a) / nbin
    centers = np.array([a + step * (i + 0.5) for i in range(nbin)])
    prob = p(centers)
    return centers, prob / np.sum(prob)


def launch_data(n_qbits):
    x, p_x = get_histogram(lambda x: x * x, 0.0, 1.0, 2**n_qbits)
    f_x = np.sin(x)
    return x, f_x, p_x


def load_gates(p_x, f_x):
    p_gate = load_probability(p_x)
    f_gate = load_array(np.sqrt(f_x))
    pf_gate = load_pf(p_gate, f_gate)
    return p_gate, f_gate, pf_gate


def problem(n_qbits=5):
    """pf_gate, ancilla y valor teórico de la integral."""
    _, f_x, p_x = launch_data(n_qbits)
    _, _, pf_gate = load_gates(p_x, f_x)
    return pf_gate, pf_gate.num_qubits - 1, float(np.sum(f_x * p_x))


# ---------------------------------------------------------------------------
# Test del original
# ---------------------------------------------------------------------------


def test_maximum_likelihood():
    pf_gate, ancilla, theoric_integral = problem(5)
    m_k = list(range(7))
    n_k = [200] * len(m_k)
    mlae_ = MLAE(
        pf_gate, target=[0], index=[ancilla], schedule=[m_k, n_k],
        run_kwargs={"seed": 1234},
    )
    mlae_.run()
    delta = np.abs(mlae_.ae - theoric_integral)
    print(mlae_.ae, theoric_integral, delta)
    assert delta < 0.01


# ---------------------------------------------------------------------------
# Tests nuevos
# ---------------------------------------------------------------------------


def test_step_probabilities():
    """La frecuencia de cada paso es sin^2((2m+1)θ), con a = sin^2 θ (5 sigmas)."""
    pf_gate, ancilla, a = problem(4)
    theta = np.arcsin(np.sqrt(a))
    n_k = 10**5
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla])
    for m in range(6):
        h_k, _ = mlae_.run_step(m, n_k, seed=100 + m)
        p_m = np.sin((2 * m + 1) * theta) ** 2
        assert isinstance(h_k, int) and 0 <= h_k <= n_k
        assert abs(h_k / n_k - p_m) <= 5 * np.sqrt(p_m * (1 - p_m) / n_k) + 1e-9


def test_many_shots():
    """Con muchos shots el MLAE recupera a con precisión."""
    pf_gate, ancilla, a = problem(5)
    schedule = [list(range(5)), [10**5] * 5]
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla], schedule=schedule,
                 run_kwargs={"seed": 21})
    mlae_.run()
    assert np.isclose(mlae_.ae, a, atol=1e-3)
    assert mlae_.delta <= mlae_.theta <= np.pi / 2 - mlae_.delta
    assert mlae_.h_k.dtype.kind == "i"
    assert mlae_.oracle_calls == 10**5 * (1 + 3 + 5 + 7 + 9)


def test_no_exact_mode():
    """MLAE no tiene modo exacto: ``exact`` y n_k = 0 se rechazan."""
    pf_gate, ancilla, _ = problem(3)
    for value in (True, False):
        try:
            MLAE(pf_gate, target=[0], index=[ancilla], exact=value)
        except ValueError:
            continue
        raise AssertionError(f"exact={value} debería fallar")
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla])
    try:
        mlae_.run_step(1, 0)
    except ValueError:
        return
    raise AssertionError("run_step con n_k=0 debería fallar")


def test_target_one():
    """Con target=[1] se estima 1 - a."""
    pf_gate, ancilla, a = problem(4)
    mlae_ = MLAE(pf_gate, target=[1], index=[ancilla], schedule=[[0, 1, 2], [10**5] * 3],
                 run_kwargs={"seed": 22})
    assert np.isclose(mlae_.run(), 1 - a, atol=2e-3)


def test_hk_are_counts():
    """Con shots, h_k son enteros entre 0 y n_k."""
    pf_gate, ancilla, _ = problem(3)
    n_k = [50, 73, 101]
    mlae_ = MLAE(
        pf_gate, target=[0], index=[ancilla], schedule=[[0, 1, 2], n_k],
        run_kwargs={"seed": 7},
    )
    mlae_.run()
    assert mlae_.h_k.dtype.kind == "i"
    assert np.all((0 <= mlae_.h_k) & (mlae_.h_k <= np.array(n_k)))


def test_seed_reproducible():
    pf_gate, ancilla, _ = problem(3)
    kwargs = dict(target=[0], index=[ancilla], schedule=[[0, 1, 2], [100] * 3],
                  run_kwargs={"seed": 11})
    first = MLAE(pf_gate, **kwargs)
    second = MLAE(pf_gate, **kwargs)
    first.run()
    second.run()
    assert np.array_equal(first.h_k, second.h_k)
    assert first.ae == second.ae


def test_schedules_and_oracle_calls():
    pf_gate, ancilla, _ = problem(3)
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla])
    assert np.array_equal(mlae_.m_k, np.arange(10))
    assert np.array_equal(mlae_.n_k, [100] * 10)
    mlae_.set_exponential_schedule(4, 30)
    assert np.array_equal(mlae_.m_k, [1, 2, 4, 8])
    mlae_.schedule = [[0, 1, 2], [10, 10, 10]]
    mlae_.run_kwargs = {"seed": 3}
    mlae_.run()
    assert mlae_.max_oracle_depth == 5
    mlae_.schedule = [[0, 2], [10, 20]]
    mlae_.run()
    assert mlae_.oracle_calls == 10 * 1 + 20 * 5


def test_bad_schedule():
    pf_gate, ancilla, _ = problem(3)
    for bad in ([[0, 1, 2]], [[0, 1], [10, -1]], [[0, 1], [10, 0]], [[-1, 1], [10, 10]],
                [[0.5, 1], [10, 10]]):
        try:
            MLAE(pf_gate, target=[0], index=[ancilla], schedule=bad)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"schedule {bad} debería fallar")


def test_repeated_mk_statistics():
    """Si un m_k se repite, circuit_statistics suma n_shots y h_k."""
    pf_gate, ancilla, _ = problem(3)
    mlae_ = MLAE(
        pf_gate, target=[0], index=[ancilla], schedule=[[1, 1, 2], [40, 60, 30]],
        run_kwargs={"seed": 5},
    )
    mlae_.run()
    stats = mlae_.circuit_statistics
    assert set(stats) == {1, 2}
    assert stats[1]["n_shots"] == 100
    assert stats[1]["h_k"] == mlae_.h_k[0] + mlae_.h_k[1]
    assert stats[2]["depth"] > stats[1]["depth"] > 0


def test_custom_optimizer():
    """Un optimizador distinto se usa llamando a mlae(); su resultado lo trata el usuario."""
    pf_gate, ancilla, a = problem(4)
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla], schedule=[[0, 1, 2], [10**5] * 3],
                 run_kwargs={"seed": 23})
    grid = np.linspace(mlae_.delta, np.pi / 2 - mlae_.delta, 20001)
    result, h_k, cost = mlae_.mlae(mlae_.schedule, lambda f: grid[np.argmin([f(t) for t in grid])])
    assert np.isclose(np.sin(result) ** 2, a, atol=2e-3)
    assert cost(result) == cost_function(result, [0, 1, 2], [10**5] * 3, h_k)


def test_property_setters_rebuild_grover():
    """Cambiar target reconstruye el Grover (el resultado pasa de a a 1 - a)."""
    pf_gate, ancilla, a = problem(3)
    mlae_ = MLAE(pf_gate, target=[0], index=[ancilla], schedule=[[0, 1], [10**5] * 2],
                 run_kwargs={"seed": 24})
    assert np.isclose(mlae_.run(), a, atol=2e-3)
    mlae_.target = [1]
    assert np.isclose(mlae_.run(), 1 - a, atol=2e-3)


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
