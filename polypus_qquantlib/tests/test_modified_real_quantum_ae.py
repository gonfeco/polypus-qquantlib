"""
Tests de ``polypus_qquantlib.AE.modified_real_quantum_ae`` (mRQAE).

Comprueba:

* que el algoritmo acota la amplitud real (con signo) con semianchura <= epsilon;
* los parámetros del Teorema B.1 del artículo (EPJ QT 12:28, 2025) y sus
  propiedades (salto de amplificación >= q, suma de gamma_i <= gamma);
* que ``compute_info`` da lo mismo que las fórmulas del original;
* los shots de cada paso, ``schedule`` y ``circuit_statistics``;
* que ``index`` debe ser todo el registro y que ``q > 1``;
* la cobertura de las cotas (muestreando las probabilidades exactas).

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_modified_real_quantum_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_modified_real_quantum_ae.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

import polypus_qquantlib.AE.real_quantum_ae as rqae_module  # noqa: E402
from polypus_qquantlib.AE.modified_real_quantum_ae import mRQAE  # noqa: E402
from polypus_qquantlib.AE.real_quantum_ae import RQAE  # noqa: E402
from polypus_qquantlib.DL.data_loading import (  # noqa: E402
    load_array,
    uniform_distribution,
)
from polypus_qquantlib.utils.data_extracting import get_results  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402


def problem():
    """Oráculo de los tests de RQAE: uniforme + load_array(f) con f <= 0."""
    n = 3
    x = np.arange(2**n)
    f = -x / np.max(x)
    oracle = polypus.Circuit(n + 1)
    oracle.compose(uniform_distribution(n), qubits=list(range(n)))
    oracle.compose(load_array(f))
    return oracle, f, n


def exact_amplitude(oracle, target, index=None):
    """Amplitud real de ``target`` (sobre ``index``, por defecto 0..n-1)."""
    state = np.asarray(polypus.statevector(oracle))
    n = oracle.num_qubits
    index = list(range(n)) if index is None else index
    position = sum(
        bit << index[len(target) - 1 - i] for i, bit in enumerate(target)
    )
    return state[position].real


def two_qubit_oracle(theta0, theta1):
    """RY en cada qubit: amplitudes reales de cualquier signo."""
    return polypus.Circuit(2).ry(0, float(theta0)).ry(1, float(theta1))


def sampled_measure_hits(rng):
    """``measure_hits`` que muestrea (multinomial) las probabilidades exactas."""

    def sampled_hits(circuit, target, index, shots, **kwargs):
        pdf = get_results(circuit, shots=0, qubits=index)
        probs = dict(zip(pdf["Int_lsb"], pdf["Probability"]))
        size = 2 ** len(index)
        vector = np.array([probs.get(i, 0.0) for i in range(size)])
        counts = rng.multinomial(shots, vector / vector.sum())
        if isinstance(target[0], list):
            return [int(counts[bitfield_to_int(t)]) for t in target]
        return int(counts[bitfield_to_int(target)])

    return sampled_hits


# ---------------------------------------------------------------------------
def test_mrqae():
    """Como el test de RQAE: la amplitud (negativa) de f queda acotada."""
    oracle, f, n = problem()
    target = [0, 0, 1, 1]
    index = [0, 1, 2, 3]
    mrqae = mRQAE(oracle, target, index, epsilon=0.01, q=2, gamma=0.05,
                  run_kwargs={"seed": 1})
    a_real = f[bitfield_to_int(target)]
    assert np.isclose(exact_amplitude(oracle, target), a_real / np.sqrt(2) ** n)
    mrqae.run()
    a_low = mrqae.ae_l * np.sqrt(2) ** n
    a_up = mrqae.ae_u * np.sqrt(2) ** n
    assert (a_real > a_low) and (a_real <= a_up)
    assert (mrqae.ae_u - mrqae.ae_l) / 2 <= 0.01
    assert isinstance(mrqae, RQAE)


def test_epsilon_probability():
    """Ec. (63): primer paso con sin, pasos amplificados con sin^2 y pi/4."""
    for ratio in (1.2, 2, 3.5):
        assert np.isclose(
            mRQAE.epsilon_probability(ratio, 0),
            0.5 * np.sin(np.pi / (2 * (ratio + 2))),
        )
        previous = 0
        for k in (1, 2, 5, 50):
            eps_p = mRQAE.epsilon_probability(ratio, k)
            assert np.isclose(
                eps_p, 0.5 * np.sin(np.pi / (4 * (ratio + 2 / (2 * k + 1)))) ** 2
            )
            # Crece con k hacia epsilon_infinity = ½ sin²(π/(4q))
            assert eps_p > previous
            previous = eps_p
            # Propiedad ii): π/(4 asin√(2ε_p)) - 2/(2k+1) >= q
            jump = np.pi / (4 * np.arcsin(np.sqrt(2 * eps_p))) - 2 / (2 * k + 1)
            assert jump >= ratio - 1e-12
        eps_inf = mRQAE.mrqae_parameters(ratio, 0.01, 0.05)["epsilon_infinity"]
        assert np.isclose(eps_inf, 0.5 * np.sin(np.pi / (4 * ratio)) ** 2)
        assert mRQAE.epsilon_probability(ratio, 10**6) < eps_inf
        assert np.isclose(mRQAE.epsilon_probability(ratio, 10**6), eps_inf, rtol=1e-5)
        # Primer paso: semianchura de la amplitud ε_p(q,0)/(2 b_1) da k_2 >= 1
        eps_a1 = mRQAE.epsilon_probability(ratio, 0) / (2 * 0.5)
        k_2 = np.floor(np.pi / (4 * np.arcsin(2 * eps_a1)) - 0.5)
        assert 2 * k_2 + 1 >= ratio


def test_gamma_schedule_sums_to_gamma():
    """Con saltos >= q, la suma de gamma_i no pasa de gamma (propiedad v)."""
    for ratio, epsilon, gamma in ((2, 0.001, 0.05), (1.3, 0.0005, 0.01)):
        k_max = mRQAE.mrqae_parameters(ratio, epsilon, gamma)["k_max"]
        # Peor caso: K_i = (2k_max+1)/q^j (el último en k_max), más el primero
        bigk = [(2 * k_max + 1) / ratio**j for j in range(60)]
        total = mRQAE.gamma_step(ratio, gamma, 0, k_max) + sum(
            0.5 * gamma * (ratio - 1) * big / (ratio * (2 * k_max + 1)) for big in bigk
        )
        assert total <= gamma


def test_compute_info_same_as_original():
    """compute_info = fórmulas del original (copiadas de QQuantLib)."""
    for ratio, epsilon, gamma in ((2, 0.01, 0.05), (1.2, 0.001, 0.01), (5, 0.02, 0.1)):
        info = mRQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma)
        eps = 0.5 * epsilon
        epsilon_infinity = 0.5 * np.sin(np.pi / (4 * ratio)) ** 2
        k_max = int(np.ceil(
            np.arcsin(np.sqrt(2 * epsilon_infinity)) / np.arcsin(2 * eps) - 0.5
        ))
        epsilon_p = 0.5 * np.sin(np.pi / (4 * (ratio + 2))) ** 2
        coef_0 = (2 * k_max + 1) * (ratio / (ratio - 1)) / (4 * epsilon_p**2)
        inside_log = ratio ** (ratio / (ratio - 1)) / (gamma * (ratio - 1))
        n_grover = coef_0 * np.log(4 * np.sqrt(np.e) * inside_log)
        epsilon_0 = 0.5 * np.sin(np.pi / (2 * (ratio + 2)))
        gamma_0 = 0.5 * gamma * (ratio - 1) / (ratio * (2 * k_max + 1))
        n_0 = np.ceil(np.log(2 / gamma_0) / (2 * epsilon_0**2))
        big_t = np.log(
            2.0 * ratio * ratio * np.arcsin(np.sqrt(2.0 * epsilon_infinity))
            / np.arcsin(2.0 * eps)
        ) / np.log(ratio)
        assert info["k_max"] == k_max
        assert np.isclose(info["epsilon_infinity"], epsilon_infinity)
        assert np.isclose(info["epsilon_p"], epsilon_p)
        assert np.isclose(info["epsilon_0"], epsilon_0)
        assert np.isclose(info["n_grover"], n_grover)
        assert np.isclose(info["n_0"], n_0)
        assert np.isclose(info["n_oracle"], 2 * n_grover + n_0)
        assert np.isclose(info["big_t"], big_t)


def test_coarse_epsilon_single_step():
    """Con epsilon grosero basta el primer paso (gamma_0 = gamma)."""
    par = mRQAE.mrqae_parameters(2, 0.45, 0.05)
    assert par["gamma_0"] == 0.05
    assert np.isclose(par["epsilon_0"], 2 * par["epsilon_internal"] * 0.5)
    oracle = two_qubit_oracle(4.0, 1.1)
    mrqae = mRQAE(oracle, [1, 0], [0, 1], epsilon=0.45, run_kwargs={"seed": 2})
    mrqae.run()
    assert set(mrqae.schedule) == {0} and mrqae.schedule[0] == par["n_0"]
    assert (mrqae.ae_u - mrqae.ae_l) / 2 <= 0.45 + 1e-12


def test_index_must_be_full_register():
    oracle, _, _ = problem()
    for target, index in (([1], [0]), ([0, 1], [0, 1]), ([0, 1, 1], [1, 2, 3])):
        try:
            mRQAE(oracle, target, index)
        except ValueError:
            continue
        raise AssertionError(f"index={index} debería fallar")


def test_bad_parameters():
    oracle, _, _ = problem()
    target, index = [0, 0, 1, 1], [0, 1, 2, 3]
    for kwargs in ({"q": 1}, {"q": 0.5}, {"epsilon": 0}, {"epsilon": 1.5},
                   {"gamma": 0}, {"gamma": 1}):
        try:
            mRQAE(oracle, target, index, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} debería fallar")
    try:
        mRQAE.compute_info(ratio=1)
    except ValueError:
        pass
    else:
        raise AssertionError("compute_info con q=1 debería fallar")


def test_schedule_shots_per_step():
    """Shots de cada k = múltiplo de N_i(k) (ec. 60); el primer paso, n_0."""
    oracle, _, _ = problem()
    ratio, epsilon, gamma = 2, 0.005, 0.05
    mrqae = mRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=epsilon, q=ratio,
                  gamma=gamma, run_kwargs={"seed": 4})
    mrqae.run()
    par = mRQAE.mrqae_parameters(ratio, epsilon, gamma)
    assert mrqae.schedule[0] == par["n_0"]
    for k, shots in mrqae.schedule.items():
        if k == 0:
            continue
        assert 1 <= k <= par["k_max"]
        eps_p = mRQAE.epsilon_probability(ratio, k)
        gamma_i = mRQAE.gamma_step(ratio, gamma, k, par["k_max"])
        n_i = int(np.ceil(np.log(2.0 / gamma_i) / (2 * eps_p**2)))
        assert shots % n_i == 0


def test_run_twice_same_result():
    """Dos run() con la misma semilla dan lo mismo: no se arrastran datos."""
    oracle, _, _ = problem()
    mrqae = mRQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                  run_kwargs={"seed": 3})
    first = (mrqae.run(), mrqae.oracle_calls, mrqae.schedule_pdf.copy())
    n_measures = len(mrqae.quantum_times)
    second = (mrqae.run(), mrqae.oracle_calls, mrqae.schedule_pdf.copy())
    assert first[0] == second[0] and first[1] == second[1]
    assert first[2].equals(second[2])
    assert len(mrqae.quantum_times) == n_measures


def test_circuit_statistics_and_schedule():
    oracle, _, _ = problem()
    mrqae = mRQAE(oracle, [0, 0, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                  run_kwargs={"seed": 5})
    mrqae.run()
    assert set(mrqae.circuit_statistics) == set(mrqae.schedule) and 0 in mrqae.schedule
    for k, stats in mrqae.circuit_statistics.items():
        assert stats["n_shots"] == mrqae.schedule[k]
        assert stats["nbqbits"] == oracle.num_qubits + 1
    expected_calls = sum(s * (2 * k + 1) for k, s in mrqae.schedule.items())
    assert mrqae.oracle_calls == expected_calls
    assert mrqae.max_oracle_depth == 2 * max(mrqae.schedule) + 1
    assert mrqae.oracle_calls <= mrqae.info["n_oracle"]


def test_bounds_coverage():
    """Con probabilidad >= 1 - gamma el intervalo contiene la amplitud real.

    Se sustituye ``measure_hits`` por un muestreo multinomial de las
    probabilidades exactas del circuito (mucho más rápido que ejecutar).
    """
    rng = np.random.default_rng(2025)
    original = rqae_module.measure_hits
    gamma, epsilon = 0.05, 0.01
    runs, failures, wide, over = 300, 0, 0, 0
    rqae_module.measure_hits = sampled_measure_hits(rng)
    try:
        for _ in range(runs):
            oracle = two_qubit_oracle(*rng.uniform(0, 2 * np.pi, 2))
            target = [int(b) for b in rng.integers(0, 2, 2)]
            alpha = exact_amplitude(oracle, target)
            mrqae = mRQAE(oracle, target, [0, 1], epsilon=epsilon, gamma=gamma)
            mrqae.run()
            failures += not (mrqae.ae_l <= alpha <= mrqae.ae_u)
            wide += (mrqae.ae_u - mrqae.ae_l) / 2 > epsilon + 1e-12
            over += mrqae.oracle_calls > mrqae.info["n_oracle"]
    finally:
        rqae_module.measure_hits = original
    assert wide == 0 and over == 0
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
