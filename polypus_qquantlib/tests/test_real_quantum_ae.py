"""
Tests de ``polypus_qquantlib.AE.real_quantum_ae`` (RQAE).

Incluye el test del original de QQuantLib (``test_rqae``) y comprobaciones de:

* las amplitudes del oráculo desplazado y las probabilidades de cada paso;
* que ``index`` debe ser todo el registro y que ``q > 1``;
* la cobertura de las cotas (muestreando las probabilidades exactas);
* ``circuit_statistics``, ``schedule`` y que ``run`` no arrastre datos.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_real_quantum_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_real_quantum_ae.py``.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

import polypus_qquantlib.AE.real_quantum_ae as rqae_module  # noqa: E402
from polypus_qquantlib.AE.real_quantum_ae import RQAE  # noqa: E402
from polypus_qquantlib.DL.data_loading import (  # noqa: E402
    load_array,
    uniform_distribution,
)
from polypus_qquantlib.utils.data_extracting import get_results  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402


def problem():
    """Oráculo del test original: uniforme + load_array(f) con f <= 0."""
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


# ---------------------------------------------------------------------------
def test_rqae():
    """Test del original (con la amplitud exacta y la de f)."""
    oracle, f, n = problem()
    target = [0, 0, 1, 1]
    index = [0, 1, 2, 3]
    rqae = RQAE(oracle, target, index, epsilon=0.01, q=2, gamma=0.05,
                run_kwargs={"seed": 1})
    a_real = f[bitfield_to_int(target)]
    assert np.isclose(exact_amplitude(oracle, target), a_real / np.sqrt(2) ** n)
    rqae.run()
    a_low = rqae.ae_l * np.sqrt(2) ** n
    a_up = rqae.ae_u * np.sqrt(2) ** n
    assert (a_real > a_low) and (a_real <= a_up)
    assert (rqae.ae_u - rqae.ae_l) / 2 <= 0.01


def test_shifted_oracle_amplitudes():
    """(alpha + s)/2 en |0>_c|t> y (alpha - s)/2 en |1>_c|t>, con index permutado."""
    oracle = two_qubit_oracle(4.0, 1.1)
    for index in ([0, 1], [1, 0]):
        for target in ([0, 0], [0, 1], [1, 0], [1, 1]):
            alpha = exact_amplitude(oracle, target, index)
            rqae = RQAE(oracle, target, index)
            target_ext, index_ext = rqae._extended_register()
            for s in (-0.7, 0.2, 0.9):
                rqae.shifted_oracle = s
                circuit = rqae.shifted_oracle
                a0 = exact_amplitude(circuit, target_ext, index_ext)
                a1 = exact_amplitude(circuit, [1] + target, index_ext)
                assert np.isclose(a0, (alpha + s) / 2, atol=1e-12)
                assert np.isclose(a1, (alpha - s) / 2, atol=1e-12)


def test_step_probabilities():
    """P(|0>_c|t>) tras G^k = sin^2((2k+1) arcsin(alpha/2 + b))."""
    oracle = two_qubit_oracle(4.0, 1.1)
    target, index = [1, 0], [0, 1]
    alpha = exact_amplitude(oracle, target, index)
    assert alpha < 0
    rqae = RQAE(oracle, target, index)
    target_ext, index_ext = rqae._extended_register()
    for shift in (-alpha / 2 + 0.01, 0.3, 0.45):
        for k in (0, 1, 3):
            circuit = rqae.quantum_step(shift, k)
            pdf = get_results(circuit, shots=0, qubits=index_ext)
            p = pdf.loc[pdf["Int_lsb"] == bitfield_to_int(target_ext), "Probability"].iloc[0]
            theory = np.sin((2 * k + 1) * np.arcsin(alpha / 2 + shift)) ** 2
            assert np.isclose(p, theory, atol=1e-10)


def test_index_must_be_full_register():
    oracle, _, _ = problem()
    for target, index in (([1], [0]), ([0, 1], [0, 1]), ([0, 1, 1], [1, 2, 3])):
        try:
            RQAE(oracle, target, index)
        except ValueError:
            continue
        raise AssertionError(f"index={index} debería fallar")
    try:
        RQAE(oracle, [0, 1], [0, 1, 2, 3])
    except ValueError:
        pass
    else:
        raise AssertionError("target más corto que index debería fallar")


def test_bad_parameters():
    oracle, _, _ = problem()
    target, index = [0, 0, 1, 1], [0, 1, 2, 3]
    for kwargs in ({"q": 1}, {"q": 0.5}, {"epsilon": 0}, {"epsilon": 1.5},
                   {"gamma": 0}, {"gamma": 1}):
        try:
            RQAE(oracle, target, index, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} debería fallar")
    try:
        RQAE.compute_info(ratio=1)
    except ValueError:
        pass
    else:
        raise AssertionError("compute_info con q=1 debería fallar")


def test_compute_info():
    """Parámetros del paper (Teorema 3.1) con la precisión interna epsilon/2."""
    for ratio, epsilon, gamma in ((2, 0.01, 0.05), (1.2, 0.001, 0.01), (5, 0.02, 0.1)):
        info = RQAE.compute_info(ratio=ratio, epsilon=epsilon, gamma=gamma)
        par = RQAE.rqae_parameters(ratio, epsilon, gamma)
        eps = 0.5 * epsilon
        x = np.pi / (2 * (ratio + 2))
        eps_p = 0.5 * np.sin(x) ** 2
        big_t = np.log(ratio**2 * x / np.arcsin(2 * eps)) / np.log(ratio)
        k_max = int(np.ceil(0.5 * x / np.arcsin(2 * eps) - 0.5))
        n_i = int(np.ceil(1 / (2 * eps_p**2) * np.log(2 * big_t / gamma)))
        assert np.isclose(info["theoretical_epsilon"], eps_p)
        assert info["k_max"] == k_max and np.isclose(info["big_t"], big_t)
        assert info["n_i"] == n_i and np.isclose(info["gamma_i"], gamma / big_t)
        assert np.isclose(par["shift"], 0.5 * np.sin(x))
        # Primer paso: semianchura eps_p / (2 b_1) = sin(x)/2, k_1 >= 1
        eps_a1 = par["theoretical_epsilon"] / (2 * par["shift"])
        assert np.isclose(eps_a1, 0.5 * np.sin(x))
        assert np.floor(np.pi / (4 * np.arcsin(2 * eps_a1)) - 0.5) >= 1
        # T y k_max dan lo mismo que las fórmulas del original
        eps_orig = 0.5 * np.sin(np.pi / (4.0 * (ratio + 2))) ** 2
        fan_orig = np.arcsin(np.sqrt(2 * eps_orig))
        assert k_max == int(np.ceil(fan_orig / np.arcsin(2 * eps) - 0.5))
        assert np.isclose(
            big_t, np.log(2.0 * ratio**2 * fan_orig / np.arcsin(2 * eps)) / np.log(ratio)
        )


def test_run_twice_same_result():
    """Dos run() con la misma semilla dan lo mismo: no se arrastran datos."""
    oracle, _, _ = problem()
    rqae = RQAE(oracle, [0, 1, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                run_kwargs={"seed": 3})
    first = (rqae.run(), rqae.oracle_calls, rqae.schedule_pdf.copy())
    second = (rqae.run(), rqae.oracle_calls, rqae.schedule_pdf.copy())
    assert first[0] == second[0] and first[1] == second[1]
    assert first[2].equals(second[2])
    assert len(rqae.quantum_times) == int(
        rqae.schedule_pdf["shots"].sum() / rqae.info["n_i"]
    )


def test_circuit_statistics_and_schedule():
    oracle, _, _ = problem()
    rqae = RQAE(oracle, [0, 0, 1, 1], [0, 1, 2, 3], epsilon=0.02,
                run_kwargs={"seed": 5})
    rqae.run()
    assert set(rqae.circuit_statistics) == set(rqae.schedule) and 0 in rqae.schedule
    for k, stats in rqae.circuit_statistics.items():
        assert stats["n_shots"] == rqae.schedule[k]
        assert stats["nbqbits"] == oracle.num_qubits + 1
    expected_calls = sum(s * (2 * k + 1) for k, s in rqae.schedule.items())
    assert rqae.oracle_calls == expected_calls
    assert rqae.max_oracle_depth == 2 * max(rqae.schedule) + 1


def test_bounds_coverage():
    """Con probabilidad >= 1 - gamma el intervalo contiene la amplitud real.

    Se sustituye ``measure_hits`` por un muestreo multinomial de las
    probabilidades exactas del circuito (mucho más rápido que ejecutar).
    """
    rng = np.random.default_rng(2024)
    original = rqae_module.measure_hits

    def sampled_hits(circuit, target, index, shots, **kwargs):
        pdf = get_results(circuit, shots=0, qubits=index)
        probs = pdf["Probability"].to_numpy()
        counts = rng.multinomial(shots, probs / probs.sum())
        if isinstance(target[0], list):
            return [int(counts[bitfield_to_int(t)]) for t in target]
        return int(counts[bitfield_to_int(target)])

    gamma, epsilon = 0.05, 0.01
    runs, failures, wide = 300, 0, 0
    rqae_module.measure_hits = sampled_hits
    try:
        for _ in range(runs):
            oracle = two_qubit_oracle(*rng.uniform(0, 2 * np.pi, 2))
            target = [int(b) for b in rng.integers(0, 2, 2)]
            alpha = exact_amplitude(oracle, target)
            rqae = RQAE(oracle, target, [0, 1], epsilon=epsilon, gamma=gamma)
            rqae.run()
            failures += not (rqae.ae_l <= alpha <= rqae.ae_u)
            wide += (rqae.ae_u - rqae.ae_l) / 2 > epsilon + 1e-12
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
