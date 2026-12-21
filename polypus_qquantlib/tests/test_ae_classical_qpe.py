"""
Tests de ``polypus_qquantlib.AE.ae_classical_qpe`` (CQPEAE).

Incluye el test del original de QQuantLib (``test_ae_w_qpe_qft``) y
comprobaciones de:

* la distribución exacta de la QPE con el Grover (dos picos,
  :math:`a = \\cos^2(\\pi\\lambda)`);
* la elección de ``m`` a partir de ``epsilon`` y de ``p`` a partir de
  ``alpha``, los avisos y los errores de configuración;
* la probabilidad de éxito en el peor caso (Hadamard :math:`8/\\pi^2`);
* los estimadores (moda, mediana, media) y el intervalo;
* que la fracción de medidas buenas respeta la probabilidad de éxito;
* ``oracle_calls``, ``max_oracle_depth``, ``seed`` y que ``run`` no arrastre
  datos.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_ae_classical_qpe.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_ae_classical_qpe.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

from polypus_qquantlib.AE.ae_classical_qpe import (  # noqa: E402
    CQPEAE,
    ae_estimators,
    extra_qubits,
    worst_case_success_probability,
)
from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.data_extracting import get_results  # noqa: E402


def problem():
    """Oráculo, target, index y probabilidad real del test original."""
    n = 3
    x = np.arange(2**n)
    p = x / np.sum(x)
    return load_probability(p), [0, 0, 1], [0, 1, 2], p[1]


def ry_oracle(a):
    """Oráculo de 1 qubit con P(|1>) = a."""
    return polypus.Circuit(1).ry(0, 2 * np.arcsin(np.sqrt(a))), [1], [0]


def make(oracle, target, index, **kwargs):
    """CQPEAE sin mostrar los avisos informativos."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CQPEAE(oracle, target, index, **kwargs)


def raises(func, error=ValueError):
    try:
        func()
    except error:
        return True
    return False


def qpe_distribution(lam, n_aux):
    """Distribución teórica de la QPE (Hadamard) con picos en lam y 1-lam."""
    n_states = 2**n_aux
    y = np.arange(n_states) / n_states
    prob = np.zeros(n_states)
    for phase in (lam, 1 - lam):
        x = np.arange(n_states)
        amp = np.exp(2j * np.pi * np.outer(phase - y, x)).sum(1) / n_states
        prob += 0.5 * np.abs(amp) ** 2
    return prob


# ---------------------------------------------------------------------------
# Test del original
# ---------------------------------------------------------------------------


def test_ae_w_qpe_qft():
    """Test del original: m=4, 10 shots, error < 0.005 (con la moda)."""
    oracle, target, index, a = problem()
    solver = make(oracle, target, index, auxiliar_qbits_number=4, shots=10,
                  run_kwargs={"seed": 1234})
    solver.run()
    assert abs(solver.ae - a) < 0.005


# ---------------------------------------------------------------------------
# Distribución y relación fase-probabilidad
# ---------------------------------------------------------------------------


def test_exact_distribution_two_peaks():
    """La QPE del Grover da 1/2 P(lam) + 1/2 P(1-lam) con a = cos^2(pi lam)."""
    for a in [0.1, 0.37, 0.8]:
        oracle, target, index = ry_oracle(a)
        solver = make(oracle, target, index, auxiliar_qbits_number=5, shots=1)
        solver.run()
        exact = get_results(solver.cqpe.circuit, shots=0, qubits=solver.cqpe.q_aux)
        lam = np.arccos(np.sqrt(a)) / np.pi
        assert np.allclose(exact["Probability"].values, qpe_distribution(lam, 5),
                           atol=1e-10)


# ---------------------------------------------------------------------------
# Configuración: m, p, avisos y errores
# ---------------------------------------------------------------------------


def test_epsilon_to_qubits():
    oracle, target, index, _ = problem()
    for epsilon, m in [(0.2, 4), (np.pi / 16, 4), (0.01, 9), (1e-3, 12)]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solver = CQPEAE(oracle, target, index, epsilon=epsilon, shots=1)
        assert solver.auxiliar_qbits_number == m
        assert solver.epsilon <= epsilon + 1e-15
        assert any("auxiliar_qbits_number = %d" % m in str(w.message) for w in caught)


def test_extra_qubits():
    assert extra_qubits(0.01, None) == 6
    assert extra_qubits(0.2, None) == 2
    assert extra_qubits(1e-3, "cosine") == 3
    assert extra_qubits(1e-3, "sin") == 3
    assert extra_qubits(1e-7, "kaiser") == 4
    assert extra_qubits(0.9, "kaiser") == 0
    assert raises(lambda: extra_qubits(0.0, None))
    assert raises(lambda: extra_qubits(0.1, polypus.Circuit(2)))


def test_configuration_errors():
    oracle, target, index, _ = problem()
    bad = [
        dict(auxiliar_qbits_number=4, epsilon=0.1),
        dict(),
        dict(auxiliar_qbits_number=4, shots=0),
        dict(auxiliar_qbits_number=4, shots=2.5),
        dict(auxiliar_qbits_number=0),
        dict(auxiliar_qbits_number=4, estimator="foo"),
        dict(auxiliar_qbits_number=4, window="kaiser"),
        dict(auxiliar_qbits_number=4, window="hann"),
        dict(auxiliar_qbits_number=2, window=polypus.Circuit(2).h(0).h(1),
             last_control_change=False, alpha=0.1),
        dict(auxiliar_qbits_number=3, window=polypus.Circuit(2).h(0).h(1),
             last_control_change=False),
    ]
    for kwargs in bad:
        assert raises(lambda: make(oracle, target, index, **kwargs)), kwargs


def test_alpha_warnings():
    oracle, target, index, _ = problem()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = CQPEAE(oracle, target, index, auxiliar_qbits_number=4,
                        window="kaiser", kaiser_alpha=25, alpha=1e-4)
    messages = " ".join(str(w.message) for w in caught)
    assert solver.extra_qbits_number == 3
    assert "3 extra auxiliary qubits" in messages and "kaiser_alpha" in messages
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = CQPEAE(oracle, target, index, auxiliar_qbits_number=4)
    assert solver.extra_qbits_number == 0
    assert "success probability" in str(caught[-1].message)


# ---------------------------------------------------------------------------
# Probabilidad de éxito en el peor caso
# ---------------------------------------------------------------------------


def test_worst_case_success_probability():
    oracle, target, index, _ = problem()
    hadamard = make(oracle, target, index, auxiliar_qbits_number=8)
    assert abs(hadamard.success_probability - 8 / np.pi**2) < 2e-3
    cosine = make(oracle, target, index, auxiliar_qbits_number=8, window="cos")
    assert abs(cosine.success_probability - 0.908) < 2e-3
    sine = make(oracle, target, index, auxiliar_qbits_number=8, window="sin")
    assert abs(sine.success_probability - cosine.success_probability) < 1e-6
    # Una ventana uniforme pasada como circuito da lo mismo que Hadamard
    uniform = polypus.Circuit(8)
    for q in range(8):
        uniform.h(q)
    custom = make(oracle, target, index, auxiliar_qbits_number=8,
                  window=uniform, last_control_change=False)
    assert abs(custom.success_probability - hadamard.success_probability) < 1e-9
    # Con qubits extra (Hadamard, m=5, p=5) el fallo baja (paper: 10^-2.2)
    state = np.ones(2**10) / 2**5
    fail = 1 - worst_case_success_probability(state, False, 5)
    assert abs(np.log10(fail) + 2.2) < 0.05


def test_measured_success_rate():
    """La fracción de medidas con |a_i - a| <= epsilon respeta el peor caso."""
    m = 4
    lam = 7.5 / 2**m  # justo entre dos puntos de la rejilla: el peor caso
    a = np.cos(np.pi * lam) ** 2
    oracle, target, index = ry_oracle(a)
    solver = make(oracle, target, index, auxiliar_qbits_number=m, shots=4000,
                  run_kwargs={"seed": 7})
    solver.run()
    res = solver.final_results
    good = res["Probability"][np.abs(res["a"] - a) <= solver.epsilon + 1e-12].sum()
    # Binomial con n=4000: std ~ 0.006
    assert good > solver.success_probability - 0.03


# ---------------------------------------------------------------------------
# Estimadores e intervalo
# ---------------------------------------------------------------------------


def test_ae_estimators():
    # lambda = 0.25 y 0.75 son la misma a (0.5); 0.125 -> a = cos^2(pi/8)
    pdf = pd.DataFrame({"lambda": [0.125, 0.25, 0.75, 0.375],
                        "Probability": [0.3, 0.2, 0.2, 0.3]})
    est = ae_estimators(pdf)
    assert np.isclose(est["mode"], 0.5)
    assert np.isclose(est["median"], 0.5)
    a_vals = np.cos(np.pi * np.array([0.125, 0.25, 0.25, 0.375])) ** 2
    assert np.isclose(est["mean"], a_vals @ [0.3, 0.2, 0.2, 0.3])
    # Conteos (no normalizados): mismo resultado
    pdf2 = pdf.assign(Probability=pdf["Probability"] * 10)
    assert ae_estimators(pdf2) == est
    # Un estado que sale 90 veces y otro 10: moda y mediana = el de 90
    pdf3 = pd.DataFrame({"lambda": [0.1, 0.3], "Probability": [10, 90]})
    est3 = ae_estimators(pdf3)
    a3 = np.cos(np.pi * 0.3) ** 2
    assert np.isclose(est3["mode"], a3) and np.isclose(est3["median"], a3)


def test_estimator_choice_and_interval():
    oracle, target, index, a = problem()
    values = {}
    for name in ["mode", "median", "mean"]:
        solver = make(oracle, target, index, auxiliar_qbits_number=5, shots=50,
                      estimator=name, run_kwargs={"seed": 3})
        solver.run()
        values[name] = solver.ae
        assert solver.ae == getattr(solver, "ae_" + name)
        assert 0 <= solver.ae_l <= solver.ae <= solver.ae_u <= 1
        assert solver.ae_u - solver.ae_l <= 2 * solver.epsilon + 1e-12
        assert np.isclose(np.cos(solver.theta) ** 2, solver.ae)
        if name != "mean":
            assert solver.ae_l <= a <= solver.ae_u
    # Mismo seed: las tres ejecuciones miden lo mismo
    assert values["mode"] == solver.ae_mode and values["median"] == solver.ae_median


# ---------------------------------------------------------------------------
# Coste, seed y reejecución
# ---------------------------------------------------------------------------


def test_oracle_calls_and_depth():
    oracle, target, index, _ = problem()
    solver = make(oracle, target, index, auxiliar_qbits_number=3, alpha=0.2, shots=7)
    solver.run()
    n_aux = 3 + 2
    assert solver.max_oracle_depth == 2 * (2**n_aux - 1) + 1
    assert solver.oracle_calls == 7 * solver.max_oracle_depth
    assert solver.circuit_statistics["CQPEAE"]["n_shots"] == 7
    assert solver.circuit_statistics["CQPEAE"]["nbqbits"] == 3 + n_aux


def test_change_auxiliar_qbits_number():
    """Cambiar m tras crear el objeto recalcula epsilon, p y el éxito."""
    oracle, target, index, a = problem()
    solver = make(oracle, target, index, auxiliar_qbits_number=4, shots=20,
                  run_kwargs={"seed": 5})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.auxiliar_qbits_number = 8
    assert "8 auxiliary qubits" in str(caught[-1].message)
    assert solver.epsilon == np.pi / 2**8
    assert abs(solver.success_probability - 8 / np.pi**2) < 2e-3
    solver.run()
    assert solver.max_oracle_depth == 2 * (2**8 - 1) + 1
    assert abs(solver.ae - a) <= solver.epsilon
    assert raises(lambda: setattr(solver, "auxiliar_qbits_number", 0))


def test_seed_and_rerun():
    oracle, target, index, _ = problem()
    kwargs = dict(auxiliar_qbits_number=4, shots=20, run_kwargs={"seed": 11})
    first = make(oracle, target, index, **kwargs)
    first.run()
    second = make(oracle, target, index, **kwargs)
    second.run()
    assert first.final_results.equals(second.final_results)
    first.run()
    assert len(first.quantum_times) == 1
    assert first.final_results.equals(second.final_results)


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
