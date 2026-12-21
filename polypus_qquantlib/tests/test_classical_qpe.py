"""
Tests de ``polypus_qquantlib.PE`` (CQPE y ventanas) y de las herramientas
para controlar circuitos (``circuit_tools.controlled`` y
``AA.amplitude_amplification.controlled_grover``).

Incluye los dos tests de CQPE del original de QQuantLib (fase de S y de una T
controlada) adaptados a Polypus. El tercer test del original
(``test_ae_w_qpe_qft``) es de ``CQPEAE`` y se portará con ese módulo.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_classical_qpe.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_classical_qpe.py``.
"""

import sys
from pathlib import Path

import numpy as np
import polypus

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from polypus_qquantlib.AA.amplitude_amplification import (  # noqa: E402
    controlled_grover,
    grover,
)
from polypus_qquantlib.DL.data_loading import (  # noqa: E402
    load_array,
    load_pf,
    load_probability,
)
from polypus_qquantlib.PE.classical_qpe import CQPE  # noqa: E402
from polypus_qquantlib.PE.windows_pe import (  # noqa: E402
    kaiser_array,
    window_selector,
)
from polypus_qquantlib.utils.circuit_tools import (  # noqa: E402
    controlled,
    unitary,
)


def _raises(error, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"no se lanzó {error.__name__}")


def _ry_oracle(a):
    orc = polypus.Circuit(1)
    orc.ry(0, float(2 * np.arcsin(np.sqrt(a))))
    return orc


def _theoretical(phases, weights, m, window):
    """Distribución de k para fases 2*pi*phi_l con pesos |c_l|^2 y ventana w_j."""
    size = 2**m
    j = np.arange(size)
    if window == "cosine":
        w, j = np.cos(np.pi * np.where(j >= size // 2, j - size, j) / size), \
            np.where(j >= size // 2, j - size, j)
    elif window == "sine":
        w = np.sin(np.pi * j / size)
    else:
        w = np.ones(size)
    w = w / np.linalg.norm(w)
    k = np.arange(size)
    prob = np.zeros(size)
    for phi, c2 in zip(phases, weights):
        amp = (w[None, :] * np.exp(2j * np.pi * j[None, :] * (phi - k[:, None] / size))).sum(1)
        prob += c2 * np.abs(amp) ** 2 / size
    return prob


# ---------------------------------------------------------------------------
# Tests del original de QQuantLib
# ---------------------------------------------------------------------------


def test_pe_s_gate():
    """Fase de la puerta S sobre |1>: lambda = 1/4."""
    initial_state = polypus.Circuit(1).x(0)
    unitary_operator = polypus.Circuit(1).p(0, np.pi / 2.0)
    qft_pe = CQPE(initial_state=initial_state, unitary_operator=unitary_operator,
                  auxiliar_qbits_number=2, shots=100, run_kwargs={"seed": 1})
    qft_pe.run()
    phi_meas = qft_pe.result.iloc[qft_pe.result["Probability"].idxmax()]["lambda"]
    assert np.isclose(phi_meas, 0.25)


def test_pe_c_t_gate():
    """Fase de una T controlada sobre |111>: lambda = 1/8."""
    n_qbits = 3
    initial_state = polypus.Circuit(n_qbits)
    for i in range(n_qbits):
        initial_state.x(i)
    unitary_operator = polypus.Circuit(n_qbits).cp(0, 1, np.pi / 4.0)
    qft_pe = CQPE(initial_state=initial_state, unitary_operator=unitary_operator,
                  auxiliar_qbits_number=3, shots=100, run_kwargs={"seed": 2})
    qft_pe.run()
    phi_meas = qft_pe.result.iloc[qft_pe.result["Probability"].idxmax()]["lambda"]
    assert np.isclose(phi_meas, 0.125)


# ---------------------------------------------------------------------------
# controlled y controlled_grover
# ---------------------------------------------------------------------------


def test_controlled_all_gates():
    """controlled(c) = diag(I, U) para cada puerta soportada, con su fase global."""
    rng = np.random.default_rng(0)
    one = {"h": 0, "x": 0, "y": 0, "z": 0, "s": 0, "sdg": 0, "t": 0, "tdg": 0,
           "sx": 0, "sxdg": 0, "id": 0, "rx": 1, "ry": 1, "rz": 1, "p": 1,
           "u1": 1, "u2": 2, "u": 3, "u0": 1}
    two = {"cx": 0, "cy": 0, "cz": 0, "ch": 0, "swap": 0, "cp": 1, "crx": 1,
           "cry": 1, "crz": 1, "cu": 4, "cu1": 1, "cu3": 3, "rzz": 1, "rxx": 1}
    three = {"ccx": 0, "cswap": 0}
    for table, n_q in [(one, 1), (two, 2), (three, 3), ({"c3x": 0}, 4)]:
        for name, n_args in table.items():
            circ = polypus.Circuit(4)
            qubits = [int(q) for q in rng.permutation(4)[:n_q]]
            getattr(circ, name)(*qubits, *rng.uniform(-np.pi, np.pi, n_args))
            u_mat = unitary(circ)
            ref = np.block([[np.eye(16), np.zeros((16, 16))], [np.zeros((16, 16)), u_mat]])
            assert np.allclose(unitary(controlled(circ)), ref, atol=1e-12), name


def test_controlled_errors():
    """c4x no se puede controlar; los parámetros libres y las medidas dan error."""
    _raises(NotImplementedError, controlled, polypus.Circuit(5).c4x(0, 1, 2, 3, 4))
    _raises(ValueError, controlled, polypus.Circuit(1).ry(0, polypus.Param(0)))
    _raises(ValueError, controlled, polypus.Circuit(1).h(0).measure_all())


def test_controlled_grover():
    """controlled_grover = controlled(grover), incluida la fase global."""
    rng = np.random.default_rng(1)
    p_x = rng.random(4)
    p_x /= p_x.sum()
    oracle = load_pf(load_probability(p_x), load_array(np.sqrt(rng.random(4))))
    for target, index in [([0], [2]), ([1], [2]), ([1, 0], [2, 0])]:
        assert np.allclose(
            unitary(controlled_grover(oracle, target, index)),
            unitary(controlled(grover(oracle, target, index))),
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# Ventanas
# ---------------------------------------------------------------------------


def test_windows_states():
    """Las ventanas preparan cos(pi j/M) (j con signo), sin(pi j/M) y Kaiser."""
    for m in (1, 2, 3, 5):
        size = 2**m
        j = np.arange(size)
        signed = np.where(j >= size // 2, j - size, j)
        expected = {
            "cosine": (np.cos(np.pi * signed / size), True),
            "sine": (np.sin(np.pi * j / size), False),
            "kaiser": (np.sqrt(kaiser_array(m, 3)["Prob"].values), True),
        }
        for name, (w, lcc) in expected.items():
            gate, last = window_selector(name, auxiliar_qbits_number=m, kaiser_alpha=3)
            assert last == lcc
            state = np.asarray(polypus.statevector(gate))
            w = w / np.linalg.norm(w)
            assert np.isclose(abs(np.vdot(w, state)), 1.0, atol=1e-10), (name, m)


def test_window_selector_errors():
    _raises(ValueError, window_selector, "cosine")
    _raises(ValueError, window_selector, "kaiser", auxiliar_qbits_number=3)
    _raises(ValueError, window_selector, "hamming", auxiliar_qbits_number=3)


# ---------------------------------------------------------------------------
# CQPE
# ---------------------------------------------------------------------------


def test_cqpe_theoretical_distribution():
    """Con shots=0 la distribución coincide con la fórmula de la QPE con ventana.

    Oráculo RY con a = sin^2(theta): el Grover de QQuantLib tiene fases
    1/2 -+ theta/pi (pesos 1/2 y 1/2).
    """
    for a in (0.3, 0.05):
        oracle = _ry_oracle(a)
        grv = grover(oracle, [1], [0])
        theta = np.arcsin(np.sqrt(a))
        phases = [0.5 - theta / np.pi, 0.5 + theta / np.pi]
        for m in (1, 3, 5):
            for window in (None, "cosine", "sine"):
                cqpe = CQPE(initial_state=oracle, unitary_operator=grv,
                            auxiliar_qbits_number=m, window=window)
                cqpe.run()
                prob = cqpe.result["Probability"].values
                assert np.allclose(cqpe.result["lambda"].values, np.arange(2**m) / 2**m)
                assert np.allclose(prob, _theoretical(phases, [0.5, 0.5], m, window),
                                   atol=1e-10), (a, m, window)


def test_cqpe_controlled_unitary_operator():
    """Con controlled_grover se obtiene la misma distribución, con menos puertas."""
    oracle = load_probability(np.array([0.1, 0.2, 0.3, 0.4]))
    grv = grover(oracle, [0, 1], [0, 1])
    results = []
    for extra in ({}, {"controlled_unitary_operator": controlled_grover(oracle, [0, 1], [0, 1])}):
        cqpe = CQPE(initial_state=oracle, unitary_operator=grv, auxiliar_qbits_number=4,
                    window="kaiser", kaiser_alpha=2, **extra)
        cqpe.run()
        results.append(cqpe.result["Probability"].values)
    assert np.allclose(results[0], results[1], atol=1e-12)


def test_cqpe_custom_window():
    """Una ventana propia exige last_control_change; con el coseno da lo mismo."""
    oracle = _ry_oracle(0.3)
    grv = grover(oracle, [1], [0])
    window, _ = window_selector("cosine", auxiliar_qbits_number=3)
    base = dict(initial_state=oracle, unitary_operator=grv, auxiliar_qbits_number=3)
    _raises(ValueError, CQPE, window=window, **base)
    _raises(ValueError, CQPE, window=polypus.Circuit(2).h(0), last_control_change=True, **base)
    _raises(ValueError, CQPE, window=5, **base)
    custom = CQPE(window=window, last_control_change=True, **base)
    custom.run()
    named = CQPE(window="cosine", **base)
    named.run()
    assert np.allclose(custom.result["Probability"], named.result["Probability"], atol=1e-12)


def test_cqpe_shots():
    """shots: por defecto 0 (exacto); None equivale a 0; negativos y no enteros dan error."""
    oracle = _ry_oracle(0.3)
    grv = grover(oracle, [1], [0])
    base = dict(initial_state=oracle, unitary_operator=grv, auxiliar_qbits_number=3)
    assert CQPE(**base).shots == 0
    assert CQPE(shots=None, **base).shots == 0
    for bad in (-1, 2.5, True):
        _raises(ValueError, CQPE, shots=bad, **base)
    exact = CQPE(**base)
    exact.run()
    sampled = CQPE(shots=20000, run_kwargs={"seed": 3}, **base)
    sampled.run()
    assert "Amplitude" not in sampled.result and "Amplitude" not in exact.result
    assert np.allclose(sampled.result["Probability"], exact.result["Probability"], atol=0.02)
    assert np.isclose(sampled.result["Probability"].sum(), 1.0)


def test_cqpe_complete():
    """Con shots > 0 y complete=False solo aparecen los valores observados."""
    initial_state = polypus.Circuit(1).x(0)
    unitary_operator = polypus.Circuit(1).p(0, np.pi / 2.0)
    base = dict(initial_state=initial_state, unitary_operator=unitary_operator,
                auxiliar_qbits_number=3, shots=50, run_kwargs={"seed": 4})
    short = CQPE(**base)
    short.run()
    full = CQPE(complete=True, **base)
    full.run()
    assert list(short.result["lambda"]) == [0.25]
    assert len(full.result) == 8


def test_cqpe_quantum_times_reset():
    """run() vacía quantum_times al empezar."""
    oracle = _ry_oracle(0.3)
    cqpe = CQPE(initial_state=oracle, unitary_operator=grover(oracle, [1], [0]),
                auxiliar_qbits_number=2)
    cqpe.run()
    cqpe.run()
    assert len(cqpe.quantum_times) == 1


def test_cqpe_input_errors():
    oracle = _ry_oracle(0.3)
    grv = grover(oracle, [1], [0])
    _raises(ValueError, CQPE, unitary_operator=grv, auxiliar_qbits_number=2)
    _raises(ValueError, CQPE, initial_state=oracle, unitary_operator=grv)
    _raises(ValueError, CQPE, initial_state=oracle, unitary_operator=grv,
            auxiliar_qbits_number=0)
    _raises(ValueError, CQPE, initial_state=polypus.Circuit(2), unitary_operator=grv,
            auxiliar_qbits_number=2)
    _raises(ValueError, CQPE, initial_state=oracle, unitary_operator=grv,
            auxiliar_qbits_number=2, controlled_unitary_operator=grv)


def test_cqpe_qubit_layout():
    """Registro en 0..n-1 y auxiliares en n..n+m-1 (se miden los auxiliares).

    Que el último control aplique U^{-2^{m-1}} con la ventana de coseno lo
    comprueba test_cqpe_theoretical_distribution: con U^{+2^{m-1}} la
    distribución sería otra.
    """
    oracle = _ry_oracle(0.3)
    grv = grover(oracle, [1], [0])
    cqpe = CQPE(initial_state=oracle, unitary_operator=grv, auxiliar_qbits_number=2,
                window="cosine")
    cqpe.run()
    assert cqpe.circuit.num_qubits == 3
    assert cqpe.registers == [0] and cqpe.q_aux == [1, 2] and cqpe.meas_qbits == [1, 2]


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
