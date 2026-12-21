"""
Tests de ``polypus_qquantlib.AE.iterative_quantum_ae`` (IQAE) y
``polypus_qquantlib.AE.modified_iterative_quantum_ae`` (mIQAE).

Incluye el test del original de QQuantLib (``test_iqae``), su equivalente
para mIQAE y comprobaciones de:

* las probabilidades de los circuitos :math:`\\mathcal{G}^k\\mathcal{A}`;
* ``find_next_k``, ``invert_sector`` y ``confidence_intervals``;
* la cobertura de las cotas (con un simulador binomial, sin circuitos);
* los avisos cuando no se alcanza la precisión;
* la reproducibilidad con ``seed`` y que ``run`` no arrastre datos.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_iterative_quantum_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_iterative_quantum_ae.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

from polypus_qquantlib.AE.iterative_quantum_ae import IQAE  # noqa: E402
from polypus_qquantlib.AE.modified_iterative_quantum_ae import mIQAE  # noqa: E402
from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402

CLASSES = [(IQAE, "iqae"), (mIQAE, "miqae")]


# ---------------------------------------------------------------------------
# Datos (igual que en el test original de QQuantLib)
# ---------------------------------------------------------------------------


def problem():
    """Oráculo, target, index y probabilidad real del test original."""
    n = 3
    x = np.arange(2**n)
    p = x / np.sum(x)
    oracle = load_probability(p)
    target = [0, 0, 1]
    index = [0, 1, 2]
    return oracle, target, index, p[bitfield_to_int(target)]


def binomial_solver(cls, theta, rng):
    """Instancia de ``cls`` cuyo ``run_step`` muestrea sin circuitos.

    La probabilidad de medir el objetivo tras ``k`` Grover es
    :math:`\\sin^2((2k+1)\\theta)`.
    """
    oracle, target, index, _ = problem()
    obj = cls(oracle, target, index)

    def run_step(k, shots, seed=None):
        p_k = np.sin((2 * k + 1) * theta) ** 2
        return int(rng.binomial(shots, p_k)), obj.quantum_step(0)

    obj.run_step = run_step
    return obj


# ---------------------------------------------------------------------------
# Tests del original
# ---------------------------------------------------------------------------


def test_iqae():
    oracle, target, index, a = problem()
    iqae = IQAE(
        oracle, target, index, epsilon=0.01, shots=100, alpha=0.05,
        run_kwargs={"seed": 1234},
    )
    iqae.run()
    assert (a > iqae.ae_l) and (a <= iqae.ae_u)


def test_miqae():
    oracle, target, index, a = problem()
    miqae = mIQAE(
        oracle, target, index, epsilon=0.01, shots=100, alpha=0.05,
        run_kwargs={"seed": 1234},
    )
    miqae.run()
    assert (a > miqae.ae_l) and (a <= miqae.ae_u)


# ---------------------------------------------------------------------------
# Circuitos
# ---------------------------------------------------------------------------


def test_quantum_step_probabilities():
    """La probabilidad de ``target`` en G^k A|0> es sin^2((2k+1)theta)."""
    oracle, target, index, a = problem()
    theta = np.arcsin(np.sqrt(a))
    for cls, _ in CLASSES:
        obj = cls(oracle, target, index)
        for k in range(6):
            state = np.asarray(polypus.statevector(obj.quantum_step(k)))
            prob = np.abs(state[bitfield_to_int(target)]) ** 2
            assert np.isclose(prob, np.sin((2 * k + 1) * theta) ** 2, atol=1e-12)


def test_run_step_seed():
    """Con la misma semilla, el mismo resultado; los aciertos son enteros."""
    oracle, target, index, _ = problem()
    for cls, _ in CLASSES:
        obj = cls(oracle, target, index)
        h_1, _ = obj.run_step(2, 500, seed=11)
        h_2, _ = obj.run_step(2, 500, seed=11)
        assert h_1 == h_2
        assert isinstance(h_1, int) and 0 <= h_1 <= 500


def test_invalid_parameters():
    oracle, target, index, _ = problem()
    for cls, meth in CLASSES:
        for bad in ({"shots": 0}, {"epsilon": 0.0}, {"alpha": 1.0}):
            try:
                cls(oracle, target, index, **bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{cls.__name__} aceptó {bad}")
        obj = cls(oracle, target, index)
        try:
            obj.run_step(0, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("run_step aceptó shots=0")


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------


def test_iqae_find_next_k():
    """El K devuelto deja K*theta_l y K*theta_u en el semiplano indicado."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        k = int(rng.integers(0, 20))
        theta_l = rng.uniform(0, np.pi / 2)
        theta_u = min(theta_l + rng.uniform(1e-4, 0.1), np.pi / 2)
        k_next, flag = IQAE.find_next_k(k, theta_l, theta_u, True)
        if k_next == k:
            continue
        big_k = 4 * k_next + 2
        assert big_k >= 2 * (4 * k + 2)
        low = np.mod(big_k * theta_l, 2 * np.pi)
        upp = np.mod(big_k * theta_u, 2 * np.pi)
        # Tolerancia: con theta_u = pi/2, K*theta_u = (2k+1)*pi exactamente
        tol = 1e-9
        if flag:
            assert low <= np.pi + tol and upp <= np.pi + tol
        else:
            assert low >= np.pi - tol and upp >= np.pi - tol


def test_iqae_find_next_k_ratio_inclusive():
    """K = ratio * K_i se acepta (>=, como el paper y Qiskit).

    Con ratio=2 nunca ocurre (2 * (4k+2) no es de la forma 4k+2); con
    ratio=3 y k=0, 3 * K_i = 6 = 4*1+2. En [0.05, 0.05 + pi/7] el único
    candidato es K=6 y deja 6*theta en [0, pi]: con >= se acepta (k=1); con
    > se devolvería k=0.
    """
    theta_l, theta_u = 0.05, 0.05 + np.pi / 7
    k_next, flag = IQAE.find_next_k(0, theta_l, theta_u, True, ratio=3)
    assert (k_next, flag) == (1, True)


def test_iqae_invert_sector():
    for a_min, a_max in [(0.1, 0.3), (0.0, 0.2), (0.7, 1.0)]:
        for flag in (True, False):
            t_min, t_max = IQAE.invert_sector(a_min, a_max, flag)
            assert t_min <= t_max
            lo, hi = (0, np.pi) if flag else (np.pi, 2 * np.pi)
            assert lo - 1e-12 <= t_min and t_max <= hi + 1e-12
            values = sorted((1 - np.cos([t_min, t_max])) / 2)
            assert np.allclose(values, [a_min, a_max])


def test_miqae_find_next_k():
    """El K devuelto deja K*theta_l y K*theta_u en el mismo cuadrante."""
    rng = np.random.default_rng(1)
    for _ in range(2000):
        k = int(rng.integers(0, 20))
        theta_l = rng.uniform(0, np.pi / 2)
        theta_u = min(theta_l + rng.uniform(1e-4, 0.1), np.pi / 2)
        k_next = mIQAE.find_next_k(k, theta_l, theta_u)
        if k_next == k:
            continue
        big_k = 2 * k_next + 1
        assert big_k >= 3 * (2 * k + 1)
        q_l = np.floor(big_k * theta_l / (np.pi / 2))
        q_u = np.ceil(big_k * theta_u / (np.pi / 2))
        assert q_l == q_u - 1


def test_miqae_confidence_intervals():
    for ri in range(4):
        g_min, g_max = mIQAE.confidence_intervals(0.2, 0.6, ri)
        assert 0 <= g_min <= g_max <= np.pi / 2
        theta = (np.pi / 2 * ri + np.array([g_min, g_max]))
        assert np.allclose(sorted(np.sin(theta) ** 2), [0.2, 0.6])


def test_compute_info():
    info = IQAE.compute_info(epsilon=0.01, shots=100, alpha=0.05)
    expected = np.arcsin(
        (2 / 100 * np.log(2 * info["big_t"] / 0.05)) ** 0.25
    )
    assert np.isclose(info["big_l"], expected)
    info_m = mIQAE.compute_info(epsilon=0.01, shots=100, alpha=0.05)
    assert info_m["bigk_max"] == int(np.pi / 0.04)


# ---------------------------------------------------------------------------
# Cotas
# ---------------------------------------------------------------------------


def test_bounds_coverage():
    """Con probabilidad >= 1 - alpha el intervalo contiene el valor real."""
    rng = np.random.default_rng(2024)
    alpha = 0.05
    thetas = np.linspace(0.02, np.pi / 2 - 0.02, 8)
    for cls, meth in CLASSES:
        fails = 0
        total = 0
        for theta in thetas:
            a = np.sin(theta) ** 2
            for _ in range(40):
                obj = binomial_solver(cls, theta, rng)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    a_l, a_u = getattr(obj, meth)(
                        epsilon=1e-3, shots=100, alpha=alpha
                    )
                total += 1
                fails += not (a_l - 1e-15 <= a <= a_u + 1e-15)
        assert fails <= alpha * total, f"{cls.__name__}: {fails}/{total}"


def test_warning_iff_no_precision():
    """Avisa si y solo si el intervalo final es más ancho que 2*epsilon."""
    rng = np.random.default_rng(5)
    epsilon = 1e-3
    seen = {cls.__name__: 0 for cls, _ in CLASSES}
    for cls, meth in CLASSES:
        for theta in np.linspace(0.02, np.pi / 2 - 0.02, 40):
            obj = binomial_solver(cls, theta, rng)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                a_l, a_u = getattr(obj, meth)(epsilon=epsilon, shots=100, alpha=0.05)
            warned = any(issubclass(w.category, RuntimeWarning) for w in caught)
            width = np.arcsin(np.sqrt(a_u)) - np.arcsin(np.sqrt(a_l))
            assert warned == (width > 2 * epsilon + 1e-12)
            seen[cls.__name__] += warned
    # El defecto conocido de IQAE aparece en este barrido
    assert seen["IQAE"] > 0


def test_miqae_accumulates_round():
    """La estimación de la ronda usa todas sus tandas, no solo la última.

    Ronda k=0 con tandas de 100 shots: 0 aciertos y luego 100. El intervalo
    tras la segunda tanda debe estar centrado en a = 100/200 = 0.5 con la
    anchura de n = 200 (con solo la última tanda estaría centrado en 1).
    """
    epsilon, alpha, shots = 0.01, 0.05, 100
    oracle, target, index, _ = problem()
    obj = mIQAE(oracle, target, index)
    hits = iter([0, 100])

    def run_step(k, shots_, seed=None):
        return next(hits), obj.quantum_step(0)

    seen = []

    class Stop(Exception):
        pass

    def find_next_k(k, theta_l, theta_u):
        seen.append((theta_l, theta_u))
        if len(seen) == 2:
            raise Stop
        return k

    obj.run_step = run_step
    obj.find_next_k = find_next_k
    try:
        obj.miqae(epsilon=epsilon, shots=shots, alpha=alpha)
    except Stop:
        pass
    alpha_0 = 2 * alpha * 1 / (3 * np.pi / (4 * epsilon))
    eps_a = mIQAE.chebysev_bound(200, alpha_0)
    assert eps_a < 0.5
    expected = (
        np.arcsin(np.sqrt(0.5 - eps_a)),
        np.arcsin(np.sqrt(0.5 + eps_a)),
    )
    assert np.allclose(seen[1], expected)
    assert obj.schedule[0] == 200


def test_run_twice_same_result():
    """Dos run() con la misma semilla dan lo mismo: no se arrastran datos."""
    oracle, target, index, _ = problem()
    for cls, _ in CLASSES:
        obj = cls(
            oracle, target, index, epsilon=0.01, shots=100,
            run_kwargs={"seed": 99},
        )
        first = (obj.run(), dict(obj.schedule), obj.oracle_calls)
        n_times = len(obj.quantum_times)
        second = (obj.run(), dict(obj.schedule), obj.oracle_calls)
        assert first == second
        assert len(obj.quantum_times) == n_times
        assert obj.oracle_calls == sum(
            s * (2 * k + 1) for k, s in obj.schedule.items()
        )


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
