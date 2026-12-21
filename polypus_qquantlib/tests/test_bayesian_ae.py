"""
Tests de ``polypus_qquantlib.AE.bayesian_ae`` (BAYESQAE).

Incluye una versión del test del original de QQuantLib (``test_bayesqae``) y
comprobaciones de:

* las probabilidades de los circuitos :math:`\\mathcal{G}^m\\mathcal{A}`;
* las correcciones respecto al original: kernel de Metropolis (deja
  invariante el posterior), reflexión a :math:`[0, \\pi/2]` (Liu-West),
  ``confidence_intervals`` (colas iguales) y log-verosimilitudes;
* las medidas: cada circuito se mide con ``warm_shots``/``bayes_shots`` y
  no se admite ``shots``;
* la cobertura del intervalo en modo ``fake``;
* ``max_iterations``, avisos, ``prior``, semilla y validación de parámetros.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_bayesian_ae.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_bayesian_ae.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from polypus_qquantlib.AE import bayesian_ae as bae  # noqa: E402
from polypus_qquantlib.AE.bayesian_ae import BAYESQAE  # noqa: E402
from polypus_qquantlib.AE.mlae_utils import likelihood  # noqa: E402
from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402

QUIET = {"print_info": None}


# ---------------------------------------------------------------------------
# Datos (igual que en el notebook del original)
# ---------------------------------------------------------------------------


def problem():
    """Oráculo, target, index y probabilidad real del notebook original."""
    n = 3
    x = np.arange(2**n)
    p = x / np.sum(x)
    oracle = load_probability(p)
    target = [0, 0, 1]
    index = [0, 1, 2]
    return oracle, target, index, p[bitfield_to_int(target)]


def fake_solver(a, **kwargs):
    """BAYESQAE en modo ``fake`` con probabilidad real ``a``."""
    oracle, target, index, _ = problem()
    conf = dict(fake=True, theta_good=np.arcsin(np.sqrt(a)), **QUIET)
    conf.update(kwargs)
    return BAYESQAE(oracle, target, index, **conf)


def exact_posterior(m_k, n_k, h_k, size=200001):
    """Malla de :math:`\\theta` y posterior exacto (prior uniforme en θ)."""
    grid = np.linspace(0, np.pi / 2, size)
    post = np.ones(size)
    for m, n, h in zip(m_k, n_k, h_k):
        post = post * likelihood(grid, m, n, h)
    return grid, post / post.sum()


# ---------------------------------------------------------------------------
# Test del original y circuitos
# ---------------------------------------------------------------------------


def test_bayesqae():
    """Configuración del notebook del original, con circuitos reales."""
    oracle, target, index, a = problem()
    obj = BAYESQAE(
        oracle, target, index, epsilon=1.0e-3, alpha=0.05, max_iterations=200,
        particles=1000, kernel="LW", seed=1234, **QUIET,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ae = obj.run()
    assert obj.ae_l <= a <= obj.ae_u
    assert obj.ae_u - obj.ae_l <= 2 * 1.0e-3
    assert abs(ae - a) < 1.0e-3
    # Contabilidad
    assert obj.oracle_calls == sum(
        n * (2 * m + 1) for m, n in zip(obj.control_list, obj.shots_list)
    )
    assert obj.schedule_pdf.shape == (len(obj.control_list), 3)
    assert set(obj.circuit_statistics) == set(obj.control_list)
    assert len(obj.quantum_times) == len(obj.control_list)


def test_quantum_probabilities():
    """La frecuencia de :math:`G^mA|0>` es :math:`\\sin^2((2m+1)\\theta)` (5 sigmas)."""
    oracle, target, index, a = problem()
    obj = BAYESQAE(oracle, target, index)
    theta = np.arcsin(np.sqrt(a))
    n_k = 10**5
    for m in range(8):
        h_m, _ = obj.quantum_measure_step(m, n_k, seed=200 + m)
        p_m = np.sin((2 * m + 1) * theta) ** 2
        assert isinstance(h_m, int) and 0 <= h_m <= n_k
        assert abs(h_m / n_k - p_m) <= 5 * np.sqrt(p_m * (1 - p_m) / n_k) + 1e-9
    # Sin modo exacto
    for bad in (0, -1, 1.5):
        for step in (lambda n: obj.quantum_measure_step(1, n),
                     lambda n: obj.fake_quantum_measure_step(1, n, theta)):
            try:
                step(bad)
            except ValueError:
                continue
            raise AssertionError(f"n_k={bad} debería fallar")


# ---------------------------------------------------------------------------
# Funciones del SMC
# ---------------------------------------------------------------------------


def test_fold_first_quadrant():
    """La reflexión deja θ en [0, π/2] y conserva sin²."""
    theta = np.linspace(-10, 10, 10001)
    folded = bae.fold_first_quadrant(theta)
    assert folded.min() >= 0 and folded.max() <= np.pi / 2
    assert np.allclose(np.sin(folded) ** 2, np.sin(theta) ** 2)
    inside = np.linspace(0, np.pi / 2, 101)
    assert np.allclose(bae.fold_first_quadrant(inside), inside)


def test_metropolis_preserves_posterior():
    """El kernel corregido deja invariante el posterior (el original lo estrechaba)."""
    m_k, n_k, h_k = [0], [10], [3]
    grid, post = exact_posterior(m_k, n_k, h_k)
    std = np.sqrt((grid - grid @ post) ** 2 @ post)
    rng = np.random.default_rng(0)
    theta = rng.choice(grid, p=post, size=20000)
    for _ in range(30):
        theta = bae.Metropolis_kernel(theta, m_k, n_k, h_k, rng=rng)
    assert theta.min() >= 0 and theta.max() <= np.pi / 2
    assert abs(theta.std() / std - 1) < 0.03
    cdf = np.cumsum(post)
    for q in (0.025, 0.5, 0.975):
        assert abs(np.quantile(theta, q) - grid[np.searchsorted(cdf, q)]) < 0.01


def test_lw_kernel_in_domain():
    """Liu-West con partículas cerca de 0 no se sale de [0, π/2]."""
    grid, post = exact_posterior([0], [10], [0])
    rng = np.random.default_rng(1)
    theta = rng.choice(grid, p=post, size=5000)
    new = bae.LW_kernel(theta, rng=rng)
    assert new.min() >= 0 and new.max() <= np.pi / 2
    weights = np.ones(len(new)) / len(new)
    t_l, t_u = bae.confidence_intervals(new, weights, 0.05)
    assert np.sin(t_l) ** 2 <= np.sin(t_u) ** 2


def test_confidence_intervals():
    """Colas iguales con pesos iguales o distintos, y partícula dominante."""
    rng = np.random.default_rng(2)
    theta = rng.uniform(0, np.pi / 2, 1000)
    # Pesos iguales: cuantiles empíricos
    uniform = np.ones(1000) / 1000
    t_l, t_u = bae.confidence_intervals(theta, uniform, 0.1)
    assert np.mean(theta < t_l) <= 0.05 and np.mean(theta > t_u) <= 0.05
    assert np.mean((theta >= t_l) & (theta <= t_u)) <= 0.9 + 2e-3
    # Pesos distintos: igual que repetir partículas
    counts = rng.integers(1, 5, 1000)
    weights = counts / counts.sum()
    repeated = np.repeat(theta, counts)
    equal = np.ones(len(repeated)) / len(repeated)
    assert np.allclose(
        bae.confidence_intervals(theta, weights, 0.1),
        bae.confidence_intervals(repeated, equal, 0.1),
    )
    # Partícula dominante (el original lanzaba ValueError)
    dominant = np.full(1000, 0.01 / 999)
    dominant[17] = 0.99
    assert bae.confidence_intervals(theta, dominant, 0.05) == (theta[17], theta[17])


def test_posterior_weights_no_underflow():
    """Con muchas medidas la verosimilitud desborda, pero los pesos no son NaN."""
    rng = np.random.default_rng(3)
    theta = rng.uniform(0, np.pi / 2, 1000)
    weights = np.ones(1000) / 1000
    assert np.all(likelihood(theta, 5, 20000, 7000) == 0.0)
    post = bae.posterior_weights(theta, weights, 5, 20000, 7000)
    assert np.all(np.isfinite(post)) and np.isclose(post.sum(), 1.0)
    # La utilidad también es finita
    value = bae.average_expectation(
        theta, weights, 3, 200, utility_function=bae.variance_function
    )
    assert np.isfinite(value) and value >= 0


# ---------------------------------------------------------------------------
# Algoritmo
# ---------------------------------------------------------------------------


def test_algorithm_shots():
    """Se mide con ``warm_shots`` y ``bayes_shots``; ``shots`` no se admite."""
    # Modo fake
    obj = fake_solver(0.3, warm_shots=50, bayes_shots=7, max_iterations=5,
                      epsilon=1e-9, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        obj.run()
    assert obj.shots_list == [50] + [7] * 5
    for n, h in zip(obj.shots_list, obj.outcome_list):
        assert isinstance(h, int) and 0 <= h <= n
    assert obj.circuit_statistics == {}  # fake: no se construyen circuitos
    # Circuitos reales: el calentamiento se mide de verdad con warm_shots
    # (a = 1/28: con 200 medidas sale ~7, no 0 ni 200 como pasaría con 1
    # medida escalada).
    oracle, target, index, _ = problem()
    obj = BAYESQAE(oracle, target, index, warm_shots=200, bayes_shots=30,
                   max_iterations=3, epsilon=1e-9, seed=8, **QUIET)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        obj.run()
    assert obj.shots_list == [200] + [30] * 3
    assert 0 < obj.outcome_list[0] < 200
    assert obj.schedule[0] >= 200
    # shots no existe: ni en el constructor ni al ejecutar
    for value in (0, 1, 100):
        try:
            BAYESQAE(oracle, target, index, shots=value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"shots={value} debería fallar")
    try:
        obj.bayesqae(shots=1)
    except ValueError:
        pass
    else:
        raise AssertionError("bayesqae(shots=1) debería fallar")


def test_max_iterations_and_warning():
    """Exactamente ``max_iterations`` iteraciones y aviso si no hay precisión."""
    obj = fake_solver(0.2, max_iterations=4, epsilon=1e-6, seed=5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj.run()
    assert len(obj.control_list) == 1 + 4
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert list(obj.pdf_theta.columns[:2]) == ["prior", "WarmPosterior"]
    assert obj.pdf_theta.columns[-1] == "final_posterior"


def test_coverage_fake():
    """El intervalo contiene el valor real en la mayoría de las ejecuciones.

    El intervalo es creíble (bayesiano), no tiene cobertura frecuentista
    garantizada; con el original y su kernel de Metropolis, a=0.4 daba un 72%.
    Configuración por defecto: ``warm_shots = bayes_shots = 1``.
    """
    alpha = 0.05
    for kernel in ("Metro", "LW"):
        for a in (0.001, 0.4, 0.995):
            hits = 0
            runs = 40
            for seed in range(runs):
                obj = fake_solver(a, kernel=kernel, epsilon=1e-3, alpha=alpha,
                                  max_iterations=200, seed=seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    obj.run()
                assert obj.ae_l <= obj.ae_u
                hits += obj.ae_l <= a <= obj.ae_u
            assert hits >= 34, (kernel, a, hits)


def test_prior():
    """``prior="a"`` es uniforme en a; ``prior="theta"`` uniforme en θ."""
    for prior, transform in (("theta", lambda t: t / (np.pi / 2)),
                             ("a", lambda t: np.sin(t) ** 2)):
        obj = fake_solver(0.3, prior=prior, particles=20000, max_iterations=0, seed=6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            obj.run()
        values = np.sort(transform(obj.pdf_theta["prior"].to_numpy()))
        ks = np.max(np.abs(values - (np.arange(1, 20001) / 20000)))
        assert ks < 0.015, (prior, ks)


def test_seed_and_run_twice():
    """Misma semilla, mismo resultado; dos ``run`` no arrastran datos."""
    oracle, target, index, _ = problem()
    obj = BAYESQAE(oracle, target, index, epsilon=1e-2, warm_shots=10,
                   seed=99, **QUIET)
    first = (obj.run(), list(obj.control_list), list(obj.outcome_list), obj.oracle_calls)
    n_times = len(obj.quantum_times)
    second = (obj.run(), list(obj.control_list), list(obj.outcome_list), obj.oracle_calls)
    assert first == second
    assert len(obj.quantum_times) == n_times
    other = BAYESQAE(oracle, target, index, epsilon=1e-2, warm_shots=10,
                     seed=99, **QUIET)
    assert other.run() == first[0]


def test_parameter_errors():
    """Parámetros inválidos dan ValueError."""
    oracle, target, index, _ = problem()
    bad = [
        {"kernel": "otro"}, {"prior": "uniforme"}, {"shots": 1},
        {"bayes_shots": 0}, {"warm_shots": 0}, {"alpha": 1.5}, {"epsilon": 0},
        {"fake": True},  # sin theta_good
    ]
    for kwargs in bad:
        try:
            BAYESQAE(oracle, target, index, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"No se rechazó {kwargs}")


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
