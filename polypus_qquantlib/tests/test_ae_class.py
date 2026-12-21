"""
Tests de ``polypus_qquantlib.AE.ae_class`` (clase general AE).

Comprueba:

* que, con un único diccionario compartido, cada ``ae_type`` da exactamente lo
  mismo que la clase del algoritmo usada directamente (misma semilla);
* el convenio de ``ae_pdf`` del original: probabilidad en general, amplitud
  con signo en la familia RQAE (sin conversiones);
* el caso CQPEAE con ``auxiliar_qbits_number`` y ``epsilon`` a la vez (manda
  ``epsilon``) y ``alpha``; ``shots`` se quita para BAYESQAE;
* los errores (IQPEAE no portado, ``ae_type`` desconocido o ``None``,
  ``oracle``/``target``/``index`` ausentes);
* que cambiar ``ae_type`` vacía todos los resultados.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_ae_class.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_ae_class.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

from polypus_qquantlib.AE.ae_class import AE, AE_CLASSES  # noqa: E402
from polypus_qquantlib.DL.data_loading import load_probability  # noqa: E402
from polypus_qquantlib.utils.utils import bitfield_to_int  # noqa: E402

SHARED = {
    "run_kwargs": {"seed": 7},
    # MCAE, IQAE, mIQAE, CQPEAE, sRQAE
    "shots": 100,
    # MLAE
    "schedule": [list(range(6)), [100] * 6],
    "delta": 1.0e-6,
    "ns": 1000,
    # CQPEAE
    "auxiliar_qbits_number": 5,
    # IQAE, RQAE..., CQPEAE (manda sobre auxiliar_qbits_number)
    "epsilon": 0.2,
    "alpha": 0.05,
    # RQAE family
    "gamma": 0.05,
    "q": 2,
    "erqae_schedule": {"type": "exp_const", "ratio_slope_k": 3.5,
                       "ratio_slope_gamma": None},
    # BAYESQAE
    "max_iterations": 20,
    "print_info": None,
    "seed": 7,
}


def problem():
    n = 3
    x = np.arange(2**n)
    p = x / np.sum(x)
    oracle = load_probability(p)
    target = [0, 0, 1]
    index = [0, 1, 2]
    return oracle, target, index, p[bitfield_to_int(target)]


def run_quiet(obj):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return obj.run()


# ---------------------------------------------------------------------------
def test_all_types_match_direct():
    oracle, target, index, a = problem()
    for ae_type, cls in AE_CLASSES.items():
        ae_object = AE(oracle, target, index, ae_type=ae_type, **SHARED)
        run_quiet(ae_object)
        kwargs = dict(SHARED)
        if ae_type == "CQPEAE":
            kwargs.pop("auxiliar_qbits_number")
        if ae_type in ("BAYESQAE", "MCAE"):
            kwargs.pop("shots")
        direct = cls(oracle, target=target, index=index, **kwargs)
        run_quiet(direct)
        row = ae_object.ae_pdf.iloc[0]
        assert list(ae_object.ae_pdf.columns) == ["ae", "ae_l", "ae_u"]
        assert np.isclose(row["ae"], direct.ae), ae_type
        assert np.isclose(row["ae_l"], direct.ae_l), ae_type
        assert np.isclose(row["ae_u"], direct.ae_u), ae_type
        assert ae_object.oracle_calls == direct.oracle_calls, ae_type
        assert ae_object.max_oracle_depth == direct.max_oracle_depth, ae_type
        assert ae_object.schedule_pdf.equals(direct.schedule_pdf), ae_type
        assert ae_object.quantum_times is ae_object.solver_ae.quantum_times
        assert ae_object.run_time == ae_object.solver_ae.run_time
        # Resultado razonable: probabilidad, o amplitud en la familia RQAE
        value = row["ae"] ** 2 if "RQAE" in ae_type else row["ae"]
        assert abs(value - a) < 0.25, ae_type


def test_ae_pdf_convention():
    """Familia RQAE: amplitud con signo; el resto: probabilidad (sin conversiones)."""
    theta = 4.0  # amplitud de |0>: cos(theta/2) = cos(2) < 0
    oracle = polypus.Circuit(1).ry(0, theta)
    amplitude = np.cos(theta / 2)
    for ae_type in ("RQAE", "mRQAE", "sRQAE"):
        ae_object = AE(oracle, [0], [0], ae_type=ae_type, epsilon=0.01,
                       run_kwargs={"seed": 3})
        ae_object.run()
        row = ae_object.ae_pdf.iloc[0]
        assert row["ae"] < 0 and row["ae_l"] <= amplitude <= row["ae_u"]
    ae_object = AE(oracle, [0], [0], ae_type="MCAE", shots=2000, run_kwargs={"seed": 3})
    ae_object.run()
    row = ae_object.ae_pdf.iloc[0]
    assert row["ae_l"] <= amplitude**2 <= row["ae_u"]


def test_cqpeae_epsilon_conflict():
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="CQPEAE",
                   auxiliar_qbits_number=3, epsilon=0.2, run_kwargs={"seed": 1})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ae_object.create_ae_solver()
    assert any("auxiliar_qbits_number is ignored" in str(w.message) for w in caught)
    assert ae_object.solver_ae.auxiliar_qbits_number == 4  # ceil(log2(pi/0.2))
    assert ae_object.solver_dict["auxiliar_qbits_number"] == 3  # no cambia
    # Solo auxiliar_qbits_number: lo usa CQPEAE, sin aviso de AE
    ae_object = AE(oracle, target, index, ae_type="CQPEAE", auxiliar_qbits_number=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ae_object.create_ae_solver()
    assert not any("is ignored" in str(w.message) for w in caught)
    assert ae_object.solver_ae.auxiliar_qbits_number == 3


def test_cqpeae_alpha_is_used():
    """alpha llega a CQPEAE: añade qubits auxiliares (como usando CQPEAE directamente)."""
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="CQPEAE", epsilon=0.2, alpha=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ae_object.create_ae_solver()
    assert ae_object.solver_ae.alpha == 0.05
    assert ae_object.solver_ae.extra_qbits_number > 0


def test_bayesqae_shots_removed():
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="BAYESQAE", shots=100,
                   max_iterations=2, print_info=None, seed=1)
    ae_object.create_ae_solver()
    assert ae_object.solver_dict["shots"] == 100  # solver_dict no cambia


def test_errors():
    oracle, target, index, _ = problem()
    for kwargs in ({"target": target, "index": index},
                   {"oracle": oracle, "index": index},
                   {"oracle": oracle, "target": target}):
        try:
            AE(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs.keys()} debería fallar")
    ae_object = AE(oracle, target, index)
    for ae_type, message in ((None, "can not be None"), ("IQPEAE", "not available"),
                             ("XXAE", "IS NOT PROVIDED")):
        ae_object.ae_type = ae_type
        try:
            ae_object.create_ae_solver()
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError(f"ae_type={ae_type} debería fallar")


def test_ae_type_setter_resets():
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="MCAE", shots=100,
                   run_kwargs={"seed": 2})
    ae_object.run()
    assert ae_object.ae_pdf is not None and ae_object.schedule_pdf is not None
    ae_object.ae_type = "IQAE"
    assert ae_object.solver_ae is None
    for name in ("ae_pdf", "oracle_calls", "max_oracle_depth", "schedule_pdf",
                 "quantum_time", "run_time"):
        assert getattr(ae_object, name) is None, name
    assert ae_object.quantum_times == []


def test_solver_dict_is_kwargs():
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="MCAE", **SHARED)
    assert ae_object.solver_dict == SHARED
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ae_object.create_ae_solver()
    # MCAE: epsilon manda sobre shots (ceil(ln(40)/(2·0.2²)) = 47)
    assert ae_object.solver_ae.shots == 47 and ae_object.solver_ae.alpha == 0.05


def test_mcae_epsilon_conflict():
    """MCAE con shots y epsilon: AE usa epsilon, ignora shots y avisa."""
    oracle, target, index, _ = problem()
    ae_object = AE(oracle, target, index, ae_type="MCAE", shots=100,
                   epsilon=0.1, alpha=0.05, run_kwargs={"seed": 1})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ae_object.create_ae_solver()
    assert any("shots is ignored" in str(w.message) for w in caught)
    assert ae_object.solver_ae.shots == 185 and ae_object.solver_ae.epsilon == 0.1
    assert ae_object.solver_dict["shots"] == 100  # no cambia
    # Solo shots o solo epsilon: sin aviso de AE
    for kwargs, shots in (({"shots": 100}, 100), ({"epsilon": 0.1}, 185)):
        ae_object = AE(oracle, target, index, ae_type="MCAE", **kwargs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ae_object.create_ae_solver()
        assert not any("is ignored" in str(w.message) for w in caught)
        assert ae_object.solver_ae.shots == shots
    # Ni shots ni epsilon: error de MCAE
    try:
        AE(oracle, target, index, ae_type="MCAE").create_ae_solver()
    except ValueError:
        pass
    else:
        raise AssertionError("MCAE sin shots ni epsilon debería fallar")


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
