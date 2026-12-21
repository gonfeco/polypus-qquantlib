"""
Tests de ``polypus_qquantlib.DL.encoding_protocols`` (clase ``Encoding``).

Comprueba:

* el valor codificado por cada encoding frente a la teoría (estado exacto):
  encoding 0 → P(ancilla=0)·norm = Σ p|f|; encodings 1 y 2 → amplitud con
  signo de |0…0>·norm = Σ p f; con p uniforme (encodings 0 y 2) y con f con
  signo;
* target, index, registers, número de qubits y encoding_normalization;
* que el encoding 0 avisa (UserWarning) con f negativa y se construye igual;
* los fallos corregidos: Σp=1 obligatoria en los encodings 0 y 2 (acepta el
  1−1e-8 de finance), Σp<1 admitida en el encoding 1, tolerancia 1e-10,
  validación de ``encoding`` (constructor, setter y run), ValueError en
  longitudes, listas aceptadas, kwarg ``multiplexor`` ignorado;
* que cambiar ``encoding`` vacía lo construido;
* que el oráculo funciona con la clase AE (RQAE recupera Σ p f con signo).

Fuera de estos tests, el port se validó amplitud a amplitud contra el
original (myQLM): 48 casos, diferencias < 1e-15.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_encoding_protocols.py -v

o, sin pytest, ``python polypus_qquantlib/tests/test_encoding_protocols.py``.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polypus  # noqa: E402

from polypus_qquantlib.DL.encoding_protocols import Encoding  # noqa: E402

RNG = np.random.default_rng(1234)


def _data(n, signed=False):
    p = RNG.random(2**n)
    p = p / p.sum()
    if signed:
        f = RNG.uniform(-1, 1, 2**n)
        f = f / np.max(np.abs(f))
    else:
        f = RNG.random(2**n)
    return p, f


def _encoded_value(obj):
    """Valor codificado por el oráculo (sin AE), ya multiplicado por la norma."""
    state = np.asarray(polypus.statevector(obj.oracle))
    if obj.encoding == 0:
        return np.sum(np.abs(state[: 2**obj.n_qbits]) ** 2) * obj.encoding_normalization
    return state[0].real * obj.encoding_normalization


def _raises(exc, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exc as error:
        return error
    raise AssertionError(f"{func.__name__} debería lanzar {exc.__name__}")


def test_encoded_values():
    for n in (1, 2, 3, 4):
        for signed in (False, True):
            p, f = _data(n, signed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for enc in (0, 1, 2):
                    obj = Encoding(f, p, encoding=enc)
                    obj.run()
                    exact = np.sum(p * (np.abs(f) if enc == 0 else f))
                    assert np.isclose(_encoded_value(obj), exact, atol=1e-12), (n, enc)
                for enc in (0, 2):
                    obj = Encoding(f, encoding=enc)
                    obj.run()
                    exact = np.sum(np.abs(f) if enc == 0 else f)
                    assert np.isclose(_encoded_value(obj), exact, atol=1e-12), (n, enc)


def test_registers_target_index():
    n = 3
    p, f = _data(n)
    obj = Encoding(f, p, encoding=0)
    obj.run()
    assert obj.oracle.num_qubits == n + 1
    assert obj.target == [0] and obj.index == [n]
    assert obj.registers == list(range(n + 1))
    assert obj.p_gate.num_qubits == n and obj.function_gate.num_qubits == n + 1
    assert obj.encoding_normalization == 1.0

    obj.encoding = 1
    obj.run()
    assert obj.oracle.num_qubits == n + 2
    assert obj.target == [0] * (n + 2) and obj.index == list(range(n + 2))
    assert obj.encoding_normalization == 2**n

    obj.encoding = 2
    obj.run()
    assert obj.oracle.num_qubits == n + 1
    assert obj.target == [0] * (n + 1) and obj.index == list(range(n + 1))
    assert obj.encoding_normalization == 1.0

    uniform = Encoding(f, encoding=2)
    uniform.run()
    assert uniform.encoding_normalization == 2**n


def test_encoding_0_negative_warning():
    p, f = _data(2, signed=True)
    obj = Encoding(f, p, encoding=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj.run()
    assert any(
        issubclass(w.category, UserWarning) and "sum(p*|f|)" in str(w.message)
        for w in caught
    )
    assert obj.oracle is not None
    # Con f >= 0, sin aviso
    p, f = _data(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Encoding(f, p, encoding=0).run()
    assert not caught


def test_probability_sum_encodings():
    p, f = _data(3)
    # Encodings 0 y 2: Σp debe ser 1
    for enc in (0, 2):
        error = _raises(ValueError, Encoding(f, 0.5 * p, encoding=enc).run)
        assert "sum(p) must be 1" in str(error)
        # El 1 - 1e-8 con que llega desde finance se acepta
        Encoding(f, p / (p.sum() + 1e-8), encoding=enc).run()
    # Encoding 1: Σp < 1 admitida y correcta
    obj = Encoding(f, 0.5 * p, encoding=1)
    obj.run()
    assert np.isclose(_encoded_value(obj), np.sum(0.5 * p * f), atol=1e-12)
    # Encoding 1 sin p: error
    _raises(ValueError, Encoding(f, encoding=1).run)


def test_input_validation():
    p, f = _data(2)
    # Tolerancia 1e-10
    Encoding(f / f.max() * (1 + 1e-11), p * (1 + 1e-11))
    _raises(ValueError, Encoding, f / f.max() * (1 + 1e-6), p)
    _raises(ValueError, Encoding, f, p * (1 + 1e-6))
    # Negativos en p, longitudes distintas, no potencia de 2, no 1D
    _raises(ValueError, Encoding, f, -p)
    _raises(ValueError, Encoding, f, np.ones(8) / 8)
    _raises(ValueError, Encoding, np.ones(6) / 2)
    _raises(ValueError, Encoding, np.ones((2, 2)) / 2)
    _raises(ValueError, Encoding, np.ones(1) / 2)
    # Listas aceptadas
    obj = Encoding(list(f), list(p), encoding=2)
    obj.run()
    assert np.isclose(_encoded_value(obj), np.sum(p * f), atol=1e-12)
    # multiplexor se ignora
    Encoding(f, p, encoding=0, multiplexor=False).run()


def test_encoding_attribute():
    p, f = _data(2)
    for bad in (3, -1, "0", 1.0, True):
        _raises(ValueError, Encoding, f, p, encoding=bad)
    obj = Encoding(f, p)  # None al crear
    error = _raises(ValueError, obj.run)
    assert "None" in str(error)
    for bad in (3, "1", False):
        try:
            obj.encoding = bad
        except ValueError:
            pass
        else:
            raise AssertionError(f"encoding = {bad!r} debería fallar")
    obj.encoding = np.int64(2)
    assert obj.encoding == 2 and type(obj.encoding) is int


def test_reset_on_encoding_change():
    p, f = _data(2)
    obj = Encoding(f, encoding=0)
    obj.run()
    assert obj.encoding_normalization == 4 and obj.oracle is not None
    obj.encoding = 2
    for attr in ("oracle", "p_gate", "function_gate", "target", "index", "registers"):
        assert getattr(obj, attr) is None, attr
    assert obj.encoding_normalization == 1.0


def test_with_ae_class():
    from polypus_qquantlib.AE.ae_class import AE

    p, f = _data(2, signed=True)
    exact = np.sum(p * f)
    obj = Encoding(f, p, encoding=2)
    obj.run()
    ae_object = AE(
        obj.oracle, obj.target, obj.index, ae_type="RQAE",
        epsilon=0.01, gamma=0.05, q=2, run_kwargs={"seed": 7},
    )
    ae_object.run()
    estimate = ae_object.ae_pdf * obj.encoding_normalization
    assert estimate["ae_l"].iloc[0] - 1e-12 <= exact <= estimate["ae_u"].iloc[0] + 1e-12
    assert abs(estimate["ae"].iloc[0] - exact) < 0.02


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
