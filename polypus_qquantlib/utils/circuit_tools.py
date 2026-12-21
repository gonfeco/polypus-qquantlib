"""
Herramientas sobre ``polypus.Circuit`` que Polypus no trae de serie.

* ``adjoint``: circuito inverso (equivalente al ``.dag()`` de myQLM).
* ``controlled``: versión controlada de un circuito (equivalente al
  ``.ctrl()`` de myQLM), con un qubit de control nuevo.
* ``unitary``: matriz unitaria de un circuito pequeño, para depurar y testear.
* ``circuit_statistics``: número de qubits, de puertas por tipo y profundidad
  (sustituye al ``statistics()`` de los circuitos de myQLM).

``adjoint`` exporta el circuito a OpenQASM 2, recorre las puertas en orden
inverso, sustituye cada una por su inversa y reconstruye el circuito con
``polypus.Circuit.from_qasm2``. Funciona con cualquier circuito construido con
las puertas de la tabla de abajo, no solo con los que genera este paquete.
``controlled`` hace lo mismo pero sustituyendo cada puerta por su versión
controlada exacta (incluida la fase global de la puerta).
"""

import re

import numpy as np
import polypus

__all__ = ["adjoint", "circuit_statistics", "controlled", "unitary"]

# Puertas que son su propia inversa (los argumentos, si los hay, no cambian).
_SELF_INVERSE = {
    "id", "x", "y", "z", "h",
    "cx", "cy", "cz", "ch", "swap",
    "ccx", "cswap", "c3x", "c4x",
    "u0",  # u0(gamma) es la identidad
}

# Pares de puertas inversas una de otra.
_PAIRS = {
    "s": "sdg", "sdg": "s",
    "t": "tdg", "tdg": "t",
    "sx": "sxdg", "sxdg": "sx",
}

# Rotaciones y fases: la inversa es la misma puerta con el ángulo cambiado de signo.
_NEGATE = {"rx", "ry", "rz", "p", "u1", "rzz", "rxx", "crx", "cry", "crz", "cu1", "cp"}

# Líneas de cabecera de OpenQASM 2 que se copian tal cual.
_HEADER = ("OPENQASM", "include", "qreg")

_INSTRUCTION = re.compile(r"^(\w+)\s*(?:\(([^)]*)\))?\s+(.+);$")


def _fmt(value: float) -> str:
    """Ángulo con todos los decimales (``repr`` reproduce el float exacto)."""
    return repr(float(value))


def _invert(name: str, args: list, operands: str) -> str:
    """Devuelve la línea QASM de la inversa de ``name(args) operands``."""
    if name in _SELF_INVERSE or name == "barrier":
        new_name, new_args = name, args
    elif name in _PAIRS:
        new_name, new_args = _PAIRS[name], args
    elif name in _NEGATE:
        new_name, new_args = name, [-a for a in args]
    elif name in ("u3", "cu3"):
        # U(theta, phi, lam)^-1 = U(-theta, -lam, -phi)
        theta, phi, lam = args
        new_name, new_args = name, [-theta, -lam, -phi]
    elif name == "u2":
        # u2(phi, lam) = u3(pi/2, phi, lam)
        phi, lam = args
        new_name, new_args = "u3", [-np.pi / 2, -lam, -phi]
    elif name == "cu":
        # cu(theta, phi, lam, gamma)^-1 = cu(-theta, -lam, -phi, -gamma)
        theta, phi, lam, gamma = args
        new_name, new_args = name, [-theta, -lam, -phi, -gamma]
    else:
        raise NotImplementedError(
            f"adjoint: gate '{name}' is not supported"
        )
    if new_args:
        return f"{new_name}({','.join(_fmt(a) for a in new_args)}) {operands};"
    return f"{new_name} {operands};"


def adjoint(circuit: polypus.Circuit) -> polypus.Circuit:
    r"""Devuelve el circuito adjunto (inverso) :math:`C^\dagger`.

    Equivale al ``.dag()`` de myQLM. Componer ``circuit`` y
    ``adjoint(circuit)`` da la identidad exacta, incluida la fase global.

    Parameters
    ----------
    circuit : polypus.Circuit
        Circuito sin medidas ni parámetros libres.

    Raises
    ------
    ValueError
        Si el circuito tiene parámetros libres o medidas.
    NotImplementedError
        Si contiene una puerta cuya inversa no está en la tabla
        (``csx``, ``rccx``, ``rc3x``, ``c3sqrtx``).
    """
    if circuit.num_params:
        raise ValueError(
            "adjoint: the circuit has free parameters; assign them first"
        )
    header = []
    body = []
    for raw in circuit.to_qasm2().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(_HEADER):
            header.append(line)
            continue
        if line.startswith(("creg", "measure", "reset")):
            raise ValueError("adjoint: the circuit can not have measurements")
        match = _INSTRUCTION.match(line)
        if match is None:
            raise ValueError(f"adjoint: QASM line not understood '{line}'")
        name, arg_text, operands = match.groups()
        args = [float(a) for a in arg_text.split(",")] if arg_text else []
        body.append(_invert(name, args, operands))
    return polypus.Circuit.from_qasm2("\n".join(header + body[::-1]) + "\n")


# ---------------------------------------------------------------------------
# Versión controlada de un circuito
# ---------------------------------------------------------------------------

_HALF_PI = np.pi / 2

# Puertas de 1 qubit con controlada nativa exacta: nombre -> nombre controlado.
_NATIVE_CONTROL_1Q = {
    "x": "cx", "y": "cy", "z": "cz", "h": "ch",
    "rx": "crx", "ry": "cry", "rz": "crz", "p": "cp", "u1": "cp",
}

# Puertas de 1 qubit sin argumentos -> controlada como cp(angulo).
_PHASE_1Q = {"s": _HALF_PI, "sdg": -_HALF_PI, "t": np.pi / 4, "tdg": -np.pi / 4}

# Puertas X multicontroladas: nombre -> nombre con un control más.
_MORE_CONTROLS = {"cx": "ccx", "ccx": "c3x", "c3x": "c4x"}


def _as_u(name: str, args: list):
    """(theta, phi, lam, gamma) con puerta = exp(i*gamma) * U3(theta, phi, lam).

    Solo para puertas de 1 qubit (y para las controladas de 1 qubit,
    pasando el nombre sin la ``c``).
    """
    if name == "sx":
        return [_HALF_PI, -_HALF_PI, _HALF_PI, np.pi / 4]
    if name == "sxdg":
        return [-_HALF_PI, -_HALF_PI, _HALF_PI, -np.pi / 4]
    if name == "u2":
        return [_HALF_PI, args[0], args[1], 0.0]
    if name in ("u3", "u"):
        return [args[0], args[1], args[2], 0.0]
    if name == "x":
        return [np.pi, 0.0, np.pi, 0.0]
    if name == "y":
        return [np.pi, _HALF_PI, _HALF_PI, 0.0]
    if name == "z":
        return [0.0, 0.0, np.pi, 0.0]
    if name == "h":
        return [_HALF_PI, 0.0, np.pi, 0.0]
    if name in ("p", "u1"):
        return [0.0, 0.0, args[0], 0.0]
    if name == "rx":
        return [args[0], -_HALF_PI, _HALF_PI, 0.0]
    if name == "ry":
        return [args[0], 0.0, 0.0, 0.0]
    if name == "rz":
        return [0.0, 0.0, args[0], -args[0] / 2]
    raise NotImplementedError(f"controlled: gate '{name}' is not supported")


def _decompose(name: str, args: list, qubits: list):
    """Descompone una puerta de 2 o 3 qubits en puertas de 1 qubit y ``cx``/``ccx``.

    Descomposiciones exactas (incluida la fase global), las de ``qelib1.inc``.
    Devuelve una lista de ``(nombre, argumentos, qubits)``.
    """
    if name in ("cy", "cz", "ch", "cp", "cu1", "crx", "cry", "crz", "cu3", "cu"):
        ctrl, tgt = qubits
        if name == "cu":
            theta, phi, lam, gamma = args
        elif name == "cu3":
            theta, phi, lam, gamma = args[0], args[1], args[2], 0.0
        else:
            theta, phi, lam, gamma = _as_u(name[1:], args)
        return [
            ("p", [gamma + (lam + phi) / 2], [ctrl]),
            ("p", [(lam - phi) / 2], [tgt]),
            ("cx", [], [ctrl, tgt]),
            ("u3", [-theta / 2, 0.0, -(phi + lam) / 2], [tgt]),
            ("cx", [], [ctrl, tgt]),
            ("u3", [theta / 2, phi, 0.0], [tgt]),
        ]
    if name == "rzz":
        a, b = qubits
        return [("cx", [], [a, b]), ("rz", args, [b]), ("cx", [], [a, b])]
    if name == "rxx":
        a, b = qubits
        return [
            ("h", [], [a]), ("h", [], [b]),
            ("cx", [], [a, b]), ("rz", args, [b]), ("cx", [], [a, b]),
            ("h", [], [a]), ("h", [], [b]),
        ]
    if name == "cswap":
        c, a, b = qubits
        return [("cx", [], [b, a]), ("ccx", [], [c, a, b]), ("cx", [], [b, a])]
    raise NotImplementedError(f"controlled: gate '{name}' is not supported")


def _control(name: str, args: list, qubits: list, control: int) -> list:
    """Líneas QASM de la puerta ``name(args) qubits`` controlada por ``control``."""

    def line(gate, gate_args, gate_qubits):
        operands = ",".join(f"q[{q}]" for q in gate_qubits)
        if gate_args:
            return f"{gate}({','.join(_fmt(a) for a in gate_args)}) {operands};"
        return f"{gate} {operands};"

    if name in ("id", "u0", "barrier"):
        return []
    if name in _NATIVE_CONTROL_1Q:
        return [line(_NATIVE_CONTROL_1Q[name], args, [control] + qubits)]
    if name in _PHASE_1Q:
        return [line("cp", [_PHASE_1Q[name]], [control] + qubits)]
    if name in ("sx", "sxdg", "u2", "u3", "u"):
        return [line("cu", _as_u(name, args), [control] + qubits)]
    if name in _MORE_CONTROLS:
        return [line(_MORE_CONTROLS[name], [], [control] + qubits)]
    if name == "swap":
        return [line("cswap", [], [control] + qubits)]
    lines = []
    for gate, gate_args, gate_qubits in _decompose(name, args, qubits):
        lines.extend(_control(gate, gate_args, gate_qubits, control))
    return lines


def controlled(circuit: polypus.Circuit) -> polypus.Circuit:
    r"""Versión controlada de ``circuit`` con un qubit de control nuevo.

    Equivale al ``.ctrl()`` de myQLM. Si ``circuit`` tiene ``n`` qubits, el
    resultado tiene ``n + 1``: los qubits ``0..n-1`` son los de ``circuit``
    (mismos índices) y el qubit ``n`` es el control. Con el control en
    :math:`|0
angle` no hace nada; con el control en :math:`|1
angle`
    aplica ``circuit`` **con su fase global exacta**. En little-endian la
    matriz es ``diag(I, U)``.

    Cada puerta se sustituye por su controlada exacta:

    * ``x, y, z, h, rx, ry, rz, p, u1`` -> ``cx, cy, cz, ch, crx, cry, crz, cp``.
    * ``s, sdg, t, tdg`` -> ``cp``; ``sx, sxdg, u2, u3`` -> ``cu`` (con su fase).
    * ``cx -> ccx -> c3x -> c4x``; ``swap -> cswap``.
    * El resto de puertas de 2 y 3 qubits (``cy, cz, ch, cp, cu1, crx, cry,
      crz, cu3, cu, rzz, rxx, cswap``) se descomponen primero en puertas de
      1 qubit y ``cx``/``ccx`` y luego se controla cada una.
    * ``id``, ``u0`` y ``barrier`` desaparecen.

    Para un operador de Grover es mucho más barato
    ``polypus_qquantlib.AA.amplitude_amplification.controlled_grover``, que
    solo controla las reflexiones.

    Parameters
    ----------
    circuit : polypus.Circuit
        Circuito sin medidas ni parámetros libres.

    Raises
    ------
    ValueError
        Si el circuito tiene parámetros libres o medidas.
    NotImplementedError
        Con ``c4x`` (no hay X con 5 controles en Polypus) y con ``csx``,
        ``rccx``, ``rc3x``, ``c3sqrtx``.
    """
    if circuit.num_params:
        raise ValueError(
            "controlled: the circuit has free parameters; assign them first"
        )
    n_qubits = circuit.num_qubits
    control = n_qubits
    header = []
    body = []
    for raw in circuit.to_qasm2().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("qreg"):
            header.append(f"qreg q[{n_qubits + 1}];")
            continue
        if line.startswith(_HEADER):
            header.append(line)
            continue
        if line.startswith(("creg", "measure", "reset")):
            raise ValueError("controlled: the circuit can not have measurements")
        match = _INSTRUCTION.match(line)
        if match is None:
            raise ValueError(f"controlled: QASM line not understood '{line}'")
        name, arg_text, operands = match.groups()
        args = [float(a) for a in arg_text.split(",")] if arg_text else []
        qubits = [int(q) for q in _QUBIT.findall(operands)]
        body.extend(_control(name, args, qubits, control))
    if not any(h.startswith("qreg") for h in header):
        header.append(f"qreg q[{n_qubits + 1}];")
    return polypus.Circuit.from_qasm2("\n".join(header + body) + "\n")


_QUBIT = re.compile(r"\[(\d+)\]")


def circuit_statistics(circuit: polypus.Circuit) -> dict:
    """Estadísticas básicas del circuito, calculadas sobre su OpenQASM 2.

    Equivalente reducido del ``statistics()`` de myQLM. Las barreras no
    cuentan como puertas ni suman profundidad; las medidas sí son operaciones.

    Returns
    -------
    dict
        ``nbqbits`` (qubits), ``nb_gates`` (puertas totales),
        ``gates`` (diccionario puerta -> número de apariciones) y ``depth``
        (número de capas: cada puerta va en la capa siguiente a la última
        ocupada por cualquiera de sus qubits).
    """
    n_qubits = circuit.num_qubits
    gates = {}
    layer = [0] * n_qubits
    for raw in circuit.to_qasm2().splitlines():
        line = raw.strip()
        if not line or line.startswith(_HEADER + ("creg", "barrier")):
            continue
        name = re.match(r"\w+", line).group(0)
        operands = line.split("->")[0]
        qubits = [int(q) for q in _QUBIT.findall(operands.split(")")[-1])]
        gates[name] = gates.get(name, 0) + 1
        if qubits:
            depth = max(layer[q] for q in qubits) + 1
            for q in qubits:
                layer[q] = depth
    return {
        "nbqbits": n_qubits,
        "nb_gates": sum(gates.values()),
        "gates": gates,
        "depth": max(layer, default=0),
    }


def unitary(circuit: polypus.Circuit) -> np.ndarray:
    r"""Matriz unitaria de ``circuit`` (solo para circuitos pequeños).

    La columna ``k`` es ``statevector`` partiendo de :math:`|k\rangle`, con
    ``k`` en little-endian (qubit 0 = bit menos significativo), así que
    ``unitary(c)[i, k]`` es :math:`\langle i|C|k\rangle`.
    Hace ``2**n`` simulaciones.
    """
    n_qubits = circuit.num_qubits
    dim = 2**n_qubits
    matrix = np.zeros((dim, dim), dtype=complex)
    for k in range(dim):
        prepared = polypus.Circuit(n_qubits)
        for qubit in range(n_qubits):
            if (k >> qubit) & 1:
                prepared.x(qubit)
        prepared.compose(circuit)
        matrix[:, k] = np.asarray(polypus.statevector(prepared))
    return matrix
