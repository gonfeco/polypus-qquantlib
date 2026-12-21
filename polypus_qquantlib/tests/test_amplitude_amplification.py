"""
Tests de ``polypus_qquantlib.AA.amplitude_amplification`` y de
``polypus_qquantlib.utils.circuit_tools``.

Incluye los cuatro tests del original de QQuantLib (``test_U0``, ``test_D0``,
``test_difusor``, ``test_grover``) adaptados a Polypus, más comprobaciones
de las matrices unitarias.

Convención: little-endian. En ``polypus.statevector`` el índice ``i`` es el
estado con el qubit 0 como bit menos significativo. En los circuitos de
``load_pf`` con ``n`` qubits de datos, el ancilla es el qubit ``n``.

Requiere Polypus instalado (entorno conda ``polypus``). Ejecutar con:

    cd <carpeta que contiene polypus_qquantlib>   (la raíz del repositorio)
    python -m pytest polypus_qquantlib/tests/test_amplitude_amplification.py -v
"""

import sys
from pathlib import Path

import numpy as np
import polypus
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from polypus_qquantlib.AA.amplitude_amplification import (  # noqa: E402
    create_u0_gate,
    create_u_gate,
    grover,
    grover_extended,
    multiplexor_controlled_ph,
    multiplexor_controlled_z,
    reflection,
)
from polypus_qquantlib.DL.data_loading import (  # noqa: E402
    load_array,
    load_pf,
    load_probability,
)
from polypus_qquantlib.utils.circuit_tools import adjoint, unitary  # noqa: E402

ATOL = 1e-10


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


def load_gates(n_qbits):
    _, f_x, p_x = launch_data(n_qbits)
    p_gate = load_probability(p_x)
    f_gate = load_array(np.sqrt(f_x))
    pf_gate = load_pf(p_gate, f_gate)
    return p_gate, f_gate, pf_gate


def run(*circuits, num_qubits=None):
    """Statevector de aplicar ``circuits`` en orden partiendo de |0...0>."""
    n = num_qubits or circuits[0].num_qubits
    qc = polypus.Circuit(n)
    for c in circuits:
        qc.compose(c)
    return np.asarray(polypus.statevector(qc))


def ancilla_mask(n_total, ancilla):
    """Máscara booleana de los índices con el ancilla a 1."""
    return (np.arange(2**n_total) >> ancilla) & 1 == 1


# ---------------------------------------------------------------------------
# adjoint
# ---------------------------------------------------------------------------


def random_circuit(n_qubits, seed=0):
    """Circuito con todas las puertas que admite ``adjoint``."""
    rng = np.random.default_rng(seed)
    a = lambda: float(rng.uniform(-np.pi, np.pi))  # noqa: E731
    c = polypus.Circuit(n_qubits)
    for q in range(n_qubits):
        c.h(q)
    c.x(0).y(1).z(2).s(0).sdg(1).t(2).tdg(0).sx(1).sxdg(2).id(0)
    c.rx(0, a()).ry(1, a()).rz(2, a()).p(0, a()).u1(1, a())
    c.u(2, a(), a(), a()).u2(0, a(), a())
    c.cx(0, 1).cy(1, 2).cz(2, 0).ch(0, 2).swap(1, 2)
    c.rzz(0, 1, a()).rxx(1, 2, a()).cp(0, 2, a()).cu1(1, 0, a())
    c.crx(0, 1, a()).cry(1, 2, a()).crz(2, 0, a())
    c.cu3(0, 1, a(), a(), a()).cu(1, 2, a(), a(), a(), a())
    c.ccx(0, 1, 2).cswap(2, 0, 1)
    return c


def test_adjoint_is_inverse():
    c = random_circuit(3)
    u = unitary(c)
    u_dag = unitary(adjoint(c))
    assert np.allclose(u_dag, u.conj().T, atol=ATOL)
    assert np.allclose(u_dag @ u, np.eye(8), atol=ATOL)


def test_adjoint_of_adjoint():
    c = random_circuit(3, seed=1)
    assert np.allclose(unitary(adjoint(adjoint(c))), unitary(c), atol=ATOL)


def test_adjoint_rejects():
    c = polypus.Circuit(2).h(0)
    c.measure_all()
    with pytest.raises(ValueError):
        adjoint(c)
    with pytest.raises(NotImplementedError):
        adjoint(polypus.Circuit(2).csx(0, 1))


# ---------------------------------------------------------------------------
# Fase y Z multicontroladas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_multiplexor_controlled_z(n):
    expected = np.ones(2**n)
    expected[-1] = -1.0
    assert np.allclose(unitary(multiplexor_controlled_z(n)), np.diag(expected), atol=ATOL)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_multiplexor_controlled_ph(n):
    angle = 0.7
    expected = np.ones(2**n, dtype=complex)
    expected[-1] = np.exp(1j * angle)
    assert np.allclose(
        unitary(multiplexor_controlled_ph(angle, n)), np.diag(expected), atol=ATOL
    )


# ---------------------------------------------------------------------------
# reflection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
def test_reflection_matrix(target):
    """reflection(target) = I - 2|t><t|, con t leído con el MSB primero."""
    t = int("".join(map(str, target)), 2)
    expected = np.eye(8)
    expected[t, t] = -1.0
    assert np.allclose(unitary(reflection(target)), expected, atol=ATOL)


# ---------------------------------------------------------------------------
# Tests del original de QQuantLib
# ---------------------------------------------------------------------------


def test_U0():
    """create_u0_gate cambia el signo solo de la parte con el ancilla a |0>."""
    _, _, pf_gate = load_gates(5)
    n = pf_gate.num_qubits
    ancilla = n - 1
    phi = run(pf_gate)
    u0_phi = run(pf_gate, create_u0_gate(pf_gate, [0], [ancilla]))
    one = ancilla_mask(n, ancilla)
    assert np.allclose(u0_phi[~one], -phi[~one], atol=ATOL)
    assert np.allclose(u0_phi[one], phi[one], atol=ATOL)


def test_D0():
    """reflection(0...0) cambia el signo solo de |0...0>."""
    _, _, pf_gate = load_gates(5)
    n = pf_gate.num_qubits
    phi = run(pf_gate)
    d0_phi = run(pf_gate, reflection([0] * n))
    assert np.isclose(d0_phi[0], -phi[0], atol=ATOL)
    assert np.allclose(d0_phi[1:], phi[1:], atol=ATOL)


def test_difusor():
    """create_u_gate(O) sobre O|0> = |Psi> devuelve -|Psi>."""
    _, _, pf_gate = load_gates(5)
    phi = run(pf_gate)
    u_phi = run(pf_gate, create_u_gate(pf_gate))
    assert np.allclose(u_phi, -phi, atol=ATOL)


def test_difusor_matrix():
    """create_u_gate(O) = I - 2|Psi><Psi|."""
    _, _, pf_gate = load_gates(3)
    psi = run(pf_gate)
    expected = np.eye(psi.size) - 2.0 * np.outer(psi, psi.conj())
    assert np.allclose(unitary(create_u_gate(pf_gate)), expected, atol=ATOL)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_grover(k):
    """Tras G^k la probabilidad del ancilla a |0> es sin^2... del ángulo (2k+1)θ."""
    _, _, pf_gate = load_gates(5)
    n = pf_gate.num_qubits
    ancilla = n - 1
    one = ancilla_mask(n, ancilla)
    phi = run(pf_gate)
    # |Psi> = sin(θ)|Psi_0> + cos(θ)|Psi_1>, con |Psi_0> el ancilla en |0>
    theta = np.arcsin(np.sqrt(np.sum(np.abs(phi[~one]) ** 2)))
    g = grover(pf_gate, [0], [ancilla])
    state = run(pf_gate, *([g] * k))
    prob_0 = np.sum(np.abs(state[~one]) ** 2)
    assert np.isclose(prob_0, np.sin((2 * k + 1) * theta) ** 2, atol=ATOL)


def test_grover_extended():
    """grover_extended(O) = O^† G^† O."""
    _, _, pf_gate = load_gates(3)
    ancilla = pf_gate.num_qubits - 1
    u_o = unitary(pf_gate)
    u_g = unitary(grover(pf_gate, [0], [ancilla]))
    expected = u_o.conj().T @ u_g.conj().T @ u_o
    assert np.allclose(unitary(grover_extended(pf_gate, [0], [ancilla])), expected, atol=ATOL)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
