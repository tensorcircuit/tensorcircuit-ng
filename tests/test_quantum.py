# pylint: disable=invalid-name

import itertools
import importlib
import os
import sys
from functools import partial

import numpy as np
import pytest
import tensornetwork as tn
from scipy import sparse as scipy_sparse
from pytest_lazyfixture import lazy_fixture as lf

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)
import tensorcircuit as tc
from tensorcircuit import quantum as qu

# Note that the first version of this file is adpated from source code of tensornetwork: (Apache2)
# https://github.com/google/TensorNetwork/blob/master/tensornetwork/quantum/quantum_test.py

# tc.set_contractor("greedy")
atol = 1e-5  # relax jax 32 precision
decimal = 5


def import_quimb(module: str):
    """Import an optional Quimb module or skip its unavailable runtime setup."""
    try:
        return importlib.import_module(module)
    except ImportError:
        pytest.skip("quimb is not installed")
    except RuntimeError as error:
        if "no locator available" in str(error):
            pytest.skip("quimb's installed Numba cache is unavailable")
        raise


def _brute_force_stabilizer_renyi_entropy(state, alpha):
    paulis = [
        np.eye(2, dtype=np.complex128),
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    nqubits = int(np.log2(len(state)))
    dimension = 2**nqubits
    total = 0.0
    for labels in itertools.product(range(4), repeat=nqubits):
        operator = paulis[labels[0]]
        for label in labels[1:]:
            operator = np.kron(operator, paulis[label])
        correlator = np.vdot(state, operator @ state)
        total += np.abs(correlator) ** (2 * alpha) / dimension**alpha
    return np.log2(total) / (1 - alpha) - nqubits


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_invalid_quoperator_init(backend):
    with pytest.raises(
        ValueError, match="At least one reference node is required to specify a scalar"
    ):
        qu.QuOperator([], [])
    with pytest.raises(
        ValueError, match="At least one reference node is required to specify a scalar"
    ):
        qu.QuScalar([])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_constructor(backend):
    psi_tensor = np.random.rand(2, 2)
    psi_node = tn.Node(psi_tensor)

    op = qu.quantum_constructor([psi_node[0]], [psi_node[1]])
    assert not op.is_scalar()
    assert not op.is_vector()
    assert not op.is_adjoint_vector()
    assert len(op.out_edges) == 1
    assert len(op.in_edges) == 1
    assert op.out_edges[0] is psi_node[0]
    assert op.in_edges[0] is psi_node[1]

    op = qu.quantum_constructor([psi_node[0], psi_node[1]], [])
    assert not op.is_scalar()
    assert op.is_vector()
    assert not op.is_adjoint_vector()
    assert len(op.out_edges) == 2
    assert len(op.in_edges) == 0
    assert op.out_edges[0] is psi_node[0]
    assert op.out_edges[1] is psi_node[1]

    op = qu.quantum_constructor([], [psi_node[0], psi_node[1]])
    assert not op.is_scalar()
    assert not op.is_vector()
    assert op.is_adjoint_vector()
    assert len(op.out_edges) == 0
    assert len(op.in_edges) == 2
    assert op.in_edges[0] is psi_node[0]
    assert op.in_edges[1] is psi_node[1]

    with pytest.raises(ValueError):
        op = qu.quantum_constructor([], [], [psi_node])

    _ = psi_node[0] ^ psi_node[1]
    op = qu.quantum_constructor([], [], [psi_node])
    assert op.is_scalar()
    assert not op.is_vector()
    assert not op.is_adjoint_vector()
    assert len(op.out_edges) == 0
    assert len(op.in_edges) == 0


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_checks(backend):
    node1 = tn.Node(np.random.rand(2, 2))
    node2 = tn.Node(np.random.rand(2, 2))
    _ = node1[1] ^ node2[0]

    # extra dangling edges must be explicitly ignored
    with pytest.raises(ValueError):
        _ = qu.QuVector([node1[0]])

    # correctly ignore the extra edge
    _ = qu.QuVector([node1[0]], ignore_edges=[node2[1]])

    # in/out edges must be dangling
    with pytest.raises(ValueError):
        _ = qu.QuVector([node1[0], node1[1], node2[1]])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_from_tensor(backend):
    psi_tensor = np.random.rand(2, 2)

    op = qu.QuOperator.from_tensor(psi_tensor, [0], [1])
    assert not op.is_scalar()
    assert not op.is_vector()
    assert not op.is_adjoint_vector()
    np.testing.assert_almost_equal(op.eval(), psi_tensor, decimal=decimal)

    op = qu.QuVector.from_tensor(psi_tensor, [0, 1])
    assert not op.is_scalar()
    assert op.is_vector()
    assert not op.is_adjoint_vector()
    np.testing.assert_almost_equal(op.eval(), psi_tensor, decimal=decimal)

    op = qu.QuAdjointVector.from_tensor(psi_tensor, [0, 1])
    assert not op.is_scalar()
    assert not op.is_vector()
    assert op.is_adjoint_vector()
    np.testing.assert_almost_equal(op.eval(), psi_tensor, decimal=decimal)

    op = qu.QuScalar.from_tensor(1.0)
    assert op.is_scalar()
    assert not op.is_vector()
    assert not op.is_adjoint_vector()
    assert op.eval() == 1.0


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_identity(backend):
    E = qu.identity((2, 3, 4), dtype=np.float64)
    for n in E.nodes:
        assert isinstance(n, tn.CopyNode)
    twentyfour = E.trace()
    for n in twentyfour.nodes:
        assert isinstance(n, tn.CopyNode)
    assert twentyfour.eval() == 24

    tensor = np.random.rand(2, 2)
    psi = qu.QuVector.from_tensor(tensor)
    E = qu.identity((2, 2), dtype=np.float64)
    np.testing.assert_allclose((E @ psi).eval(), psi.eval(), atol=atol)

    np.testing.assert_allclose(
        (psi.adjoint() @ E @ psi).eval(), psi.norm().eval(), atol=atol
    )

    op = qu.QuOperator.from_tensor(tensor, [0], [1])
    op_I = op.tensor_product(E)
    op_times_4 = op_I.partial_trace([1, 2])
    np.testing.assert_allclose(op_times_4.eval(), 4 * op.eval(), atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_tensor_product(backend):
    psi = qu.QuVector.from_tensor(np.random.rand(2, 2))
    psi_psi = psi.tensor_product(psi)
    assert len(psi_psi.subsystem_edges) == 4
    np.testing.assert_almost_equal(
        psi_psi.norm().eval(), psi.norm().eval() ** 2, decimal=decimal
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_matmul(backend):
    mat = np.random.rand(2, 2)
    op = qu.QuOperator.from_tensor(mat, [0], [1])
    res = (op @ op).eval()
    np.testing.assert_allclose(res, mat @ mat, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_mul(backend):
    mat = np.eye(2)
    scal = np.float64(0.5)
    op = qu.QuOperator.from_tensor(mat, [0], [1])
    scal_op = qu.QuScalar.from_tensor(scal)

    res = (op * scal_op).eval()
    np.testing.assert_allclose(res, mat * 0.5, atol=atol)

    res = (scal_op * op).eval()
    np.testing.assert_allclose(res, mat * 0.5, atol=atol)

    res = (scal_op * scal_op).eval()
    np.testing.assert_almost_equal(res, 0.25, decimal=decimal)

    res = (op * np.float64(0.5)).eval()
    np.testing.assert_allclose(res, mat * 0.5, atol=atol)

    res = (np.float64(0.5) * op).eval()
    np.testing.assert_allclose(res, mat * 0.5, atol=atol)

    with pytest.raises(ValueError):
        _ = op * op

    with pytest.raises(ValueError):
        _ = op * mat


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_expectations(backend):
    psi_tensor = np.random.rand(2, 2, 2) + 1.0j * np.random.rand(2, 2, 2)
    op_tensor = np.random.rand(2, 2) + 1.0j * np.random.rand(2, 2)

    psi = qu.QuVector.from_tensor(psi_tensor)
    op = qu.QuOperator.from_tensor(op_tensor, [0], [1])

    op_3 = op.tensor_product(qu.identity((2, 2), dtype=psi_tensor.dtype))
    res1 = (psi.adjoint() @ op_3 @ psi).eval()

    rho_1 = psi.reduced_density([1, 2])  # trace out sites 2 and 3
    res2 = (op @ rho_1).trace().eval()

    np.testing.assert_almost_equal(res1, res2, decimal=decimal)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_projector(backend):
    psi_tensor = np.random.rand(2, 2)
    psi_tensor /= np.linalg.norm(psi_tensor)
    psi = qu.QuVector.from_tensor(psi_tensor)
    P = psi.projector()
    np.testing.assert_allclose((P @ psi).eval(), psi_tensor, atol=atol)

    np.testing.assert_allclose((P @ P).eval(), P.eval(), atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_nonsquare_quop(backend):
    op = qu.QuOperator.from_tensor(np.ones([2, 2, 2, 2, 2]), [0, 1, 2], [3, 4])
    op2 = qu.QuOperator.from_tensor(np.ones([2, 2, 2, 2, 2]), [0, 1], [2, 3, 4])
    np.testing.assert_allclose(
        (op @ op2).eval(), 4 * np.ones([2, 2, 2, 2, 2, 2]), atol=atol
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_expectation_local_tensor(backend):
    op = qu.QuOperator.from_local_tensor(
        np.array([[1.0, 0.0], [0.0, 1.0]]), space=[2, 2, 2, 2], loc=[1]
    )
    state = np.zeros([2, 2, 2, 2])
    state[0, 0, 0, 0] = 1.0
    psi = qu.QuVector.from_tensor(state)
    psi_d = psi.adjoint()
    np.testing.assert_allclose((psi_d @ op @ psi).eval(), 1.0, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_rm_state_vs_mps(backend):
    @partial(tc.backend.jit, jit_compile=False, static_argnums=(1, 2))
    def entanglement1(param, n, nlayers):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, param, nlayers)
        w = c.wavefunction()
        rm = qu.reduced_density_matrix(w, int(n / 2))
        return qu.entropy(rm)

    @partial(tc.backend.jit, jit_compile=False, static_argnums=(1, 2))
    def entanglement2(param, n, nlayers):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, param, nlayers)
        w = c.get_quvector()
        rm = w.reduced_density([i for i in range(int(n / 2))])
        return qu.entropy(rm)

    param = tc.backend.ones([6, 6])
    rm1 = entanglement1(param, 6, 3)
    rm2 = entanglement2(param, 6, 3)
    np.testing.assert_allclose(rm1, rm2, atol=atol)


def test_entanglement_entropy_complement(npb, highp):
    state = np.zeros(2**8, dtype="complex128")
    state[0] = state[3 * 2**6] = 1 / np.sqrt(2)
    traced = qu.entanglement_entropy(state, subsystems_to_trace_out=[0])
    kept = qu.entanglement_entropy(state, subsystem_to_keep=[0])
    np.testing.assert_allclose(traced, kept, atol=1e-12, rtol=0)
    np.testing.assert_allclose(traced, np.log(2), atol=3e-12, rtol=0)


def test_entropy_pytorch_gradient(torchb, highp):
    def loss(p):
        rho = tc.backend.diagflat(tc.backend.stack([p, 1.0 - p]))
        return qu.entropy(rho)

    probability = tc.backend.convert_to_tensor(0.3, dtype="float64")
    gradient = tc.backend.grad(loss)(probability)
    np.testing.assert_allclose(
        tc.backend.numpy(gradient), np.log(0.7 / 0.3), atol=1e-10
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_trace_product(backend):
    o = np.ones([2, 2])
    h = np.eye(2)
    np.testing.assert_allclose(qu.trace_product(o, h), 2, atol=atol)
    oq = qu.QuOperator.from_tensor(o)
    hq = qu.QuOperator.from_tensor(h)
    np.testing.assert_allclose(qu.trace_product(oq, hq), 2, atol=atol)
    np.testing.assert_allclose(qu.trace_product(oq, h), 2, atol=atol)
    np.testing.assert_allclose(qu.trace_product(o, hq), 2, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_anti_flatness(backend):
    probability = 0.2
    state = np.array(
        [np.sqrt(probability), 0.0, 0.0, np.sqrt(1.0 - probability)],
        dtype=np.complex64,
    )
    rho = np.outer(state, np.conj(state))
    rho_a = np.diag([probability, 1.0 - probability]).astype(np.complex64)
    expected = probability * (1.0 - probability) * (2.0 * probability - 1.0) ** 2

    np.testing.assert_allclose(qu.anti_flatness(rho_a), expected, atol=atol)
    np.testing.assert_allclose(
        qu.entanglement_anti_flatness(state, subsystem_to_keep=[0]),
        expected,
        atol=atol,
    )
    np.testing.assert_allclose(
        qu.entanglement_anti_flatness(rho, subsystems_to_trace_out=[1]),
        expected,
        atol=atol,
    )

    rho_qop = qu.QuOperator.from_tensor(rho_a)
    np.testing.assert_allclose(qu.anti_flatness(rho_qop), expected, atol=atol)

    np.testing.assert_allclose(qu.anti_flatness(np.eye(2) / 2), 0.0, atol=atol)
    np.testing.assert_allclose(qu.anti_flatness(np.diag([1.0, 0.0])), 0.0, atol=atol)

    complex_rho = np.array([[0.3, 0.1 + 0.05j], [0.1 - 0.05j, 0.7]], dtype=np.complex64)
    complex_rho_squared = complex_rho @ complex_rho
    complex_expected = (
        np.trace(complex_rho_squared @ complex_rho) - np.trace(complex_rho_squared) ** 2
    ).real
    np.testing.assert_allclose(
        qu.anti_flatness(complex_rho), complex_expected, atol=atol
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_entanglement_anti_flatness_qudit(backend, highp):
    d = 3
    schmidt = np.array([0.6, 0.3, 0.1], dtype="complex128")
    schmidt = schmidt / np.linalg.norm(schmidt)
    state = np.zeros(d * d, dtype="complex128")
    for k in range(d):
        state[k * d + k] = schmidt[k]

    probabilities = np.abs(schmidt) ** 2
    expected = np.sum(probabilities**3) - np.sum(probabilities**2) ** 2
    np.testing.assert_allclose(
        qu.entanglement_anti_flatness(state, subsystems_to_trace_out=[0], dim=d),
        expected,
        atol=atol,
    )


def test_entanglement_anti_flatness_mixed_partition(npb):
    mixed = np.diag(np.arange(1, 9, dtype=np.complex64) / 36)
    rho = qu.reduced_density_matrix(mixed, subsystem_to_keep=[2, 0])
    expected = np.trace(rho @ rho @ rho) - np.trace(rho @ rho) ** 2
    np.testing.assert_allclose(
        qu.entanglement_anti_flatness(mixed, subsystem_to_keep=[2, 0]),
        expected.real,
        atol=atol,
    )


def test_entanglement_anti_flatness_jit_and_grad(jaxb):
    @partial(tc.backend.jit, static_argnums=())
    def anti_flatness_fn(theta):
        c, s = tc.backend.cos(theta), tc.backend.sin(theta)
        state = tc.backend.stack([c, 0.0, 0.0, 0.0, 0.0, 0.0, s, 0.0])
        return qu.entanglement_anti_flatness(state, subsystem_to_keep=[2, 0])

    result = anti_flatness_fn(0.23)
    np.testing.assert_allclose(result, np.sin(4 * 0.23) ** 2 / 16, atol=atol)

    gradient = tc.backend.grad(anti_flatness_fn)(0.23)
    np.testing.assert_allclose(gradient, np.sin(8 * 0.23) / 4, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_free_energy(backend):
    rho = np.array([[1.0, 0], [0, 0]])
    h = np.array([[-1.0, 0], [0, 1]])
    np.testing.assert_allclose(qu.free_energy(rho, h, 0.5), -1, atol=atol)
    np.testing.assert_allclose(qu.renyi_free_energy(rho, h, 0.5), -1, atol=atol)
    hq = qu.QuOperator.from_tensor(h)
    np.testing.assert_allclose(qu.free_energy(rho, hq, 0.5), -1, atol=atol)


def test_truncated_free_energy_orders(jaxb, highp):
    rho = np.array([[0.4 + 0.01j, 0.03j], [0.02, 0.6 - 0.01j]])
    h = np.diag([0.3, -0.2]).astype(np.complex128)
    delta = rho - np.eye(2)
    parts = tc.backend.convert_to_tensor(np.stack([rho.real, rho.imag]))
    for order in (1, 2, 5):

        def loss(x):
            matrix = tc.backend.cast(x[0], "complex128") + 1j * tc.backend.cast(
                x[1], "complex128"
            )
            return qu.truncated_free_energy(
                matrix, tc.backend.convert_to_tensor(h), 1.3, order
            )

        polynomial = np.zeros_like(rho)
        derivative = h.copy()
        for i in range(1, order):
            coefficient = (-1) ** (i + 1) / i
            power = np.linalg.matrix_power(delta, i)
            polynomial += coefficient * power
            derivative += (
                coefficient
                / 1.3
                * ((i + 1) * power + i * np.linalg.matrix_power(delta, i - 1))
            )
        expected = np.trace(rho @ h).real + np.trace(rho @ polynomial).real / 1.3
        value, gradient = tc.backend.jit(tc.backend.value_and_grad(loss))(parts)
        np.testing.assert_allclose(value, expected, atol=1e-12)
        np.testing.assert_allclose(
            gradient, np.stack([derivative.T.real, -derivative.T.imag]), atol=1e-12
        )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_measurement_counts(backend):
    state = np.ones([4])
    ct, cs = qu.measurement_counts(state, format="count_tuple")
    np.testing.assert_allclose(ct.shape[0], 4, atol=atol)
    np.testing.assert_allclose(tc.backend.sum(cs), 8192, atol=atol)
    state = np.ones([2, 2])
    ct, cs = qu.measurement_counts(state, format="count_tuple")
    np.testing.assert_allclose(ct.shape[0], 2, atol=atol)
    np.testing.assert_allclose(tc.backend.sum(cs), 8192, atol=atol)
    state = np.array([1.0, 1.0, 0, 0])
    cv = qu.measurement_counts(state)
    np.testing.assert_allclose(tc.backend.shape_tuple(cv), (4,), atol=atol)
    np.testing.assert_allclose(tc.backend.sum(cv), 8192, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_measurement_counts_column_ket(backend):
    c = tc.Circuit(1)
    c.h(0)
    probabilities = qu.measurement_counts(c.state(form="ket"), counts=None)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_extract_from_measure(backend):
    np.testing.assert_allclose(
        qu.spin_by_basis(2, 1), np.array([1, -1, 1, -1]), atol=atol
    )
    state = tc.array_to_tensor(np.array([0.6, 0.4, 0, 0]))
    np.testing.assert_allclose(
        qu.correlation_from_counts([0, 1], state), 0.2, atol=atol
    )
    np.testing.assert_allclose(qu.correlation_from_counts([1], state), 0.2, atol=atol)

    samples_int = tc.array_to_tensor(np.array([0, 0, 3, 3, 3]), dtype="int32")
    r = qu.correlation_from_samples([0, 1], samples_int, n=2)
    np.testing.assert_allclose(r, 1, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_heisenberg_ham(backend):
    g = tc.templates.graphs.Line1D(6)
    h = tc.quantum.heisenberg_hamiltonian(g, sparse=False)
    e, _ = tc.backend.eigh(h)
    np.testing.assert_allclose(e[0], -11.2111, atol=1e-4)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_heisenberg_ham_edge_weight(backend):
    n = 4
    g = tc.templates.graphs.Line1D(n, edge_weight=[0.5, 2.0, -1.0, 0.3])
    c = tc.Circuit(n)
    for i in range(n):
        c.rx(i, theta=0.3 + 0.4 * i)
        c.ry(i, theta=0.7 - 0.2 * i)
    for i in range(n - 1):
        c.cnot(i, i + 1)
    kws = dict(hzz=1.0, hxx=0.6, hyy=-0.4, hz=0.2, hx=0.1, hy=0.3)
    expected = tc.templates.measurements.heisenberg_measurements(c, g, **kws)
    h = tc.quantum.heisenberg_hamiltonian(g, sparse=False, **kws)
    np.testing.assert_allclose(
        tc.templates.measurements.operator_expectation(c, h), expected, atol=1e-5
    )
    h = tc.quantum.heisenberg_hamiltonian(g, sparse=True, **kws)
    np.testing.assert_allclose(
        tc.templates.measurements.sparse_expectation(c, h), expected, atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_reduced_density_from_density(backend):
    n = 6
    w = np.random.normal(size=[2**n]) + 1.0j * np.random.normal(size=[2**n])
    w /= np.linalg.norm(w)
    rho = np.reshape(w, [-1, 1]) @ np.reshape(np.conj(w), [1, -1])
    dm1 = tc.quantum.reduced_density_matrix(w, cut=[0, 2])
    dm2 = tc.quantum.reduced_density_matrix(rho, cut=[0, 2])
    np.testing.assert_allclose(dm1, dm2, atol=1e-5)

    # with p
    n = 5
    w = np.random.normal(size=[2**n]) + 1.0j * np.random.normal(size=[2**n])
    w /= np.linalg.norm(w)
    p = np.random.normal(size=[2**3])
    p = tc.backend.softmax(p)
    p = tc.backend.cast(p, "complex128")
    rho = np.reshape(w, [-1, 1]) @ np.reshape(np.conj(w), [1, -1])
    dm1 = tc.quantum.reduced_density_matrix(w, cut=[1, 2, 3], p=p)
    dm2 = tc.quantum.reduced_density_matrix(rho, cut=[1, 2, 3], p=p)
    np.testing.assert_allclose(dm1, dm2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_subsystem_resolve_dual_args(backend):
    """The new ``subsystem_to_keep``/``subsystems_to_trace_out`` dual arguments
    must agree with the legacy ``cut`` (int = ``list(range(cut))`` = ``[0, cut)``,
    list = explicit sites) and with each other's complement."""
    n = 5
    w = np.random.normal(size=[2**n]) + 1.0j * np.random.normal(size=[2**n])
    w /= np.linalg.norm(w)
    rho = np.reshape(w, [-1, 1]) @ np.reshape(np.conj(w), [1, -1])

    # int cut == list(range(cut)) == [0, cut)
    ref = tc.quantum.reduced_density_matrix(w, cut=2)
    np.testing.assert_allclose(
        ref, tc.quantum.reduced_density_matrix(w, cut=[0, 1]), atol=1e-5
    )
    np.testing.assert_allclose(
        ref,
        tc.quantum.reduced_density_matrix(w, subsystems_to_trace_out=[0, 1]),
        atol=1e-5,
    )
    # keep is the complement of trace-out
    np.testing.assert_allclose(
        ref,
        tc.quantum.reduced_density_matrix(w, subsystem_to_keep=[2, 3, 4]),
        atol=1e-5,
    )
    # same equivalences on the density-matrix path
    np.testing.assert_allclose(
        tc.quantum.reduced_density_matrix(rho, cut=[0, 1]),
        tc.quantum.reduced_density_matrix(rho, subsystem_to_keep=[2, 3, 4]),
        atol=1e-5,
    )

    # entanglement_entropy / mutual_information / reduced_wavefunction agree
    np.testing.assert_allclose(
        tc.quantum.entanglement_entropy(w, cut=2),
        tc.quantum.entanglement_entropy(w, subsystem_to_keep=[2, 3, 4]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.quantum.mutual_information(w, cut=[0, 1]),
        tc.quantum.mutual_information(w, subsystems_to_trace_out=[0, 1]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.numpy(tc.quantum.reduced_wavefunction(w, cut=[0])),
        tc.backend.numpy(
            tc.quantum.reduced_wavefunction(w, subsystem_to_keep=[1, 2, 3, 4])
        ),
        atol=1e-5,
    )


def test_subsystem_resolve_validation_and_conflict():
    w = np.array([1.0, 0, 0, 0], dtype="complex128")

    # both dual args given -> ValueError
    with pytest.raises(ValueError, match="only one of"):
        tc.quantum.reduced_density_matrix(
            w, subsystem_to_keep=[0], subsystems_to_trace_out=[1]
        )

    # neither cut nor a dual arg -> ValueError
    with pytest.raises(ValueError, match="must specify one of"):
        tc.quantum.reduced_density_matrix(w)

    # out-of-range index -> ValueError mentioning the offending value
    with pytest.raises(ValueError, match="4 is out of range"):
        tc.quantum.reduced_density_matrix(w, subsystems_to_trace_out=[4])

    # duplicate index -> ValueError
    with pytest.raises(ValueError, match="duplicated"):
        tc.quantum.reduced_density_matrix(w, subsystems_to_trace_out=[0, 0])

    # cut + new arg both given -> UserWarning, new arg wins, cut ignored
    with pytest.warns(UserWarning, match="take precedence"):
        r = tc.quantum.reduced_density_matrix(
            w, cut=[0], subsystems_to_trace_out=[0, 1]
        )
    np.testing.assert_allclose(
        r,
        tc.quantum.reduced_density_matrix(w, subsystems_to_trace_out=[0, 1]),
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_quoperator_partial_trace_dual_and_validation(backend):
    # build a 2-qubit QuOperator (square) via projector of a QuVector
    n = 2
    c = tc.Circuit(n)
    c.h(0)
    c.cx(0, 1)
    qv = c.get_quvector()
    op = qv.projector()  # square QuOperator over 2 subsystems

    # legacy positional == keyword trace_out
    r1 = op.partial_trace([0]).eval_matrix()
    r2 = op.partial_trace(subsystems_to_trace_out=[0]).eval_matrix()
    r3 = op.partial_trace(subsystem_to_keep=[1]).eval_matrix()
    np.testing.assert_allclose(tc.backend.numpy(r1), tc.backend.numpy(r2), atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(r2), tc.backend.numpy(r3), atol=1e-5)

    # reduced_density dual
    rd1 = qv.reduced_density([0]).eval_matrix()
    rd2 = qv.reduced_density(subsystems_to_trace_out=[0]).eval_matrix()
    rd3 = qv.reduced_density(subsystem_to_keep=[1]).eval_matrix()
    np.testing.assert_allclose(tc.backend.numpy(rd1), tc.backend.numpy(rd2), atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(rd2), tc.backend.numpy(rd3), atol=1e-5)

    # validation
    with pytest.raises(ValueError, match="only one of"):
        op.partial_trace(subsystem_to_keep=[0], subsystems_to_trace_out=[1])
    with pytest.raises(ValueError, match="must specify one of"):
        op.partial_trace()
    with pytest.raises(ValueError, match="out of range"):
        op.partial_trace(subsystems_to_trace_out=[n])
    with pytest.raises(ValueError, match="out of range"):
        qv.reduced_density(subsystems_to_trace_out=[n])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_reduced_density_matrix_quvector_pure_state(backend):
    # P1 regression: reduced_density_matrix on a pure-state QuVector used to
    # IndexError in partial_trace (no in-edges); it must now route through
    # reduced_density (project -> trace) and match the dense path.
    n = 4
    c = tc.Circuit(n)
    c.h(0)
    c.cx(0, 1)
    c.cx(1, 2)
    c.cx(2, 3)
    w = c.wavefunction()
    qv = c.get_quvector()

    dense = tc.quantum.reduced_density_matrix(w, subsystems_to_trace_out=[0, 1])

    # QuVector path (previously crashed)
    r_qv = tc.backend.numpy(
        tc.quantum.reduced_density_matrix(
            qv, subsystems_to_trace_out=[0, 1]
        ).eval_matrix()
    )
    np.testing.assert_allclose(r_qv, dense, atol=1e-5)

    # legacy cut on a QuVector
    r_cut = tc.backend.numpy(
        tc.quantum.reduced_density_matrix(qv, [0, 1]).eval_matrix()
    )
    np.testing.assert_allclose(r_cut, dense, atol=1e-5)

    # QuAdjointVector path
    r_va = tc.backend.numpy(
        tc.quantum.reduced_density_matrix(
            qv.adjoint(), subsystems_to_trace_out=[0, 1]
        ).eval_matrix()
    )
    np.testing.assert_allclose(r_va, dense, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_mutual_information(backend):
    n = 5
    w = np.random.normal(size=[2**n]) + 1.0j * np.random.normal(size=[2**n])
    w /= np.linalg.norm(w)
    rho = np.reshape(w, [-1, 1]) @ np.reshape(np.conj(w), [1, -1])
    dm1 = tc.quantum.mutual_information(w, cut=[1, 2, 3])
    dm2 = tc.quantum.mutual_information(rho, cut=[1, 2, 3])
    np.testing.assert_allclose(dm1, dm2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_expectation_quantum(backend):
    c = tc.Circuit(3)
    c.ry(0, theta=0.4)
    c.cnot(0, 1)
    exp1 = c.expectation([tc.gates.z(), [0]], [tc.gates.z(), [2]], reuse=False)
    qv = c.quvector()
    exp2 = tc.expectation([tc.gates.z(), [0]], [tc.gates.z(), [2]], ket=qv)
    np.testing.assert_allclose(exp1, exp2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_ee(backend):
    c = tc.Circuit(3)
    c.h(0)
    c.cx(0, 1)
    c.cx(1, 2)
    s = c.state()
    np.testing.assert_allclose(
        tc.quantum.entanglement_entropy(s, [0, 1]), np.log(2.0), atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_fwht_matches_reference(backend):
    vector = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.complex64)
    result = tc.backend.numpy(qu._fwht(tc.backend.convert_to_tensor(vector)))
    np.testing.assert_allclose(result, [10.0, -2.0, -4.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_stabilizer_renyi_entropy_known_states(backend):
    stabilizer_state = np.array([1.0, 0.0], dtype=np.complex64)
    t_state = np.array([1.0, np.exp(1j * np.pi / 4)], dtype=np.complex64) / np.sqrt(2)

    np.testing.assert_allclose(
        qu.stabilizer_renyi_entropy(stabilizer_state), 0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        qu.stabilizer_renyi_entropy(t_state), np.log2(4.0 / 3.0), atol=1e-5
    )
    entropy, std = qu.stabilizer_renyi_entropy(
        t_state,
        status=np.array([0.125, 0.375], dtype=np.float32),
        with_std=True,
    )
    np.testing.assert_allclose(entropy, np.log2(4.0 / 3.0), atol=1e-5)
    np.testing.assert_allclose(std, 0.0, atol=1e-7)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_stabilizer_renyi_entropy_matches_brute_force(backend):
    rng = np.random.default_rng(1234)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state = state / np.linalg.norm(state)

    for alpha in (2, 3):
        expected = _brute_force_stabilizer_renyi_entropy(state, alpha)
        result = qu.stabilizer_renyi_entropy(state, alpha=alpha)
        np.testing.assert_allclose(tc.backend.numpy(result), expected, atol=2e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_stabilizer_renyi_entropy_status_sampling(backend):
    rng = np.random.default_rng(5678)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state = state / np.linalg.norm(state)
    dimension = len(state)

    # The status values visit every nonzero x exactly once.  This makes the
    # Monte Carlo estimator equal to the exact result while exercising the
    # external-randomness path.
    status = (np.arange(1, dimension) - 0.25) / (dimension - 1)
    exact = qu.stabilizer_renyi_entropy(state)
    sampled = qu.stabilizer_renyi_entropy(state, status=status)
    np.testing.assert_allclose(
        tc.backend.numpy(sampled), tc.backend.numpy(exact), atol=2e-5
    )
    sampled_with_std, sampled_std = qu.stabilizer_renyi_entropy(
        state, status=status, with_std=True
    )
    np.testing.assert_allclose(
        tc.backend.numpy(sampled_with_std), tc.backend.numpy(exact), atol=2e-5
    )
    assert np.isfinite(tc.backend.numpy(sampled_std))
    assert tc.backend.numpy(sampled_std) >= 0.0


def test_stabilizer_renyi_entropy_jit_and_grad(jaxb):
    state = np.array([1.0, np.exp(1j * np.pi / 4)], dtype=np.complex64) / np.sqrt(2)
    status = np.array([0.125, 0.375, 0.625], dtype=np.float32)

    @partial(tc.backend.jit, static_argnums=())
    def entropy_fn(psi, random_status):
        return qu.stabilizer_renyi_entropy(psi, status=random_status)

    result = entropy_fn(state, status)
    np.testing.assert_allclose(tc.backend.numpy(result), np.log2(4.0 / 3.0), atol=2e-5)

    @partial(tc.backend.jit, static_argnums=())
    def entropy_with_std_fn(psi, random_status):
        return qu.stabilizer_renyi_entropy(psi, status=random_status, with_std=True)

    result_with_std, std = entropy_with_std_fn(state, status)
    np.testing.assert_allclose(
        tc.backend.numpy(result_with_std), np.log2(4.0 / 3.0), atol=2e-5
    )
    assert np.isfinite(tc.backend.numpy(std))

    def differentiable_entropy(theta):
        psi = tc.backend.stack([tc.backend.cos(theta), tc.backend.sin(theta)], axis=0)
        return qu.stabilizer_renyi_entropy(psi)

    gradient = tc.backend.grad(differentiable_entropy)(0.23)
    assert np.isfinite(tc.backend.numpy(gradient))


def test_stabilizer_renyi_entropy_validation(npb):
    with pytest.raises(ValueError, match="alpha"):
        qu.stabilizer_renyi_entropy(np.ones(2), alpha=1)
    with pytest.raises(ValueError, match="rank-one"):
        qu.stabilizer_renyi_entropy(np.ones([2, 2]))
    with pytest.raises(ValueError, match="power of two"):
        qu.stabilizer_renyi_entropy(np.ones(3))
    with pytest.raises(ValueError, match="non-empty rank-one"):
        qu.stabilizer_renyi_entropy(np.ones(2), status=np.ones([1, 0]))
    with pytest.raises(ValueError, match="at least two samples"):
        qu.stabilizer_renyi_entropy(np.ones(2), status=np.ones(1), with_std=True)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_entanglement_entropy_qudit(backend, highp):
    # Non-flat Schmidt coefficients give a non-degenerate reference entropy
    # (neither 0 nor log d), which would mismatch if `dim` were silently
    # dropped and the state reinterpreted as qubits.
    d = 3
    schmidt = np.array([0.6, 0.3, 0.1], dtype="complex128")
    schmidt = schmidt / np.linalg.norm(schmidt)
    ref_entropy = -np.sum(np.abs(schmidt) ** 2 * np.log(np.abs(schmidt) ** 2))

    psi = np.zeros(d * d, dtype="complex128")
    for k in range(d):
        psi[k * d + k] = schmidt[k]

    rho = np.outer(psi, np.conj(psi))

    s_pure = tc.quantum.entanglement_entropy(psi, subsystems_to_trace_out=[0], dim=d)
    s_rho = tc.quantum.entanglement_entropy(rho, subsystems_to_trace_out=[0], dim=d)
    np.testing.assert_allclose(tc.backend.numpy(s_pure), ref_entropy, atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(s_rho), ref_entropy, atol=1e-5)

    np.testing.assert_allclose(
        tc.quantum.entanglement_entropy(psi, subsystem_to_keep=[1], dim=d),
        tc.quantum.entanglement_entropy(psi, subsystems_to_trace_out=[0], dim=d),
        atol=1e-5,
    )

    # int cut means list(range(cut)) = [0, cut)
    np.testing.assert_allclose(
        tc.quantum.entanglement_entropy(psi, cut=1, dim=d),
        tc.quantum.entanglement_entropy(psi, subsystems_to_trace_out=[0], dim=d),
        atol=1e-5,
    )

    # for a pure bipartite state I(A:B) = 2 S(A)
    np.testing.assert_allclose(
        tc.quantum.mutual_information(psi, subsystems_to_trace_out=[0], dim=d),
        2.0 * ref_entropy,
        atol=1e-5,
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_negativity(backend, highp):
    c = tc.DMCircuit(2)
    c.h(0)
    c.cnot(0, 1)
    c.depolarizing(0, px=0.1, py=0.1, pz=0.1)
    dm = c.state()
    np.testing.assert_allclose(
        tc.quantum.log_negativity(dm, [0], base="2"), 0.485427, atol=1e-5
    )
    np.testing.assert_allclose(
        tc.quantum.partial_transpose(tc.quantum.partial_transpose(dm, [0]), [0]),
        dm,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tc.quantum.entanglement_negativity(dm, [1]), 0.2, atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_tenpy2qop(backend):
    """
    Tests the conversion from TeNPy MPO/MPS to TensorCircuit QuOperator.
    This test verifies the numerical correctness against a precisely matched
    Hamiltonian and state vector.
    """
    try:
        from tenpy.models.tf_ising import TFIChain
        from tenpy.networks.mps import MPS
    except ImportError:
        pytest.skip("TeNPy is not installed")

    nwires = 4
    Jx = 1.0
    Bz = -1.0
    model_params = {"L": nwires, "J": Jx, "g": Bz, "bc_MPS": "finite"}
    model = TFIChain(model_params)

    # MPO conversion
    tenpy_mpo = model.H_MPO
    qu_mpo = tc.quantum.tenpy2qop(tenpy_mpo)
    h_actual = qu_mpo.eval_matrix()
    g = tc.templates.graphs.Line1D(nwires, pbc=False)
    h_expected = tc.quantum.heisenberg_hamiltonian(
        g, hzz=0, hxx=-Jx, hyy=0, hz=Bz, hx=0, hy=0, sparse=False, numpy=True
    )
    np.testing.assert_allclose(h_actual, h_expected, atol=1e-5)

    # MPS conversion
    psi_tenpy = MPS.from_product_state(
        model.lat.mps_sites(), [0, 1] * (nwires // 2), bc=model.lat.bc_MPS
    )
    qu_mps = tc.quantum.tenpy2qop(psi_tenpy)
    psi_actual = np.reshape(qu_mps.eval_matrix(), -1)
    psi_expected = np.zeros(2**nwires)
    psi_expected[0b1010] = 1.0
    np.testing.assert_allclose(psi_actual, psi_expected, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_qop2tenpy(backend):
    try:
        from tenpy.networks.mps import MPS
    except ImportError:
        pytest.skip("TeNPy is not installed")
    # MPS conversion
    nwires_mps = 4
    chi_mps = 2
    phys_dim = 2
    mps_tensors = (
        [np.random.rand(1, phys_dim, chi_mps)]
        + [np.random.rand(chi_mps, phys_dim, chi_mps) for _ in range(nwires_mps - 2)]
        + [np.random.rand(chi_mps, phys_dim, 1)]
    )
    mps_nodes = [tn.Node(t) for t in mps_tensors]
    for i in range(nwires_mps - 1):
        mps_nodes[i][2] ^ mps_nodes[i + 1][0]
    qop_mps = tc.QuOperator(
        out_edges=[n[1] for n in mps_nodes],
        in_edges=[],
        ref_nodes=[],
        ignore_edges=[mps_nodes[0][0], mps_nodes[-1][2]],
    )
    tenpy_mps = tc.quantum.qop2tenpy(qop_mps)
    mat = qop_mps.eval_matrix()
    vec_from_qop = np.ravel(mat)
    full_wavefunction_tensor = tenpy_mps.get_theta(0, tenpy_mps.L)
    vec_from_tenpy = np.ravel(full_wavefunction_tensor.to_ndarray())
    np.testing.assert_allclose(vec_from_qop, vec_from_tenpy, atol=1e-5)

    # MPO conversion
    nwires_mpo = 4
    chi_mpo = 3
    t_left = np.random.rand(1, 2, 2, chi_mpo)
    t_bulk = [np.random.rand(chi_mpo, 2, 2, chi_mpo) for _ in range(nwires_mpo - 2)]
    t_right = np.random.rand(chi_mpo, 2, 2, 1)
    mpo_tensors = [t_left] + t_bulk + [t_right]
    mpo_nodes = [tn.Node(t) for t in mpo_tensors]
    for i in range(nwires_mpo - 1):
        mpo_nodes[i][3] ^ mpo_nodes[i + 1][0]
    qop_mpo = tc.QuOperator(
        [n[2] for n in mpo_nodes],
        [n[1] for n in mpo_nodes],
        mpo_nodes,
        [mpo_nodes[0][0], mpo_nodes[-1][3]],
    )
    tenpy_mpo = tc.quantum.qop2tenpy(qop_mpo)
    mat_from_qop = qop_mpo.eval_matrix()

    L = tenpy_mpo.L
    sites = tenpy_mpo.sites
    num_tests = 3

    for _ in range(num_tests):
        random_config = [np.random.randint(0, 2) for _ in range(L)]
        psi = MPS.from_product_state(sites, random_config, bc="finite")

        exp_tenpy = tenpy_mpo.expectation_value(psi)

        psi_vector = psi.get_theta(0, L).to_ndarray().flatten()
        exp_qop = np.real(np.dot(np.conj(psi_vector), np.dot(mat_from_qop, psi_vector)))

        np.testing.assert_allclose(exp_tenpy, exp_qop, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_tenpy_roundtrip(backend):
    try:
        from tenpy.networks.mps import MPS
        from tenpy.networks.mpo import MPO
        from tenpy.networks.site import Site
        from tenpy.linalg.charges import LegCharge
        from tenpy.linalg import np_conserved as npc
    except ImportError:
        pytest.skip("TeNPy is not installed")

    # MPO roundtrip test
    nwires_mpo = 3
    chi_mpo = 4
    phys_dim = 2
    sites = [Site(LegCharge.from_trivial(phys_dim), "q") for _ in range(nwires_mpo)]

    t_left = np.random.rand(1, chi_mpo, phys_dim, phys_dim)
    Ws = [
        npc.Array.from_ndarray(
            t_left,
            labels=["wL", "wR", "p", "p*"],
            legcharges=[LegCharge.from_trivial(s) for s in t_left.shape],
        )
    ]
    for _ in range(nwires_mpo - 2):
        t_bulk = np.random.rand(chi_mpo, chi_mpo, phys_dim, phys_dim)
        Ws.append(
            npc.Array.from_ndarray(
                t_bulk,
                labels=["wL", "wR", "p", "p*"],
                legcharges=[LegCharge.from_trivial(s) for s in t_bulk.shape],
            )
        )
    t_right = np.random.rand(chi_mpo, 1, phys_dim, phys_dim)
    Ws.append(
        npc.Array.from_ndarray(
            t_right,
            labels=["wL", "wR", "p", "p*"],
            legcharges=[LegCharge.from_trivial(s) for s in t_right.shape],
        )
    )
    mpo_original = MPO(sites, Ws, IdL=0, IdR=chi_mpo - 1)

    qop_mpo = tc.quantum.tenpy2qop(mpo_original)
    mpo_roundtrip = tc.quantum.qop2tenpy(qop_mpo)

    assert mpo_original.L == mpo_roundtrip.L

    IdL_rt = mpo_roundtrip.IdL
    IdR_rt = mpo_roundtrip.IdR
    if isinstance(IdL_rt, (list, np.ndarray)):
        IdL_rt = IdL_rt[0] if len(IdL_rt) > 0 else 0
    if isinstance(IdR_rt, (list, np.ndarray)):
        IdR_rt = IdR_rt[0] if len(IdR_rt) > 0 else 0

    for i in range(mpo_original.L):
        tensor_orig = mpo_original.get_W(i).to_ndarray()
        tensor_rt = mpo_roundtrip.get_W(i).to_ndarray()

        if i == 0:
            if tensor_orig.shape[0] < tensor_rt.shape[0]:
                tensor_rt_effective = tensor_rt[IdL_rt : IdL_rt + 1, ...]
            else:
                tensor_rt_effective = tensor_rt
            np.testing.assert_allclose(tensor_orig, tensor_rt_effective, atol=1e-5)
        elif i == mpo_original.L - 1:
            if tensor_orig.shape[1] < tensor_rt.shape[1]:
                tensor_rt_effective = tensor_rt[..., IdR_rt : IdR_rt + 1, :, :]
            else:
                tensor_rt_effective = tensor_rt
            np.testing.assert_allclose(tensor_orig, tensor_rt_effective, atol=1e-5)
        else:
            np.testing.assert_allclose(tensor_orig, tensor_rt, atol=1e-5)

    # MPS roundtrip test
    nwires_mps = 4
    chi_mps = 5
    sites_mps = [Site(LegCharge.from_trivial(phys_dim), "q") for _ in range(nwires_mps)]

    b_left = np.random.rand(1, phys_dim, chi_mps)
    Bs = [
        npc.Array.from_ndarray(
            b_left,
            labels=["vL", "p", "vR"],
            legcharges=[LegCharge.from_trivial(s) for s in b_left.shape],
        )
    ]
    for _ in range(nwires_mps - 2):
        b_bulk = np.random.rand(chi_mps, phys_dim, chi_mps)
        Bs.append(
            npc.Array.from_ndarray(
                b_bulk,
                labels=["vL", "p", "vR"],
                legcharges=[LegCharge.from_trivial(s) for s in b_bulk.shape],
            )
        )
    b_right = np.random.rand(chi_mps, phys_dim, 1)
    Bs.append(
        npc.Array.from_ndarray(
            b_right,
            labels=["vL", "p", "vR"],
            legcharges=[LegCharge.from_trivial(s) for s in b_right.shape],
        )
    )

    SVs = [np.ones([1])]
    for B in Bs[:-1]:
        sv_dim = B.get_leg("vR").ind_len
        SVs.append(np.ones(sv_dim))
    SVs.append(np.ones([1]))

    mps_original = MPS(sites_mps, Bs, SVs)

    qop_mps = tc.quantum.tenpy2qop(mps_original)
    mps_roundtrip = tc.quantum.qop2tenpy(qop_mps)

    assert mps_original.L == mps_roundtrip.L
    for i in range(mps_original.L):
        tensor_orig = mps_original.get_B(i, form="B").to_ndarray()
        tensor_rt = mps_roundtrip.get_B(i, form="B").to_ndarray()
        np.testing.assert_allclose(tensor_orig, tensor_rt, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_quimb2qop(backend):
    qtb = import_quimb("quimb.tensor.tensor_builder")
    nwires = 6
    qb_mpo = qtb.MPO_ham_ising(nwires, 4, 2, cyclic=True)
    qu_mpo = tc.quantum.quimb2qop(qb_mpo)
    h1 = qu_mpo.eval_matrix()
    g = tc.templates.graphs.Line1D(nwires, pbc=True)
    h2 = tc.quantum.heisenberg_hamiltonian(
        g, hzz=1, hxx=0, hyy=0, hz=0, hx=-1, hy=0, sparse=False, numpy=True
    )
    np.testing.assert_allclose(h1, h2, atol=1e-5)

    # in out edge order test
    builder = qtb.SpinHam1D()
    builder += 1, "Y"
    builder += 1, "X"
    H = builder.build_mpo(3)
    h = tc.quantum.quimb2qop(H)
    m1 = h.eval_matrix()
    g = tc.templates.graphs.Line1D(3, pbc=False)
    m2 = tc.quantum.heisenberg_hamiltonian(
        g, hzz=0, hxx=0, hyy=0, hz=0, hy=0.5, hx=0.5, sparse=False, numpy=True
    )
    np.testing.assert_allclose(m1, m2, atol=1e-5)

    s1 = qtb.MPS_rand_state(3, 4)
    s2 = tc.quantum.quimb2qop(s1)
    m1 = s1.to_dense()
    m2 = s2.eval_matrix()
    np.testing.assert_allclose(m1, m2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_qop2quimb(backend):
    import_quimb("quimb.tensor")

    # MPO Conversion
    nwires_mpo = 4
    chi_mpo = 3
    phys_dim = 2

    t_left = np.random.rand(1, phys_dim, phys_dim, chi_mpo)
    t_bulk = [
        np.random.rand(chi_mpo, phys_dim, phys_dim, chi_mpo)
        for _ in range(nwires_mpo - 2)
    ]
    t_right = np.random.rand(chi_mpo, phys_dim, phys_dim, 1)
    mpo_tensors = [t_left] + t_bulk + [t_right]
    mpo_nodes = [tn.Node(t) for t in mpo_tensors]

    for i in range(nwires_mpo - 1):
        mpo_nodes[i][3] ^ mpo_nodes[i + 1][0]

    qop_mpo = tc.QuOperator(
        out_edges=[n[2] for n in mpo_nodes],
        in_edges=[n[1] for n in mpo_nodes],
        ref_nodes=mpo_nodes,
        ignore_edges=[mpo_nodes[0][0], mpo_nodes[-1][3]],
    )

    quimb_mpo = tc.quantum.qop2quimb(qop_mpo)

    mat_from_qop = qop_mpo.eval_matrix()

    ket_inds_mpo = [f"k{i}" for i in range(nwires_mpo)]
    bra_inds_mpo = [f"b{i}" for i in range(nwires_mpo)]
    mat_from_quimb = quimb_mpo.to_dense(ket_inds_mpo, bra_inds_mpo)

    np.testing.assert_allclose(mat_from_qop, mat_from_quimb, atol=1e-5)

    # MPS Conversion
    nwires_mps = 5
    chi_mps = 8

    mps_tensors = (
        [np.random.rand(1, phys_dim, chi_mps)]
        + [np.random.rand(chi_mps, phys_dim, chi_mps) for _ in range(nwires_mps - 2)]
        + [np.random.rand(chi_mps, phys_dim, 1)]
    )
    mps_nodes = [tn.Node(t) for t in mps_tensors]

    for i in range(nwires_mps - 1):
        mps_nodes[i][2] ^ mps_nodes[i + 1][0]

    qop_mps = tc.QuOperator(
        out_edges=[n[1] for n in mps_nodes],
        in_edges=[],
        ref_nodes=mps_nodes,
        ignore_edges=[mps_nodes[0][0], mps_nodes[-1][2]],
    )

    quimb_mps = tc.quantum.qop2quimb(qop_mps)

    mat_from_qop = qop_mps.eval_matrix()
    vec_from_qop = np.ravel(mat_from_qop)

    ket_inds_mps = [f"k{i}" for i in range(nwires_mps)]
    vec_from_quimb = np.ravel(quimb_mps.to_dense(ket_inds_mps))

    atol = 5e-5 if tc.backend.name == "jax" else 1e-5
    np.testing.assert_allclose(vec_from_qop, vec_from_quimb, atol=atol)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_quimb_roundtrip(backend):
    qtn = import_quimb("quimb.tensor")
    # MPO roundtrip test
    nwires_mpo = 4
    mpo_original = qtn.MPO_ham_ising(nwires_mpo)
    qop_mpo = tc.quantum.quimb2qop(mpo_original)
    mpo_roundtrip = tc.quantum.qop2quimb(qop_mpo)
    ket_inds = [f"k{i}" for i in range(nwires_mpo)]
    bra_inds = [f"b{i}" for i in range(nwires_mpo)]
    mat_original = mpo_original.to_dense(ket_inds, bra_inds)
    mat_roundtrip = mpo_roundtrip.to_dense(ket_inds, bra_inds)
    np.testing.assert_allclose(mat_original, mat_roundtrip, atol=1e-5)

    # MPS roundtrip test
    nwires_mps = 5
    bond_dim = 8
    mps_original = qtn.MPS_rand_state(nwires_mps, bond_dim)
    mps_original.normalize()
    qop_mps = tc.quantum.quimb2qop(mps_original)
    mps_roundtrip = tc.quantum.qop2quimb(qop_mps)
    ket_inds_mps = [f"k{i}" for i in range(nwires_mps)]
    vec_original = np.ravel(mps_original.to_dense(ket_inds_mps))
    vec_roundtrip = np.ravel(mps_roundtrip.to_dense(ket_inds_mps))
    np.testing.assert_allclose(
        abs(np.vdot(vec_original, vec_roundtrip)), 1.0, atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_tn2qop(backend):
    nwires = 6
    dtype = np.complex64

    # MPO test
    Jx = np.array([1.0 for _ in range(nwires - 1)])
    Bz = np.array([-1.0 for _ in range(nwires)])
    tn_mpo = tn.matrixproductstates.mpo.FiniteTFI(Jx, Bz, dtype=dtype)
    qu_mpo = tc.quantum.tn2qop(tn_mpo)
    h1 = qu_mpo.eval_matrix()
    g = tc.templates.graphs.Line1D(nwires, pbc=False)
    h2 = tc.quantum.heisenberg_hamiltonian(
        g, hzz=0, hxx=1, hyy=0, hz=1, hx=0, hy=0, sparse=False, numpy=True
    )
    np.testing.assert_allclose(h1, h2, atol=1e-5)

    # MPS test
    mps_tensors = []
    bond_dim = 1
    phys_dim = 2

    first_tensor = np.zeros((phys_dim, bond_dim), dtype=dtype)
    first_tensor[0, 0] = 1.0
    mps_tensors.append(first_tensor)

    for _ in range(nwires - 2):
        middle_tensor = np.zeros((bond_dim, phys_dim, bond_dim), dtype=dtype)
        middle_tensor[0, 0, 0] = 1.0
        mps_tensors.append(middle_tensor)

    if nwires > 1:
        last_tensor = np.zeros((bond_dim, phys_dim), dtype=dtype)
        last_tensor[0, 0] = 1.0
        mps_tensors.append(last_tensor)

    mps_tensors = [np.array(t, dtype=dtype) for t in mps_tensors]

    tn_mps = tn.FiniteMPS(mps_tensors, canonicalize=False)

    # turn to QuOperator
    qu_mps = tc.quantum.tn2qop(tn_mps)
    assert qu_mps.is_vector()
    assert len(qu_mps.out_edges) == nwires
    assert len(qu_mps.in_edges) == 0
    state_tensor = qu_mps.eval()
    state_vector = np.ravel(state_tensor)
    norm = tc.backend.norm(state_vector)
    np.testing.assert_allclose(norm, 1.0, atol=1e-5)
    expected_state = np.zeros(2**nwires, dtype=dtype)
    expected_state[0] = 1.0

    np.testing.assert_allclose(state_vector, expected_state, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_qop2tn(backend):
    nwires = 4
    chi = 5
    phys_dim = 2
    dtype = np.complex64

    # MPO conversion test
    tensors_mpo_tc = [np.random.rand(1, chi, phys_dim, phys_dim).astype(dtype)]
    for _ in range(nwires - 2):
        tensors_mpo_tc.append(
            np.random.rand(chi, chi, phys_dim, phys_dim).astype(dtype)
        )
    tensors_mpo_tc.append(np.random.rand(chi, 1, phys_dim, phys_dim).astype(dtype))

    nodes_mpo_tc = [tn.Node(t) for t in tensors_mpo_tc]
    for i in range(nwires - 1):
        nodes_mpo_tc[i][1] ^ nodes_mpo_tc[i + 1][0]

    qop_mpo = tc.QuOperator(
        out_edges=[n[3] for n in nodes_mpo_tc],
        in_edges=[n[2] for n in nodes_mpo_tc],
        ref_nodes=nodes_mpo_tc,
        ignore_edges=[nodes_mpo_tc[0][0], nodes_mpo_tc[-1][1]],
    )

    tn_mpo_rt = tc.quantum.qop2tn(qop_mpo)
    qop_mpo_rt = tc.quantum.tn2qop(tn_mpo_rt)

    mat_original = qop_mpo.eval_matrix()
    mat_roundtrip = qop_mpo_rt.eval_matrix()
    np.testing.assert_allclose(mat_original, mat_roundtrip, atol=1e-5)

    # MPS conversion test
    tensors_mps_tc = [np.random.rand(1, phys_dim, chi).astype(dtype)]
    for _ in range(nwires - 2):
        tensors_mps_tc.append(np.random.rand(chi, phys_dim, chi).astype(dtype))
    tensors_mps_tc.append(np.random.rand(chi, phys_dim, 1).astype(dtype))

    nodes_mps_tc = [tn.Node(t) for t in tensors_mps_tc]
    for i in range(nwires - 1):
        nodes_mps_tc[i][2] ^ nodes_mps_tc[i + 1][0]

    qop_mps = tc.QuOperator(
        out_edges=[n[1] for n in nodes_mps_tc],
        in_edges=[],
        ref_nodes=nodes_mps_tc,
        ignore_edges=[nodes_mps_tc[0][0], nodes_mps_tc[-1][2]],
    )

    tn_mps_rt = tc.quantum.qop2tn(qop_mps)
    qop_mps_rt = tc.quantum.tn2qop(tn_mps_rt)

    vec_original = np.ravel(qop_mps.eval_matrix())
    vec_roundtrip = np.ravel(qop_mps_rt.eval_matrix())

    vec_original = vec_original / np.linalg.norm(vec_original)
    vec_roundtrip = vec_roundtrip / np.linalg.norm(vec_roundtrip)

    overlap = abs(np.vdot(vec_original, vec_roundtrip))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_tn_roundtrip(backend):
    # MPO roundtrip test
    nwires_mpo = 4
    dtype = np.complex64

    Jx = np.array([1.0 for _ in range(nwires_mpo - 1)])
    Bz = np.array([-1.0 for _ in range(nwires_mpo)])
    tn_mpo_original = tn.matrixproductstates.mpo.FiniteTFI(Jx, Bz, dtype=dtype)

    qop_mpo = tc.quantum.tn2qop(tn_mpo_original)
    tn_mpo_roundtrip = tc.quantum.qop2tn(qop_mpo)

    qop_mpo_original = tc.quantum.tn2qop(tn_mpo_original)
    qop_mpo_roundtrip = tc.quantum.tn2qop(tn_mpo_roundtrip)

    mat_original = qop_mpo_original.eval_matrix()
    mat_roundtrip = qop_mpo_roundtrip.eval_matrix()

    np.testing.assert_allclose(mat_original, mat_roundtrip, atol=1e-5)

    # MPS roundtrip test
    nwires_mps = 4
    chi_mps = 2
    phys_dim = 2

    mps_tensors = (
        [np.random.rand(1, phys_dim, chi_mps).astype(dtype)]
        + [
            np.random.rand(chi_mps, phys_dim, chi_mps).astype(dtype)
            for _ in range(nwires_mps - 2)
        ]
        + [np.random.rand(chi_mps, phys_dim, 1).astype(dtype)]
    )

    tn_mps_original = tn.FiniteMPS(mps_tensors, canonicalize=False)
    qop_mps = tc.quantum.tn2qop(tn_mps_original)
    tn_mps_roundtrip = tc.quantum.qop2tn(qop_mps)

    qop_mps_original = tc.quantum.tn2qop(tn_mps_original)
    qop_mps_roundtrip = tc.quantum.tn2qop(tn_mps_roundtrip)

    vec_original = np.ravel(qop_mps_original.eval_matrix())
    vec_roundtrip = np.ravel(qop_mps_roundtrip.eval_matrix())

    vec_original = vec_original / np.linalg.norm(vec_original)
    vec_roundtrip = vec_roundtrip / np.linalg.norm(vec_roundtrip)

    overlap = abs(np.vdot(vec_original, vec_roundtrip))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_counts_2(backend):
    z0 = tc.backend.convert_to_tensor(np.array([0.1, 0, -0.3, 0]))
    x, y = tc.quantum.count_d2s(z0)
    print(x, y)
    np.testing.assert_allclose(x, np.array([0, 2]))
    np.testing.assert_allclose(y, np.array([0.1, -0.3]))
    z = tc.quantum.count_s2d((x, y), 2)
    np.testing.assert_allclose(z, z0)
    x, y = qu.count_d2s(z0, eps=1.0)
    assert x.shape == y.shape == (0,)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_measurement_results(backend):
    n = 4
    w = tc.backend.ones([2**n])
    r = tc.quantum.measurement_results(w, counts=9, format="sample_bin", jittable=True)
    assert tc.backend.shape_tuple(r) == (9, n)
    print(r)
    r = tc.quantum.measurement_results(w, counts=9, format="sample_int", jittable=True)
    assert tc.backend.shape_tuple(r) == (9,)
    print(r)
    for c in (9, -9):
        r = tc.quantum.measurement_results(
            w, counts=c, format="count_vector", jittable=True
        )
        assert tc.backend.shape_tuple(r) == (2**n,)
        print(r)
        expected_total = 9 if c > 0 else 1
        r = tc.quantum.measurement_results(w, counts=c, format="count_tuple")
        assert isinstance(r, tuple) and len(r) == 2
        indices, values = r
        assert tc.backend.shape_tuple(indices) == tc.backend.shape_tuple(values)
        np.testing.assert_allclose(tc.backend.sum(values), expected_total, atol=1e-5)
        r = tc.quantum.measurement_results(
            w, counts=c, format="count_dict_bin", jittable=True
        )
        assert isinstance(r, dict) and len(r) > 0
        assert all(isinstance(k, str) and len(k) == n for k in r.keys())
        np.testing.assert_allclose(sum(r.values()), expected_total, atol=1e-5)
        r = tc.quantum.measurement_results(
            w, counts=c, format="count_dict_int", jittable=True
        )
        assert isinstance(r, dict) and len(r) > 0
        assert all(isinstance(k, int) and 0 <= k < 2**n for k in r.keys())
        np.testing.assert_allclose(sum(r.values()), expected_total, atol=1e-5)


def test_ps2xyz():
    xyz = {"x": [1], "z": [2]}
    assert tc.quantum.xyz2ps(xyz) == [0, 1, 3]
    assert tc.quantum.xyz2ps(xyz, 6) == [0, 1, 3, 0, 0, 0]
    xyz.update({"y": []})
    assert tc.quantum.ps2xyz([0, 1, 3]) == xyz
    assert tc.quantum.ps2xyz([0, 1, 3, 0]) == xyz


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_reduced_wavefunction(backend):
    c = tc.Circuit(3)
    c.h(0)
    c.cnot(0, 1)
    r = c.cond_measure(0)
    s = c.state()
    s1 = tc.quantum.reduced_wavefunction(s, [0, 2], [r, 0])
    if tc.backend.cast(r, tc.rdtypestr) < 0.5:
        np.testing.assert_allclose(s1, np.array([1, 0]), atol=1e-5)
    else:
        np.testing.assert_allclose(s1, np.array([0, 1]), atol=1e-5)

    c = tc.Circuit(3)
    c.h(0)
    c.cnot(0, 1)
    s = c.state()
    s1 = tc.quantum.reduced_wavefunction(s, [2], [0])

    c1 = tc.Circuit(2)
    c1.h(0)
    c1.cnot(0, 1)
    np.testing.assert_allclose(s1, c1.state(), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_u1_mask(backend):
    g = tc.templates.graphs.Line1D(8)
    sumz = tc.quantum.heisenberg_hamiltonian(g, hzz=0, hxx=0, hyy=0, hz=1)
    for i in range(9):
        s = tc.quantum.u1_mask(8, i)
        s /= tc.backend.norm(s)
        c = tc.Circuit(8, inputs=s)
        zexp = tc.templates.measurements.operator_expectation(c, sumz)
        np.testing.assert_allclose(zexp, 8 - 2 * i, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_u1_project(backend):
    c = tc.Circuit(8)
    c.x([0, 2, 4])
    c.exp1(0, 1, unitary=tc.gates._swap_matrix, theta=0.6)
    s = c.state()
    s1 = tc.quantum.u1_project(s, 8, 3)
    assert s1.shape[-1] == 56
    np.testing.assert_allclose(tc.quantum.u1_enlarge(s1, 8, 3), s)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_sample_int2bin(backend):
    for n, dim in [(3, 2), (3, 3), (4, 5), (4, 10), (5, 36)]:
        trials = 10
        max_val = dim**n
        samples = np.random.randint(0, max_val, size=trials)

        digits = np.asarray(tc.quantum.sample_int2bin(samples, n=n, dim=dim))
        print(digits)

        assert digits.shape == (trials, n)

        assert digits.min() >= 0 and digits.max() < dim

        weights = dim ** np.arange(n - 1, -1, -1)
        recon = (digits * weights).sum(axis=1)
        assert np.array_equal(recon, samples)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_count_s2d(backend):
    cases = [
        (3, None, [0, 3, 7], [5, 2, 1]),
        (2, 3, [0, 1, 8], [1, 2, 3]),
        (3, 5, [0, 57, 124], [4, 1, 6]),
        (2, 10, [7, 42, 99], [2, 5, 1]),
        (2, 36, [0, 35, 1295], [9, 8, 7]),
    ]

    for n, dim, idx, cnt in cases:
        D = 2 if dim is None else dim
        size = D**n

        s_indices = np.asarray(idx, dtype=np.int64)
        s_counts_i = np.asarray(cnt, dtype=np.int64)

        dense_i = np.asarray(
            tc.quantum.count_s2d((s_indices, s_counts_i), n=n, dim=dim)
        )
        print("int case:", n, dim, dense_i)

        assert dense_i.shape == (size,)
        expected_i = np.zeros(size, dtype=np.int64)
        expected_i[s_indices] = s_counts_i
        np.testing.assert_array_equal(dense_i, expected_i)

        s_counts_f = np.asarray(cnt, dtype=np.float32)
        dense_f = np.asarray(
            tc.quantum.count_s2d((s_indices, s_counts_f), n=n, dim=dim)
        )
        print("float case:", n, dim, dense_f)

        assert dense_f.shape == (size,)
        assert dense_f.dtype == np.float32
        expected_f = np.zeros(size, dtype=np.float32)
        expected_f[s_indices] = s_counts_f
        np.testing.assert_array_equal(dense_f, expected_f)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_count_vector_keeps_highest_bin(backend):
    s = tc.backend.convert_to_tensor(np.array([7, 7, 0], dtype=np.int32))
    expected = np.array([1, 0, 0, 0, 0, 0, 0, 2])
    r = tc.quantum.sample2all(s, 3, format="count_vector", jittable=True)
    np.testing.assert_array_equal(tc.backend.numpy(r), expected)
    r = tc.quantum.count_s2d(tc.quantum.sample2count(s, 3, jittable=True), 3)
    np.testing.assert_array_equal(tc.backend.numpy(r), expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_sample2all_formats(backend):
    for n, dim in [(3, 2), (2, 3)]:
        s = np.array([0, dim**n - 1, 4, dim**n - 1, 4, 4])
        digits = np.array(
            [[v // dim ** (n - 1 - j) % dim for j in range(n)] for v in s]
        )
        labels = ["".join(str(d) for d in row) for row in digits]
        for dtype in [np.int32, np.int64]:
            st = tc.backend.convert_to_tensor(s.astype(dtype))
            r = tc.quantum.sample2all(st, n, format="sample_bin", dim=dim)
            np.testing.assert_array_equal(tc.backend.numpy(r), digits)
            r = tc.quantum.sample2all(st, n, format="count_vector", dim=dim)
            np.testing.assert_array_equal(
                tc.backend.numpy(r), np.bincount(s, minlength=dim**n)
            )
            r = tc.quantum.sample2all(st, n, format="count_dict_bin", dim=dim)
            assert r == {k: labels.count(k) for k in labels}


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_sample2all_large_n_count_dict(backend):
    s = np.array([[0] * 33 + [1], [1] * 34, [0] * 33 + [1]], dtype=np.int32)
    r = tc.quantum.sample2all(
        tc.backend.convert_to_tensor(s), 34, format="count_dict_bin"
    )
    assert r == {"0" * 33 + "1": 2, "1" * 34: 1}


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_sample_bin2int(backend):
    for n, dim in [(3, 2), (3, 3), (4, 5), (4, 10), (5, 36)]:
        trials = 10
        digits = np.random.randint(0, dim, size=(trials, n))
        ints = np.asarray(tc.quantum.sample_bin2int(digits, n=n, dim=dim))

        assert ints.shape == (trials,)
        weights = dim ** np.arange(n - 1, -1, -1)
        expected = (digits * weights).sum(axis=1)
        np.testing.assert_array_equal(ints, expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("grouped", [False, True])
def test_PauliStringSum2MVP(backend, grouped):
    # Test 1: Compare with PauliStringSum2Dense for random Hamiltonian
    n = 4
    structures = [
        [1, 0, 0, 0],  # X0
        [0, 0, 3, 0],  # Z2
        [3, 3, 0, 0],  # Z0 Z1
        [1, 2, 0, 0],  # X0 Y1
        [0, 2, 2, 3],  # Y1 Y2 Z3
        [2, 0, 0, 0],  # Y0 shares the X0 flip
        [1, 0, 3, 0],  # X0 Z2 shares the X0 flip
        [1, 0, 3, 0],  # repeated Walsh frequency
    ]
    weights = [0.5, -0.3, 1.2, 0.7, -0.9, 0.2j, -0.4, 0.15 - 0.2j]

    mvp = qu.PauliStringSum2MVP(structures, weights, grouped=grouped)
    H_dense = qu.PauliStringSum2Dense(structures, weights)

    psi = np.random.randn(2**n) + 1j * np.random.randn(2**n)
    psi = tc.backend.cast(tc.backend.convert_to_tensor(psi), "complex64")

    result_mvp = mvp(psi)
    result_dense = tc.backend.tensordot(H_dense, psi, axes=1)

    np.testing.assert_allclose(result_mvp, result_dense, atol=1e-5)

    # Test 2: Non-flat input (shape [2]*n)
    psi_nd = tc.backend.reshape(psi, (2,) * n)
    result_mvp_nd = mvp(psi_nd)
    np.testing.assert_allclose(
        tc.backend.reshape(result_mvp_nd, (-1,)), result_dense, atol=1e-5
    )

    # Test 3: Empty structures
    mvp_empty = qu.PauliStringSum2MVP([], [], grouped=grouped)
    result_empty = mvp_empty(psi)
    np.testing.assert_allclose(result_empty, tc.backend.zeros_like(psi), atol=1e-5)

    # Test 4: Identity-only term
    structures_id = [[0, 0, 0]]
    weights_id = [2.0]
    mvp_id = qu.PauliStringSum2MVP(structures_id, weights_id, grouped=grouped)
    psi3 = np.array([1.0, 0, 0, 0, 0, 0, 0, 1.0]) + 0j
    psi3 = tc.backend.convert_to_tensor(psi3)
    result_id = mvp_id(psi3)
    np.testing.assert_allclose(result_id, 2.0 * psi3, atol=1e-5)


def test_PauliStringSum2MVP_dynamic_weights(jaxb):
    K = tc.backend
    words = [[1, 0, 0], [2, 0, 3], [2, 0, 3], [0, 3, 0]]
    mvp = qu.PauliStringSum2MVP(words)
    psi = K.convert_to_tensor(np.arange(8) / 7 + 0.1j, dtype=tc.dtypestr)
    terms = K.stack([qu.PauliStringSum2Dense([word], [1.0]) @ psi for word in words])

    def loss(weights):
        output = mvp(psi, weights)
        return K.real(K.sum(K.conj(output) * output))

    value_and_grad = K.jit(K.value_and_grad(loss))
    for weights in [[0.3, -0.7, 0.2, 1.0], [1.0, 0.4, -0.2, -0.1]]:
        w = K.convert_to_tensor(weights, dtype=tc.rdtypestr)
        value, grad = value_and_grad(w)
        expected = K.cast(w, tc.dtypestr) @ terms
        np.testing.assert_allclose(mvp(psi, w), expected, atol=1e-6)
        np.testing.assert_allclose(value, K.norm(expected) ** 2, atol=1e-6)
        np.testing.assert_allclose(
            grad, 2 * K.real(terms @ K.conj(expected)), atol=1e-6
        )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_Lindblad2PauliStringSum(backend, highp):
    K = tc.backend
    h_words, h_weights = [[2, 0], [1, 2], [0, 2], [0, 0]], [0.3, -0.2, 0.4, 1.0]
    jumps = [
        ([[0, 0], [1, 2], [2, 1], [3, 3], [1, 2]], [0.1j, 0.2, 0.3j, -0.4, 0.1]),
        ([[1, 0], [2, 0], [0, 1], [0, 2]], [0.2, 0.2j, 0.3, 0.3j]),
    ]
    rho = K.convert_to_tensor(
        np.arange(16).reshape(4, 4) / 16 + 0.1j, dtype=tc.dtypestr
    )
    for hs, hw in [(h_words, h_weights), ([], [])]:
        structures, weights = qu.Lindblad2PauliStringSum((hs, hw), jumps=jumps)
        assert len(structures) == len(set(map(tuple, structures)))
        h = (
            qu.PauliStringSum2Dense(hs, hw)
            if hs
            else K.zeros((4, 4), dtype=tc.dtypestr)
        )
        expected = -1j * (h @ rho - rho @ h)
        for words, coefficients in jumps:
            c = qu.PauliStringSum2Dense(words, coefficients)
            cd = K.adjoint(c)
            expected = expected + c @ rho @ cd - 0.5 * (cd @ c @ rho + rho @ cd @ c)
        actual = qu.PauliStringSum2MVP(structures, weights)(K.reshape(rho, [-1]))
        np.testing.assert_allclose(
            K.numpy(actual), K.numpy(K.reshape(expected, [-1])), atol=1e-12, rtol=0
        )
    structures, weights = qu.Lindblad2PauliStringSum(([], []))
    np.testing.assert_allclose(
        qu.PauliStringSum2MVP(structures, weights)(rho), K.zeros_like(rho)
    )


def test_Lindblad2PauliStringSum_invalid_inputs(npb):
    with pytest.raises(ValueError, match="one weight per Pauli string"):
        qu.Lindblad2PauliStringSum(([[3]], []))
    with pytest.raises(ValueError, match="one weight per Pauli string"):
        qu.Lindblad2PauliStringSum(([], []), jumps=[([[1]], [0.5, 1.0])])
    with pytest.raises(ValueError, match="use codes"):
        qu.Lindblad2PauliStringSum(([[4]], [1.0]))


def test_PauliStringSum2MVP_diagonal_dtype(npb):
    # the MVP computes in the global dtype, so a real input with a complex
    # weight on a merged Z/I term still gives the complex result
    mvp = qu.PauliStringSum2MVP([[0], [3]], [1j, 1.0])
    np.testing.assert_allclose(mvp(np.array([1.0, 2.0])), [1 + 1j, -2 + 2j])


def test_PauliStringSum2MVP_weight_dtype(tfb):
    # off-diagonal weights also follow the global dtype, so tensors of another
    # precision do not clash with the converted input
    w = tc.backend.cast(tc.backend.convert_to_tensor(0.5), "complex128")
    psi = tc.backend.cast(tc.backend.convert_to_tensor([1.0, 2.0]), "complex128")
    np.testing.assert_allclose(qu.PauliStringSum2MVP([[1]], [w])(psi), [1.0, 0.5])


def test_PauliStringSum2MVP_torch_weight_grad(torchb):
    import torch

    w = torch.tensor([0.7, 0.3], requires_grad=True)
    mvp = qu.PauliStringSum2MVP([[3, 0], [1, 3]], [w[0], w[1]])
    psi = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.complex64)
    torch.real(mvp(psi)).sum().backward()
    # Z0 gives [1, 2, -3, -4]; X0 Z1 gives [3, -4, 1, -2]
    np.testing.assert_allclose(w.grad.numpy(), [-4.0, -2.0], atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_count_vector2dict(backend):
    for n, dim in [(3, 2), (3, 3), (4, 5), (3, 10), (3, 16), (2, 36)]:
        size = dim**n
        counts_np = np.random.randint(0, 7, size=size, dtype=np.int64)
        counts = tc.backend.convert_to_tensor(counts_np)

        out_int = tc.quantum.count_vector2dict(counts, n=n, key="int", dim=dim)
        assert isinstance(out_int, dict)
        assert len(out_int) == size
        for i in range(size):
            assert out_int[i] == int(counts_np[i])

        out_bin = tc.quantum.count_vector2dict(counts, n=n, key="bin", dim=dim)
        assert isinstance(out_bin, dict)
        assert len(out_bin) == size
        expected_keys = [np.base_repr(i, base=dim).zfill(n) for i in range(size)]
        assert set(out_bin.keys()) == set(expected_keys)
        for i, k in enumerate(expected_keys):
            assert out_bin[k] == int(counts_np[i])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_count_tuple2dict(backend):
    for n, dim in [(3, 2), (3, 3), (2, 5), (3, 10), (2, 16), (2, 36)]:
        size = dim**n
        indices = np.random.choice(size, size=min(5, size), replace=False)
        counts = np.random.randint(1, 10, size=len(indices))

        idx_tensor = tc.backend.cast(tc.backend.convert_to_tensor(indices), "int64")
        cnt_tensor = tc.backend.cast(tc.backend.convert_to_tensor(counts), "int64")
        count_tuple = (idx_tensor, cnt_tensor)

        out_int = tc.quantum.count_tuple2dict(count_tuple, n=n, key="int", dim=dim)
        assert isinstance(out_int, dict)
        assert set(out_int.keys()) == set(indices)
        for i, c in zip(indices, counts):
            assert out_int[int(i)] == int(c)

        out_bin = tc.quantum.count_tuple2dict(count_tuple, n=n, key="bin", dim=dim)
        assert isinstance(out_bin, dict)
        expected_keys = [np.base_repr(int(i), base=dim).zfill(n) for i in indices]
        assert set(out_bin.keys()) == set(expected_keys)
        for k, c in zip(expected_keys, counts):
            assert out_bin[k] == int(c)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("double_precision", [False, True])
def test_fidelity_psd_values(backend, double_precision, request):
    if double_precision:
        request.getfixturevalue("highp")
    rng = np.random.default_rng(0)
    unitary, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    other, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    pure = np.outer(unitary[:, 0], unitary[:, 0].conj())
    left = unitary[:, :2] * np.sqrt([0.7, 0.3])
    right = other[:, :3] * np.sqrt([0.5, 0.3, 0.2])
    mixed_reference = np.linalg.svd(left.conj().T @ right, compute_uv=False).sum() ** 2
    tolerance = 4e-8 if double_precision else 7e-4
    cases = [
        (pure, pure, 1.0, 2e-12 if double_precision else 3e-6),
        (left @ left.conj().T, right @ right.conj().T, mixed_reference, tolerance),
    ]
    for rho, sigma, reference, atol in cases:
        a, b = tc.array_to_tensor(rho), tc.array_to_tensor(sigma)
        for evaluate in (qu.fidelity, tc.backend.jit(qu.fidelity)):
            np.testing.assert_allclose(
                tc.backend.numpy(evaluate(a, b)), reference, rtol=0, atol=atol
            )


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb"), lf("torchb")])
def test_fidelity_diagonal_limits(backend, highp):
    for p, q in [
        ([1, 0, 0, 0], [0, 1, 0, 0]),
        ([0.5, 0.5, 0, 0], [0.25] * 4),
        ([1 - 1e-12, 1e-12, 0, 0], [0, 1, 0, 0]),
    ]:
        expected = np.sum(np.sqrt(np.array(p) * np.array(q))) ** 2
        result = qu.fidelity(
            tc.array_to_tensor(np.diag(p)), tc.array_to_tensor(np.diag(q))
        )
        np.testing.assert_allclose(
            tc.backend.numpy(result), expected, rtol=2e-6, atol=1e-15
        )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("double_precision", [False, True])
def test_fidelity_pure_gradient(backend, double_precision, request):
    if double_precision:
        request.getfixturevalue("highp")
    K = tc.backend
    sigma = tc.array_to_tensor(np.diag([1.0, 0.0, 0.0]))
    theta = K.convert_to_tensor(np.array(0.3, dtype=tc.rdtypestr))

    def state(parameter):
        amplitudes = K.cast(
            K.stack([K.cos(parameter), K.sin(parameter), parameter * 0]),
            tc.dtypestr,
        )
        return K.reshape(amplitudes, (3, 1)) @ K.reshape(K.conj(amplitudes), (1, 3))

    for swap in (False, True):

        def loss(parameter):
            rho = state(parameter)
            return qu.fidelity(sigma, rho) if swap else qu.fidelity(rho, sigma)

        derivative = K.grad(loss)
        for evaluate in (derivative, K.jit(derivative)):
            np.testing.assert_allclose(
                K.numpy(evaluate(theta)),
                -np.sin(0.6),
                atol=3e-7 if double_precision else 1e-3,
            )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
def test_fidelity_degenerate_gradient(backend, highp):
    K = tc.backend
    sigma = tc.array_to_tensor(np.diag([0.7, 0.3]))
    center = tc.array_to_tensor(np.eye(2) / 2)
    direction = tc.array_to_tensor(np.diag([1.0, -1.0]))

    def loss(theta):
        return qu.fidelity(center + K.cast(theta, tc.dtypestr) * direction, sigma)

    theta = K.convert_to_tensor(np.array(0.0))
    derivative = K.grad(loss)
    for evaluate in (derivative, K.jit(derivative)):
        np.testing.assert_allclose(K.numpy(evaluate(theta)), 0.4, atol=1e-10)


def test_correlation_selected_bits(npb):
    samples = np.array([0, 1, 3, 17, 31], dtype=np.uint8)
    bits = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    for values in (samples, bits):
        original = values.copy()
        tensor = tc.backend.convert_to_tensor(values)
        result = qu.correlation_from_samples([0, -1, 0], tensor, 5)
        np.testing.assert_allclose(result, -0.6, atol=1e-6)
        np.testing.assert_array_equal(tensor, original)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_correlation_selected_bits_dynamic_indices(backend):
    samples = tc.backend.convert_to_tensor(np.array([0, 1, 3, 17, 31], dtype=np.int32))

    def correlation(indices, values):
        return qu.correlation_from_samples(indices, values, 5)

    correlation = tc.backend.jit(correlation)
    for indices, expected in [([0, 4], 0.2), ([1, 4], -0.2)]:
        value = correlation(
            tc.backend.convert_to_tensor(np.array(indices, dtype=np.int32)), samples
        )
        np.testing.assert_allclose(tc.backend.numpy(value), expected, atol=1e-6)


def test_trace_distance_degenerate_hermitian_gradient(jaxb, highp):
    K = tc.backend
    rng = np.random.default_rng(51)
    unitary, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    reference = K.convert_to_tensor(np.eye(4, dtype=np.complex128) / 4)
    eps = 1e-4

    def loss(parts):
        matrix = K.cast(parts[0], "complex128") + 1j * K.cast(parts[1], "complex128")
        delta = (matrix + K.adjoint(matrix)) / 2
        return qu.trace_distance(reference + delta, reference, eps)

    evaluate = K.jit(K.value_and_grad(loss))
    for eigenvalues in (np.zeros(4), np.array([0.05, 0.05, -0.05, -0.05])):
        delta = (unitary * eigenvalues) @ unitary.conj().T
        value, gradient = evaluate(
            K.convert_to_tensor(np.stack([delta.real, delta.imag]))
        )
        weights = eigenvalues / (2 * np.sqrt(eigenvalues**2 + eps))
        expected_gradient = (unitary * weights) @ unitary.conj().T
        np.testing.assert_allclose(
            value, 0.5 * np.sqrt(eigenvalues**2 + eps).sum(), atol=1e-12
        )
        np.testing.assert_allclose(
            gradient,
            np.stack([expected_gradient.real, expected_gradient.imag]),
            atol=1e-12,
        )


def test_renyi_half_power_gradient(jaxb, highp):
    K = tc.backend
    rho = np.array([[0.4 + 0.01j, 0.03j], [0.02, 0.6 - 0.01j]])
    x = K.convert_to_tensor(np.stack([rho.real, rho.imag]))
    for order in (4, 13):

        def loss(parts):
            matrix = K.cast(parts[0], "complex128") + 1j * K.cast(
                parts[1], "complex128"
            )
            return qu.renyi_entropy(matrix, order)

        value, gradient = K.jit(K.value_and_grad(loss))(x)
        moment = np.trace(np.linalg.matrix_power(rho, order))
        derivative = (
            order * np.linalg.matrix_power(rho, order - 1).T / ((1 - order) * moment)
        )
        np.testing.assert_allclose(value, np.log(moment).real / (1 - order), atol=1e-12)
        np.testing.assert_allclose(
            gradient, np.stack([derivative.real, -derivative.imag]), atol=1e-12
        )


@pytest.mark.parametrize("backend", [lf("tfb"), lf("torchb")])
def test_count_d2s_preserves_gradient(backend):
    def loss(values):
        _, selected = qu.count_d2s(values)
        return tc.backend.sum(selected**2)

    values = tc.backend.convert_to_tensor([0.2, 0.0, -0.3, 0.4])
    grad = tc.backend.grad(loss)(values)
    np.testing.assert_allclose(
        tc.backend.numpy(grad),
        [0.4, 0.0, -0.6, 0.8],
        atol=1e-6,
    )


@pytest.mark.parametrize("dtype,entry", [(np.bool_, True), (np.int8, 100)])
def test_sparse_trace_preserves_matmul_reduction(npb, dtype, entry):
    sparse = scipy_sparse.coo_matrix([[entry, entry], [0, 0]], dtype=dtype)
    dense = np.array([[1, 0], [1, 0]], dtype=dtype)
    for a, b in ((sparse, dense), (dense, sparse)):
        np.testing.assert_equal(qu.trace_product(a, b), (a @ b).trace())


def test_sparse_trace_numpy_matrix(npb):
    sparse = scipy_sparse.coo_matrix([[1.0, 2.0], [0.0, 3.0]])
    dense = sparse.T.todense()
    for a, b in ((sparse, dense), (dense, sparse)):
        np.testing.assert_allclose(qu.trace_product(a, b), 14.0)


def test_sparse_dense_trace_jax_layouts(jaxb):
    from jax.experimental import sparse

    K = tc.backend
    a = K.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]])
    b = K.convert_to_tensor([[2.0, 1.0], [3.0, 4.0]])
    for matrix in (
        sparse.COO.fromdense(a),
        sparse.CSR.fromdense(a),
        sparse.CSC.fromdense(a),
        sparse.BCSR.fromdense(a),
        sparse.BCOO.fromdense(a, nse=6),
        sparse.BCOO.fromdense(a, n_batch=1),
        sparse.BCOO.fromdense(a, n_dense=1),
    ):

        def trace(dense):
            return qu.trace_product(matrix, dense)

        np.testing.assert_allclose(qu.trace_product(b, matrix), 27.0)
        value, grad = K.jit(K.value_and_grad(trace))(b)
        np.testing.assert_allclose(value, 27.0)
        np.testing.assert_allclose(grad, np.asarray(a).T)

    empty = sparse.BCOO(
        (K.zeros([1], dtype="float32"), K.convert_to_tensor([[0, 2]], dtype="int32")),
        shape=(0, 2),
    )
    np.testing.assert_equal(
        float(qu.trace_product(empty, K.zeros([2, 0], dtype="float32"))), 0.0
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_sparse_dense_trace_rectangular_duplicates(backend):
    K = tc.backend
    indices = K.convert_to_tensor([[0, 1], [0, 1], [1, 2]], dtype="int64")
    values = K.convert_to_tensor([1 + 2j, -1j, 3j], dtype="complex64")
    sparse_matrix = K.coo_sparse_matrix(indices, values, (2, 3))
    dense = K.convert_to_tensor([[0, 0], [2, 0], [0, 4]], dtype="float32")
    for args in ((sparse_matrix, dense), (dense, sparse_matrix)):
        result = qu.trace_product(*args)
        assert K.dtype(result) == "complex64"
        np.testing.assert_allclose(K.numpy(result), 2 + 14j)


def test_sparse_dense_trace_csr_empty_rows(torchb):
    K = tc.backend
    values = K.convert_to_tensor([2.0, -1.0]).requires_grad_()
    matrix = K.csr_sparse_matrix([0, 0, 2, 2], [0, 1], values, (3, 2))
    dense = K.convert_to_tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).requires_grad_()
    result = qu.trace_product(dense, matrix)
    result.backward()
    np.testing.assert_allclose(K.numpy(result), -1.0)
    np.testing.assert_array_equal(K.numpy(dense.grad), [[0, 2, 0], [0, -1, 0]])
    np.testing.assert_array_equal(K.numpy(values.grad), [2, 5])
