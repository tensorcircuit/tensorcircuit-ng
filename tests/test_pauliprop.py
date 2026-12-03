import numpy as np
import pytest
import tensorcircuit as tc
from tensorcircuit.pauliprop import (
    _CLIFFORD_GATES,
    PauliPropagationEngine,
    SPARSE_WORD_QUBITS,
    SparsePauliPropagationEngine,
    pauli_propagation,
)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_initialization(request, backend):
    request.getfixturevalue(backend)
    N, k = 4, 3
    pp = PauliPropagationEngine(N, k)
    # Check if basis size is correct
    # P_k = 1 (empty) + 4*3 (1-loc) + 6*9 (2-loc) + 4*27 (3-loc) = 1 + 12 + 54 + 108 = 175
    assert pp.dim == 175
    assert pp.neighbor_map.shape == (175 + 1, 4, 4)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_string_to_code(request, backend):
    request.getfixturevalue(backend)
    N, k = 4, 2
    pp = PauliPropagationEngine(N, k)
    spp = SparsePauliPropagationEngine(N, k)

    s = ((0, 1), (3, 3))  # Z0 Z1
    idx = pp.string_to_code(s)
    assert pp.basis[idx] == s

    code = spp.string_to_code(s)
    # Z is 3. Bit pattern for Z at q=0 and q=1:
    # word 0: (3 << 0) | (3 << 2) = 3 | 12 = 15
    assert tc.backend.numpy(code)[0] == 15


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_initial_state(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 3, 2
    pp = PauliPropagationEngine(N, k)
    # H = 0.5 Z0 + 0.3 Z1 Z2
    structures = np.array([[3, 0, 0], [0, 3, 3]])
    weights = np.array([0.5, 0.3])
    state = pp.get_initial_state(structures, weights)

    state_np = K.numpy(state)

    idx1 = pp.string_to_idx[((0,), (3,))]
    idx2 = pp.string_to_idx[((1, 2), (3, 3))]
    assert np.isclose(state_np[idx1], 0.5)
    assert np.isclose(state_np[idx2], 0.3)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_apply_gate_1q(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 2, 2
    pp = PauliPropagationEngine(N, k)
    # H = Z0
    state = pp.get_initial_state(np.array([[3, 0]]), np.array([1.0]))
    # Apply X0. X Z X = -Z.
    state = pp.apply_gate(state, "x", [0])
    idx = pp.string_to_idx[((0,), (3,))]
    assert np.allclose(K.numpy(state)[idx], -1.0)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_expectation_correctness(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 2, 2
    c = tc.Circuit(N)
    c.h(0)
    c.cx(0, 1)
    c.ry(1, theta=0.3)
    c.rxx(0, 1, theta=-1.2)

    obs = [(1.0, "ZZ")]
    res = pauli_propagation(c, obs, k=k)

    exact = c.expectation_ps(z=[0, 1])
    assert np.allclose(K.numpy(res), K.numpy(exact), atol=1e-5)


@pytest.mark.parametrize("backend", ["jaxb"])
def test_gradients(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 3, 3

    def loss(theta):
        c = tc.Circuit(N)
        c.rx(0, theta=theta[0])
        c.ryy(1, 0, theta=theta[1])
        c.cx(0, 1)
        obs = [(1.0, "ZZI")]
        res = pauli_propagation(c, obs, k=k)
        return K.real(res)

    theta = K.convert_to_tensor(np.array([0.1, 0.2]))
    grad_fn = K.grad(loss)
    g = grad_fn(theta)

    def loss_exact(theta):
        c = tc.Circuit(N)
        c.rx(0, theta=theta[0])
        c.ryy(1, 0, theta=theta[1])
        c.cx(0, 1)
        return K.real(c.expectation_ps(z=[0, 1]))

    g_exact = K.grad(loss_exact)(theta)
    assert np.allclose(K.numpy(g), K.numpy(g_exact), atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_light_cone_exactness(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N = 6
    k = 4
    c = tc.Circuit(N)
    for i in range(3):
        c.cx(i, i + 1)
        c.rxx(i + 1, i, theta=0.6)
    obs = [(1.0, "ZZIIII")]

    res = pauli_propagation(c, obs, k=k)
    exact = c.expectation_ps(z=[0, 1])
    assert np.allclose(K.numpy(res), K.numpy(exact), atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_hamiltonian_complex(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 4, 2
    structures = np.array([[3, 0, 0, 0], [0, 3, 0, 0], [3, 3, 0, 0]])
    weights = np.array([1.0, 1.0, 0.5])

    pp = PauliPropagationEngine(N, k)
    state = pp.get_initial_state(structures, weights)

    assert np.allclose(K.numpy(pp.expectation(state)), 2.5)

    state = pp.apply_gate(state, "x", [0])
    assert np.allclose(K.numpy(pp.expectation(state)), -0.5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_scan_interface(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 4, 3
    pp = PauliPropagationEngine(N, k)

    def layer(c, params):
        for i in range(N):
            c.rx(i, theta=params[i])
        for i in range(N - 1):
            c.cx(i, i + 1)

    ham_struct = np.zeros((N, N), dtype=int)
    for i in range(N):
        ham_struct[i, i] = 3
    ham_weights = np.ones(N)

    params = K.convert_to_tensor(np.ones((2, N)), dtype="complex64")
    val_scan = pp.compute_expectation_scan(ham_struct, ham_weights, layer, params)

    state = pp.get_initial_state(ham_struct, ham_weights)
    # Reverse the order manually for manual verification
    for l in [1, 0]:
        c_l = tc.Circuit(N)
        layer(c_l, params[l])
        ops = c_l.to_qir()
        for op in reversed(ops):
            state = pp.apply_gate(state, op["name"], op["index"], op.get("parameters"))

    val_manual = pp.expectation(state)
    assert np.allclose(K.numpy(val_scan), K.numpy(val_manual), atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_pauli_propagation_struct_weights(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 3, 2
    c = tc.Circuit(N)
    c.h(0)
    c.cx(0, 1)

    # H = Z0 Z1
    structures = np.array([[3, 3, 0]])
    weights = np.array([1.0])

    res = pauli_propagation(c, structures, weights, k=k)
    exact = c.expectation_ps(z=[0, 1])
    assert np.allclose(K.numpy(res), K.numpy(exact), atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_subset_jump(request, backend):
    """
    Specifically test the case where a Pauli string moves between subsets.
    In k=2, Z1 Z3 ->(SWAP 3,4)-> Z1 Z4.
    The old implementation would fail here because subset {1, 3} does not contain qubit 4.
    """
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 5, 2

    # Starting with Z1 Z4
    # We apply SWAP(3, 4) in the circuit.
    # Heisenberg picture (backward): SWAP(3, 4) (Z1 Z4) SWAP(3, 4) = Z1 Z3
    c = tc.Circuit(N)
    c.swap(3, 4)

    # We want to measure Z1 Z4 at the end.
    # In PPE, we initialize with Z1 Z4 and propagate backward.
    pp = PauliPropagationEngine(N, k)
    structures = np.zeros((1, N), dtype=int)
    structures[0, 1] = 3
    structures[0, 4] = 3
    weights = K.convert_to_tensor(np.array([1.0]), dtype="complex64")
    state = pp.get_initial_state(structures, weights)

    for op in reversed(c.to_qir()):
        state = pp.apply_gate(
            state, op["name"], op["index"], op.get("parameters") or None
        )

    # Inspect the propagated Pauli composition directly: the SWAP(3,4) must move
    # weight from Z1 Z4 to Z1 Z3. Asserting expectation==1.0 alone cannot
    # distinguish a correct subset jump from a silent no-op, since both Z1 Z3
    # and Z1 Z4 have eigenvalue +1 on |0^5>.
    idx_z1z3 = pp.string_to_idx[((1, 3), (3, 3))]
    idx_z1z4 = pp.string_to_idx[((1, 4), (3, 3))]
    coeffs = K.numpy(state)
    assert np.isclose(coeffs[idx_z1z3], 1.0, atol=1e-5)
    assert np.isclose(coeffs[idx_z1z4], 0.0, atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_engine_match_comprehensive(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 4, 3
    buffer_size = 500
    dense_pp = PauliPropagationEngine(N, k)
    sparse_pp = SparsePauliPropagationEngine(N, k, buffer_size=buffer_size)

    # Initial state: Z0 + 0.5 Z1 Z2
    structures = np.zeros((2, N), dtype=int)
    structures[0, 0] = 3
    structures[1, 1] = 3
    structures[1, 2] = 3
    weights = K.convert_to_tensor(np.array([1.0, 0.5]), dtype="complex64")

    s_dense = dense_pp.get_initial_state(structures, weights)
    s_sparse = sparse_pp.get_initial_state(structures, weights)

    # Apply a variety of gates
    theta = 0.4
    gates = [
        ("rx", (0,), {"theta": theta}),
        ("ryy", (1, 2), {"theta": -0.3}),
        ("cnot", (0, 1), {}),
        ("rzz", (0, 3), {"theta": 0.5}),
        ("rxx", (2, 3), {"theta": 1.2}),
        ("h", (1,), {}),
    ]

    for name, wires, params in gates:
        s_dense = dense_pp.apply_gate(s_dense, name, wires, params)
        s_sparse = sparse_pp.apply_gate(s_sparse, name, wires, params)

    e_dense = dense_pp.expectation(s_dense)
    e_sparse = sparse_pp.expectation(s_sparse)

    assert np.allclose(K.numpy(e_dense), K.numpy(e_sparse), atol=1e-5)


@pytest.mark.parametrize("backend", ["jaxb"])
def test_sparse_engine_scan_match(request, backend, highp):
    """Verify Sparse engine works with compute_expectation_scan."""
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 4, 2
    buffer_size = 200
    sparse_pp = SparsePauliPropagationEngine(N, k, buffer_size=buffer_size)
    dense_pp = PauliPropagationEngine(N, k)

    def layer(c, params):
        for i in range(N - 1):
            c.rxx(i, i + 1, theta=params[i])

    ham_struct = np.zeros((N, N), dtype=int)
    for i in range(N):
        ham_struct[i, i] = 3
    ham_weights = np.ones(N)

    params = K.convert_to_tensor(np.ones((2, N - 1)), dtype="complex64")

    val_scan_sparse = sparse_pp.compute_expectation_scan(
        ham_struct, ham_weights, layer, params
    )
    val_scan_dense = dense_pp.compute_expectation_scan(
        ham_struct, ham_weights, layer, params
    )

    assert np.allclose(K.numpy(val_scan_sparse), K.numpy(val_scan_dense), atol=1e-5)


@pytest.mark.parametrize("keyword", ["unitary", "hamiltonian", "hermitian"])
def test_sparse_rotation_override(npb, keyword):
    engine = SparsePauliPropagationEngine(2, 2, buffer_size=16)
    yi = np.kron([[0, -1j], [1j, 0]], np.eye(2))
    theta = 0.4
    structure = [[1, 0]]
    state = engine.get_initial_state(structure, [1.0])
    actual = engine.apply_gate(state, "rxx", (0, 1), {"theta": theta, keyword: yi})
    np.testing.assert_allclose(engine.expectation(actual), np.sin(theta), atol=1e-6)

    def layer(c, angle):
        c.rxx(0, 1, theta=angle, **{keyword: yi})

    value = engine.compute_expectation_scan(structure, [1.0], layer, np.array([theta]))
    np.testing.assert_allclose(value, np.sin(theta), atol=1e-6)


def test_sparse_scan_custom_rotation_factory(npb):
    yi = np.kron([[0, -1j], [1j, 0]], np.eye(2))
    custom = tc.gates.GateVF(lambda theta: tc.gates.rxx(theta=theta, unitary=yi), "rxx")
    apply = tc.Circuit.apply_general_variable_gate_delayed(custom)

    def layer(c, angle):
        apply(c, 0, 1, theta=angle)

    engine = SparsePauliPropagationEngine(2, 2, buffer_size=16)
    value = engine.compute_expectation_scan([[1, 0]], [1.0], layer, np.array([0.4]))
    np.testing.assert_allclose(value, np.sin(0.4), atol=1e-6)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
@pytest.mark.parametrize("gate_name", list(_CLIFFORD_GATES) + ["cx", "sdg"])
def test_sparse_clifford_gates(request, backend, highp, gate_name):
    request.getfixturevalue(backend)
    K = tc.backend
    n = SPARSE_WORD_QUBITS + 1
    unitary = K.numpy(
        getattr(tc.gates, tc.Circuit.standardize_gate(gate_name))().tensor
    )
    arity = unitary.ndim // 2
    unitary = unitary.reshape(2**arity, 2**arity)
    engine = SparsePauliPropagationEngine(n, arity, buffer_size=4**arity + 2)
    paulis = K.numpy(engine.pauli_mats)
    if arity == 2:
        paulis = np.array([np.kron(a, b) for a in paulis for b in paulis])
    rotated = unitary.conj().T @ paulis @ unitary
    reference = np.einsum("aij,bji->ab", paulis, rotated).real / 2**arity
    labels = np.indices((4,) * arity).reshape(arity, -1).T
    weights = np.linspace(0.1, 1.0, 4**arity)
    apply = K.jit(lambda state, wires: engine.apply_gate(state, gate_name, wires))
    layouts = [(0,), (n - 1,)] if arity == 1 else [(0, 1), (0, n - 1), (n - 1, 0)]
    for wires in layouts:
        structures = np.zeros((4**arity, n), dtype=np.int32)
        structures[:, wires] = labels
        state = engine.get_initial_state(structures, weights)
        expected = engine.get_initial_state(structures, reference @ weights)
        for actual in [
            engine.apply_gate(state, gate_name, wires),
            apply(state, K.convert_to_tensor(np.array(wires, dtype=np.int32))),
        ]:
            np.testing.assert_array_equal(K.numpy(actual[0]), K.numpy(expected[0]))
            np.testing.assert_allclose(
                K.numpy(actual[1]), K.numpy(expected[1]), atol=1e-6
            )


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_pauliprop_follows_circuit_gates(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend

    def layer(c, params):
        c.h(0, name="x")
        c.cx(0, 1)
        c.unitary(1, unitary=np.array([[0.0, 1.0], [1.0, 0.0]]), name="flip")
        sub = tc.Circuit(2)
        sub.unitary(0, unitary=np.diag([1.0, 1j]))
        sub.wroot(1)
        c.append(sub.inverse())

    c = tc.Circuit(2)
    layer(c, None)
    exact = K.real(
        c.expectation_ps(z=[0, 1])
        + 0.5 * c.expectation_ps(z=[0])
        + 0.25 * c.expectation_ps(x=[0], y=[1])
    )
    structures = np.array([[3, 3], [3, 0], [1, 2]])
    weights = np.array([1.0, 0.5, 0.25])
    params = K.convert_to_tensor(np.zeros((1, 1)))
    results = [
        pauli_propagation(c, [(1.0, "ZZ"), (0.5, "ZI"), (0.25, "XY")], k=2),
        PauliPropagationEngine(2, 2).compute_expectation_scan(
            structures, weights, layer, params
        ),
        SparsePauliPropagationEngine(2, 2, 16).compute_expectation_scan(
            structures, weights, layer, params
        ),
    ]
    for result in results:
        np.testing.assert_allclose(K.numpy(result), K.numpy(exact), atol=1e-5)

    dense = PauliPropagationEngine(2, 2)
    state = dense.get_initial_state([[0, 3]], [1.0])
    np.testing.assert_allclose(
        K.numpy(dense.apply_gate(state, "CX", (0, 1))),
        K.numpy(dense.apply_gate(state, "cnot", (0, 1))),
    )


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_truncation_analytical(request, backend, highp):
    """
    Directly verify that for insufficient k, the approximation is exactly the same
    as the analytical derived Pauli string and then truncated.
    """
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 3, 1
    theta = 0.6

    # Initial state: Z1
    # Apply RXX(0, 1)
    # Heisenberg: exp(i theta/2 X0 X1) Z1 exp(-i theta/2 X0 X1)
    # = cos(theta) Z1 + sin(theta) Y1 X0
    # Truncated to k=1: cos(theta) Z1

    # 1. Dense Engine
    pp = PauliPropagationEngine(N, k)
    state = pp.get_initial_state(np.array([[0, 3, 0]]), np.array([1.0]))
    state = pp.apply_gate(state, "rxx", [0, 1], {"theta": theta})

    idx_z1 = pp.string_to_code(((1,), (3,)))
    val = K.numpy(state)[idx_z1]
    assert np.allclose(val, np.cos(theta), atol=1e-5)

    # All other k=1 terms should be 0
    # The total weight should be |cos(theta)|^2 ? No, the state vector stores coefficients.
    # Sum of absolute values of k=1 terms should be |cos(theta)|
    # Exclude SINK index
    assert np.allclose(
        np.sum(np.abs(K.numpy(state[:-1]))), np.abs(np.cos(theta)), atol=1e-5
    )

    # 2. Sparse Engine
    spp = SparsePauliPropagationEngine(N, k, buffer_size=100)
    s_state = spp.get_initial_state(np.array([[0, 3, 0]]), np.array([1.0]))
    s_state = spp.apply_gate(s_state, "rxx", [0, 1], {"theta": theta})

    # Expectation on |0> state sums only Z strings
    # Z1 is the only Z string here
    assert np.allclose(K.numpy(spp.expectation(s_state)), np.cos(theta), atol=1e-5)

    # Verify that only the Z1 term remains with correct coefficient
    # (Sparse engine might have multiple entries or empty ones, but aggregate_and_truncate cleans it)
    s_codes, s_coeffs = s_state
    assert K.numpy(s_codes[0]) == spp.string_to_code(((1,), (3,)))
    assert np.allclose(
        K.numpy(K.sum(K.abs(s_coeffs))), np.abs(np.cos(theta)), atol=1e-5
    )


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_truncation_and_buffer_sparse(request, backend, highp):
    """
    Verify Sparse engine truncation for both k (locality) and buffer_size (number of strings).
    """
    request.getfixturevalue(backend)
    K = tc.backend
    N, k = 4, 2
    buffer_size = 2

    spp = SparsePauliPropagationEngine(N, k, buffer_size=buffer_size)

    # Initial: Z0
    # Apply RX(0, theta1) -> cos(theta1) Z0 + sin(theta1) Y0
    # Apply RXX(0, 1, theta2) ->
    # cos(theta1) [cos(theta2) Z0 + sin(theta2) Y0 X1]  (loc 1, loc 2)
    # + sin(theta1) [cos(theta2) Y0 - sin(theta2) Z0 X1] (loc 1, loc 2)
    # All are loc <= 2, so k=2 doesn't truncate yet.
    # Total terms: 4.
    # But buffer_size = 2. It should keep the 2 terms with largest coefficients.

    theta1 = 0.4
    theta2 = 0.8
    s_state = spp.get_initial_state(np.array([[3, 0, 0, 0]]), np.array([1.0]))
    s_state = spp.apply_gate(s_state, "rx", [0], {"theta": theta1})
    s_state = spp.apply_gate(s_state, "rxx", [0, 1], {"theta": theta2})

    # Expected coefficients before buffer truncation:
    # c1 = cos(theta1)cos(theta2)  (Z0)
    # c2 = cos(theta1)sin(theta2)  (Y0 X1)
    # c3 = sin(theta1)cos(theta2)  (Y0)
    # c4 = -sin(theta1)sin(theta2) (Z0 X1)

    c = np.array(
        [
            np.cos(theta1) * np.cos(theta2),
            np.cos(theta1) * np.sin(theta2),
            np.sin(theta1) * np.cos(theta2),
            -np.sin(theta1) * np.sin(theta2),
        ]
    )
    c_abs = np.abs(c)
    top2_idx = np.argsort(c_abs)[-2:]
    expected_sum_abs = np.sum(c_abs[top2_idx])

    _s_codes, s_coeffs = s_state
    assert np.allclose(K.numpy(K.sum(K.abs(s_coeffs))), expected_sum_abs, atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_aggregate_duplicate_boundaries(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend
    spp = SparsePauliPropagationEngine(N=2, k=2, buffer_size=4)

    code_z0 = spp.string_to_code(((0,), (3,)))
    code_z1 = spp.string_to_code(((1,), (3,)))
    empty = K.zeros((spp.W,), dtype="int64") - 1
    codes = K.stack([code_z0, code_z0, code_z1, empty], axis=0)
    coeffs = K.convert_to_tensor(np.array([1.0, 2.0, 3.0, 0.0], dtype=np.complex64))

    state = spp._aggregate_and_truncate(codes, coeffs)

    assert np.allclose(K.numpy(spp.expectation(state)), 6.0)
    assert np.allclose(K.numpy(K.sum(K.abs(state[1]))), 6.0)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_initial_state_aggregates_before_truncation(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend

    spp = SparsePauliPropagationEngine(N=2, k=2, buffer_size=1)
    structures = np.array([[3, 0], [0, 3]])
    weights = np.array([0.1, 10.0], dtype=np.complex64)
    state = spp.get_initial_state(structures, weights)
    assert np.allclose(K.numpy(spp.expectation(state)), 10.0)

    spp = SparsePauliPropagationEngine(N=1, k=1, buffer_size=1)
    structures = np.array([[3], [3]])
    weights = np.array([1.0, 2.0], dtype=np.complex64)
    state = spp.get_initial_state(structures, weights)
    assert np.allclose(K.numpy(spp.expectation(state)), 3.0)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_pauli_propagation_rejects_multiqubit_gates(request, backend):
    request.getfixturevalue(backend)

    c = tc.Circuit(3)
    c.any(0, 1, 2, unitary=np.eye(8, dtype=np.complex64), name="any")

    with pytest.raises(NotImplementedError, match="one- and two-qubit gates"):
        pauli_propagation(c, [(1.0, "ZII")], k=3)

    spp = SparsePauliPropagationEngine(N=3, k=3)
    state = spp.get_initial_state(np.array([[3, 0, 0]]), np.array([1.0]))
    with pytest.raises(NotImplementedError, match="one- and two-qubit gates"):
        spp.apply_gate(state, "any", [0, 1, 2], np.eye(8, dtype=np.complex64))


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_signed_word_uses_31_qubits(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend
    N = 2 * SPARSE_WORD_QUBITS
    spp = SparsePauliPropagationEngine(N=N, k=1, buffer_size=2)

    legacy_word_32_z = 3 << (2 * SPARSE_WORD_QUBITS)
    assert legacy_word_32_z > np.iinfo(np.int64).max

    code = spp.string_to_code(((SPARSE_WORD_QUBITS - 1,), (3,)))
    assert K.numpy(code)[0] == 3 << (2 * (SPARSE_WORD_QUBITS - 1))

    code = spp.string_to_code(((SPARSE_WORD_QUBITS,), (3,)))
    np.testing.assert_array_equal(K.numpy(code), np.array([0, 3]))

    structures = np.zeros((1, N), dtype=int)
    structures[0, SPARSE_WORD_QUBITS] = 3
    state = spp.get_initial_state(structures, np.array([1.0]))
    assert np.allclose(K.numpy(spp.expectation(state)), 1.0)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_cross_word_light_cone_matches_exact(request, backend, highp):
    request.getfixturevalue(backend)
    K = tc.backend
    N = SPARSE_WORD_QUBITS + 2
    q0 = SPARSE_WORD_QUBITS - 1
    q1 = SPARSE_WORD_QUBITS
    theta0 = 0.37
    theta1 = -0.61

    spp = SparsePauliPropagationEngine(N=N, k=2, buffer_size=64)
    structures = np.zeros((1, N), dtype=int)
    structures[0, q0] = 3
    structures[0, q1] = 3
    state = spp.get_initial_state(structures, np.array([1.0]))
    for name, wires, params in reversed(
        [
            ("h", [q0], {}),
            ("rxx", [q0, q1], {"theta": theta0}),
            ("ry", [q1], {"theta": theta1}),
        ]
    ):
        state = spp.apply_gate(state, name, wires, params)

    c = tc.Circuit(2)
    c.h(0)
    c.rxx(0, 1, theta=theta0)
    c.ry(1, theta=theta1)
    exact = c.expectation_ps(z=[0, 1])

    assert np.allclose(K.numpy(spp.expectation(state)), K.numpy(exact), atol=1e-5)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_ptm_identity_1q(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N = 1
    k = 1
    engine = PauliPropagationEngine(N, k)

    # 1Q identity PTM
    u = np.eye(2, dtype=np.complex64)
    ptm = engine.get_ptm_1q(u)

    # Assert it's an identity matrix (PTM of I is I)
    np.testing.assert_allclose(K.numpy(ptm), np.eye(4), atol=1e-6)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_ptm_identity_2q(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N = 2
    k = 2
    engine = PauliPropagationEngine(N, k)

    # 2Q identity PTM
    u = np.eye(4, dtype=np.complex64)
    ptm = engine.get_ptm_2q(u)

    # Assert it's an identity matrix
    np.testing.assert_allclose(K.numpy(ptm), np.eye(16), atol=1e-6)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_sparse_ptm_identity(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend
    N = 2
    k = 2
    engine = SparsePauliPropagationEngine(N, k)

    # 1Q identity PTM
    ptm_1q = engine._get_ptm("i", [0], None)
    np.testing.assert_allclose(K.numpy(ptm_1q), np.eye(4), atol=1e-6)

    # 2Q identity PTM
    u = np.eye(4, dtype=np.complex64)
    ptm_2q = engine._get_ptm("any", [0, 1], u)
    np.testing.assert_allclose(K.numpy(ptm_2q), np.eye(16), atol=1e-6)


@pytest.mark.parametrize("backend", ["npb", "jaxb"])
def test_pauli_y_evolution(request, backend):
    request.getfixturevalue(backend)
    K = tc.backend

    # Let's test a circuit where Y expectation is non-zero
    c2 = tc.Circuit(1)
    c2.rx(0, theta=np.pi / 2)

    energy2 = tc.pauliprop.pauli_propagation(c2, [(1.0, "Y")], k=1)

    # Let's check with standard tc simulation
    c_standard = tc.Circuit(1)
    c_standard.rx(0, theta=np.pi / 2)
    expected = c_standard.expectation([tc.gates.y(), [0]])
    np.testing.assert_allclose(K.numpy(energy2), np.real(K.numpy(expected)), atol=1e-6)
