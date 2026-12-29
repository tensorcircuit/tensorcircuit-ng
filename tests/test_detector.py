import numpy as np
import pytest
from pytest_lazyfixture import lazy_fixture as lf

import tensorcircuit as tc
from tensorcircuit import experimental


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_sampling_basic_lookback(backend):
    c = tc.Circuit(1)
    c.x(0)
    c.measure_instruction(0)  # rec[0] = 1
    c.reset_instruction(0)
    c.measure_instruction(0)  # rec[1] = 0
    c.detector_instruction([-1, -2])  # 0 xor 1 = 1

    samples = np.asarray(c.sample_detector(batch_size=64, seed=7))
    assert samples.shape == (64, 1)
    np.testing.assert_array_equal(samples[:, 0], np.ones(64, dtype=bool))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_current_m_count_freeze(backend):
    c1 = tc.Circuit(1)
    c1.x(0)
    c1.measure_instruction(0)
    c1.detector_instruction([-1])  # should bind to rec[0]
    c1.reset_instruction(0)
    c1.measure_instruction(0)  # m1=0; if freeze is broken, [-1] resolves here instead

    c2 = tc.Circuit(1)
    c2.x(0)
    c2.measure_instruction(0)
    c2.detector_instruction([0])  # absolute reference
    c2.reset_instruction(0)
    c2.measure_instruction(0)

    s1 = np.asarray(c1.sample_detector(batch_size=32, seed=11))
    s2 = np.asarray(c2.sample_detector(batch_size=32, seed=11))
    np.testing.assert_array_equal(s1, s2)


def test_detector_lookback_counts_measurements(npb):
    qiskit = pytest.importorskip("qiskit")
    qc = qiskit.QuantumCircuit(1, 4)
    qc.x(0)
    qc.measure(0, 3)
    c = tc.Circuit.from_qiskit(qc)
    c.detector_instruction([-1])
    c.reset_instruction(0)
    c.measure_instruction(0)
    samples = np.asarray(c.sample_detector(batch_size=8, seed=1))
    np.testing.assert_array_equal(samples[:, 0], np.ones(8, dtype=bool))


def test_detector_absolute_index_after_compose(npb):
    def part(flip):
        c = tc.Circuit(1)
        c.reset_instruction(0)
        if flip:
            c.x(0)
        c.measure_instruction(0)
        c.detector_instruction([0])
        return c

    expected = np.tile([True, False], (8, 1))
    c = part(True)
    c.append(part(False))
    np.testing.assert_array_equal(c.sample_detector(batch_size=8, seed=1), expected)
    c = part(False)
    c.prepend(part(True))
    np.testing.assert_array_equal(c.sample_detector(batch_size=8, seed=1), expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_depolarizing_channel_statistics(backend):
    c = tc.Circuit(1)
    c.depolarizing(0, px=0.2, py=0.0, pz=0.0)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    r = np.asarray(c.sample_detector(batch_size=4000, seed=123))
    p1 = np.mean(r[:, 0])
    assert abs(p1 - 0.2) < 0.05


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_depolarizing_channel_seed_reproducible(backend):
    c = tc.Circuit(1)
    c.depolarizing(0, px=0.2, py=0.0, pz=0.0)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    r0 = np.asarray(c.sample_detector(batch_size=64, seed=42))
    r1 = np.asarray(c.sample_detector(batch_size=64, seed=42))
    np.testing.assert_array_equal(r0, r1)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_detector_kraus_channel_independent_shots(backend):
    c = tc.Circuit(1)
    c.x(0)
    c.amplitudedamping(0, gamma=0.5, p=1.0)
    c.measure_instruction(0)
    c.detector_instruction([0])
    status = np.array([[0.1, 0.5], [0.9, 0.5]], dtype=np.float32)
    samples = tc.backend.numpy(c.sample_detector(shots=2, status=status))
    np.testing.assert_array_equal(samples, [[True], [False]])
    samples = tc.backend.numpy(c.sample_detector(shots=200, seed=3))
    np.testing.assert_allclose(np.mean(samples), 0.5, atol=0.15)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_detector_depolarize2_pauli_branches(backend):
    c = tc.Circuit(2)
    c.isotropicdepolarizing(1, 0, p=15 / 16, num_qubits=2)
    for q in range(2):
        c.measure_instruction(q)
        c.detector_instruction([q])
    status = np.full((16, 3), 0.5, dtype=np.float32)
    status[:, 0] = (np.arange(16) + 0.5) / 16
    expected = [[i % 4 in (1, 2), i // 4 in (1, 2)] for i in range(16)]
    actual = tc.backend.numpy(c.sample_detector(shots=16, status=status))
    np.testing.assert_array_equal(actual, expected)


def test_detector_stim_depolarize2_surface_code(npb):
    stim = pytest.importorskip("stim")
    surface = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=1
    )
    noisy = stim.Circuit()
    for instruction in surface:
        if instruction.name == "MR":
            noisy.append("DEPOLARIZE2", [1, 9], 15 / 16)
        noisy.append(instruction)

    # 17 resets precede the noise, followed by 8 measure/reset pairs and 9 measurements.
    # Uniform Pauli weights let these statuses select II, IX, XI and XX.
    status = np.full((4, 43), 0.5, dtype=np.float32)
    status[:, 17] = (np.array([0, 1, 4, 5]) + 0.5) / 16
    c = tc.translation.stim2tc(noisy)
    actual = tc.backend.numpy(c.sample_detector(shots=4, status=status))

    expected = []
    for error_qubits in [[], [9], [1], [1, 9]]:
        reference = stim.Circuit()
        for instruction in surface:
            if instruction.name == "MR" and error_qubits:
                reference.append("X_ERROR", error_qubits, 1.0)
            reference.append(instruction)
        expected.append(reference.compile_detector_sampler().sample(shots=1)[0])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_measurement_flip_only_affects_record(backend, cls):
    c = cls(1)
    c.x(0)
    c.measure_instruction(0, p=0.2)
    c.measure_instruction(0)
    c.detector_instruction([0])
    c.detector_instruction([1])
    p = tc.backend.numpy(c.detector_probabilities())
    np.testing.assert_allclose(p, [[0.0, 0.2], [0.0, 0.8]], atol=1e-5)
    if cls is tc.Circuit:
        # the flip consumes the status right after its measurement
        status = np.array([[0.5, 0.1, 0.5], [0.5, 0.5, 0.5]], dtype=np.float32)
        samples = c.sample_measurements(shots=2, status=status)
        np.testing.assert_array_equal(
            tc.backend.numpy(samples), [[False, True], [True, True]]
        )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
@pytest.mark.parametrize("leakage", [False, True])
def test_measurement_flip_of_each_outcome(backend, cls, leakage):
    c = cls(1, leakage=leakage)
    c.measure_instruction(0, p=[0.1, 0.4])
    c.x(0)
    c.mr_instruction(0, p=tc.array_to_tensor([0.1, 0.4], dtype="float32"))
    c.detector_instruction([0])
    c.detector_instruction([1])
    for circuit in (c, cls.from_json(c.to_json())):
        p = tc.backend.numpy(circuit.detector_probabilities())
        np.testing.assert_allclose(p, np.outer([0.9, 0.1], [0.4, 0.6]), atol=1e-5)
    if cls is tc.Circuit:
        status = np.full([2, 5], 0.5, dtype=np.float32)
        status[:, 1] = status[:, 3] = [0.2, 0.05]
        samples = c.sample_measurements(shots=2, status=status)
        np.testing.assert_array_equal(
            tc.backend.numpy(samples), [[False, False], [True, False]]
        )


def test_stim_measurement_flip(npb):
    stim = pytest.importorskip("stim")
    c = tc.translation.stim2tc(stim.Circuit("M(0.2) 0\nDETECTOR rec[-1]"))
    np.testing.assert_allclose(c.detector_probabilities(), [0.8, 0.2], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
@pytest.mark.parametrize("noise", ["flip", "channel"])
def test_detector_tn_keeps_inputs(backend, cls, noise):
    c = cls(1, inputs=np.array([0.0, 1.0]))
    if noise == "flip":
        c.measure_instruction(0, p=0.2)
    else:
        c.depolarizing(0, px=0.2, py=0.0, pz=0.0)
        c.measure_instruction(0)
    c.detector_instruction([0])
    p = tc.backend.numpy(c.detector_probabilities())
    np.testing.assert_allclose(p, [0.2, 0.8], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_detector_channel_between_gates(backend):
    # the superoperator of the channel meets the measurement copy after another gate
    c = tc.DMCircuit(2)
    c.isotropicdepolarizing(0, 1, p=0.15, num_qubits=2)
    c.x(0)
    for i in range(2):
        c.measure_instruction(i)
        c.detector_instruction([i])
    c.x(0)
    p = tc.backend.numpy(c.detector_probabilities())
    np.testing.assert_allclose(p, [[0.04, 0.04], [0.88, 0.04]], atol=1e-5)


@pytest.mark.parametrize("leakage", [False, True])
def test_detector_needs_recorded_operations(npb, leakage):
    c = tc.DMCircuit(1, leakage=leakage)
    d = 3 if leakage else 2
    c.apply_superoperator(np.eye(d * d), 0)
    c.measure_instruction(0)
    c.detector_instruction([0])
    c.x(0)
    with pytest.raises(ValueError, match="not recorded"):
        c.detector_probabilities()
    c = tc.Circuit(1, leakage=leakage)
    c.h(0)
    c.post_select(0, keep=1)
    c.measure_instruction(0)
    c.detector_instruction([0])
    with pytest.raises(ValueError, match="not recorded"):
        c.sample_detector(shots=2)
    if leakage:
        with pytest.raises(ValueError, match="not recorded"):
            c.detector_probabilities()
    else:  # from the state, without the recorded operations
        np.testing.assert_allclose(c.detector_probabilities(), [0, 1], atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_invalid_lookback_raises(backend):
    c = tc.Circuit(1)
    c.measure_instruction(0)
    c.detector_instruction([-2])
    with pytest.raises(ValueError):
        c.sample_detector(batch_size=1)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize(
    "op, expected",
    [("gate", [True, False]), ("noise", [True, False]), (None, [True, True])],
)
@pytest.mark.parametrize(
    "cls, allow_state",
    [(tc.Circuit, False), (tc.Circuit, True), (tc.DMCircuit, False)],
)
def test_measure_then_operation_without_reset(backend, op, expected, cls, allow_state):
    c = cls(2)
    c.x(1)
    c.measure_instruction(1)
    if op == "noise":
        c.depolarizing(1, px=1.0, py=0.0, pz=0.0)
    elif op == "gate":
        c.x(1)
    c.measure_instruction(1)
    samples = c.sample_measurements(shots=8, allow_state=allow_state, seed=1)
    np.testing.assert_array_equal(
        tc.backend.numpy(samples), np.tile([expected], [8, 1])
    )


@pytest.mark.parametrize("allow_state", [False, True])
def test_measurement_records_follow_instruction_order(npb, allow_state):
    qiskit = pytest.importorskip("qiskit")
    qc = qiskit.QuantumCircuit(2, 4)
    qc.x(0)
    qc.measure(0, 3)
    qc.measure(1, 1)
    c = tc.Circuit.from_qiskit(qc)
    samples = c.sample_measurements(shots=4, allow_state=allow_state, seed=1)
    np.testing.assert_array_equal(samples, np.tile([[True, False]], [4, 1]))


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_mid_measurement_record_distribution(backend, cls):
    a, b = 0.9, 2.1
    c = cls(2)
    c.rx(0, theta=a)
    c.cx(0, 1)
    c.measure_instruction(0)
    c.rx(0, theta=b)
    c.measure_instruction(0)
    c.measure_instruction(1)
    for i in range(3):
        c.detector_instruction([i])

    pa = [np.cos(a / 2) ** 2, np.sin(a / 2) ** 2]
    pb = [np.cos(b / 2) ** 2, np.sin(b / 2) ** 2]
    expected = np.zeros([2, 2, 2])
    for m0 in range(2):
        for m1 in range(2):
            expected[m0, m1, m0] = pa[m0] * pb[m0 ^ m1]
    p = tc.backend.numpy(c.detector_probabilities())
    np.testing.assert_allclose(p, expected, atol=1e-5)

    samples = np.asarray(tc.backend.numpy(c.sample_measurements(shots=4000, seed=7)))
    freq = np.bincount(samples.astype(int) @ [4, 2, 1], minlength=8) / 4000
    np.testing.assert_allclose(freq, expected.reshape([-1]), atol=0.03)


def test_detector_invalid_trajectory_does_not_poison_jax_highp(jaxb):
    c = tc.Circuit(2)
    c.depolarizing2_instruction(0, 1, p=0.1)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    with pytest.raises(NotImplementedError):
        c.sample_detector(batch_size=1)

    n = 4
    nlayers = 1
    with tc.runtime_dtype("complex128"):

        def state(params):
            params = tc.backend.reshape(params, [2 * nlayers, n])
            c2 = tc.Circuit(n)
            c2 = tc.templates.blocks.example_block(c2, params, nlayers=nlayers)
            return c2.state()

        params = tc.backend.cast(tc.backend.ones([2 * nlayers * n]), "float32")
        fim = experimental.qng(state)(params)
        assert tc.backend.shape_tuple(fim) == (2 * nlayers * n, 2 * nlayers * n)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_allow_state_branch(backend):
    c = tc.Circuit(2)
    c.x(0)
    c.measure_instruction(0)
    c.measure_instruction(1)
    c.detector_instruction([-2])  # q0
    c.detector_instruction([-1])  # q1
    samples = np.asarray(c.sample_detector(batch_size=16, allow_state=True, seed=9))
    assert samples.shape == (16, 2)
    np.testing.assert_array_equal(samples[:, 0], np.ones(16, dtype=bool))
    np.testing.assert_array_equal(samples[:, 1], np.zeros(16, dtype=bool))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_allow_state_matches_trajectory_on_deterministic_case(backend):
    c = tc.Circuit(1)
    c.x(0)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    s0 = np.asarray(c.sample_detector(batch_size=32, allow_state=False, seed=123))
    s1 = np.asarray(c.sample_detector(batch_size=32, allow_state=True, seed=123))
    np.testing.assert_array_equal(s0, s1)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_dm_detector_allow_state(backend):
    c = tc.DMCircuit(1)
    c.x(0)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    r = np.asarray(c.sample_detector(batch_size=16, allow_state=True, seed=12))
    assert r.shape == (16, 1)
    np.testing.assert_array_equal(r[:, 0], np.ones(16, dtype=bool))


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_detector_probabilities_jit(backend):
    @tc.backend.jit
    def p1(theta):
        c = tc.Circuit(1)
        c.rx(0, theta=theta)
        c.measure_instruction(0)
        c.detector_instruction([-1])
        p = c.detector_probabilities()
        return p[1]

    v = p1(tc.backend.convert_to_tensor(0.2))
    assert np.isfinite(float(np.asarray(tc.backend.numpy(v))))


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_detector_probabilities_ad(backend):
    def p1(theta):
        c = tc.Circuit(1)
        c.rx(0, theta=theta)
        c.measure_instruction(0)
        c.detector_instruction([-1])
        p = c.detector_probabilities()
        return p[1]

    vg = tc.backend.value_and_grad(p1)
    v, g = vg(tc.backend.convert_to_tensor(0.2))
    assert np.isfinite(float(np.asarray(tc.backend.numpy(v))))
    assert np.isfinite(float(np.asarray(tc.backend.numpy(g))))


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_detector_sampling_shots_batch_status_reuse(backend):
    c = tc.Circuit(1)
    c.h(0)
    c.measure_instruction(0)
    c.detector_instruction([-1])
    status = tc.backend.implicit_randu(shape=[17, 1])
    r0 = np.asarray(c.sample_detector(shots=17, batch=5, status=status))
    r1 = np.asarray(c.sample_detector(shots=17, batch=17, status=status))
    np.testing.assert_array_equal(r0, r1)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_outcome_probability_jit_complex(backend):
    # A more complex 3-qubit example with noise and JIT
    @tc.backend.jit
    def get_probs(theta):
        c = tc.Circuit(3)
        c.h(0)
        c.cx(0, 1)
        c.cx(1, 2)
        c.rx(1, theta=theta)
        c.depolarizing(1, px=0.05, py=0.05, pz=0.05)
        c.measure_instruction(0)
        c.measure_instruction(1)
        c.measure_instruction(2)
        # 3 detectors with different lookbacks
        c.detector_instruction([0, 1])  # parity of q0, q1
        c.detector_instruction([1, 2])  # parity of q1, q2
        c.detector_instruction([0, 2])  # parity of q0, q2

        full_p = c.detector_probabilities()
        p000 = c.outcome_probability([0, 0, 0])
        p111 = c.outcome_probability([1, 1, 1])
        p101 = c.outcome_probability([1, 0, 1])

        return full_p, p000, p111, p101

    theta = tc.backend.convert_to_tensor(0.6)
    full_p, p000, p111, p101 = get_probs(theta)
    full_p_np = tc.backend.numpy(full_p)

    # Verify consistency between full distribution and individual outcome probability
    assert np.isclose(full_p_np[0, 0, 0], tc.backend.numpy(p000), atol=1e-5)
    assert np.isclose(full_p_np[1, 1, 1], tc.backend.numpy(p111), atol=1e-5)
    assert np.isclose(full_p_np[1, 0, 1], tc.backend.numpy(p101), atol=1e-5)
    assert np.isclose(np.sum(full_p_np), 1.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_multi_qubit_various_gates(backend):
    c = tc.Circuit(3)
    c.h(0)
    c.cx(0, 1)
    c.cz(1, 2)
    c.s(0)
    c.t(1)
    c.x(2)
    c.measure_instruction(0)
    c.measure_instruction(1)
    c.measure_instruction(2)
    # Detectors referencing multiple measurements
    c.detector_instruction([0, 1, 2])  # m0 ^ m1 ^ m2
    c.detector_instruction([-1, -3])  # m2 ^ m0

    samples = np.asarray(c.sample_detector(batch_size=100, seed=123))
    assert samples.shape == (100, 2)
    # m2 is always 1 because of c.x(2)
    # m0, m1 are correlated. m0^m1 is always 0 because of cx(0,1) and initial |00>
    # so m0^m1^m2 should be 1
    # m2^m0 should be 1^m0
    np.testing.assert_array_equal(samples[:, 0], np.ones(100, dtype=bool))
    # col1 = m2 ^ m0 = 1 ^ m0; valid bits and non-degenerate across shots
    assert set(np.unique(samples[:, 1]).tolist()).issubset({0, 1})
    assert np.sum(samples[:, 1]) > 0
    assert np.sum(samples[:, 1]) < 100


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_reset_complex_sequence(backend):
    c = tc.Circuit(2)
    c.x(0)
    c.measure_instruction(0)  # m0 = 1
    c.reset_instruction(0)
    c.measure_instruction(0)  # m1 = 0
    c.x(1)
    c.measure_instruction(1)  # m2 = 1
    c.detector_instruction([0, 1])  # m0 ^ m1 = 1
    c.detector_instruction([1, 2])  # m1 ^ m2 = 1
    c.detector_instruction([0, 2])  # m0 ^ m2 = 0

    samples = np.asarray(c.sample_detector(batch_size=32, seed=42))
    assert samples.shape == (32, 3)
    np.testing.assert_array_equal(samples[:, 0], np.ones(32, dtype=bool))
    np.testing.assert_array_equal(samples[:, 1], np.ones(32, dtype=bool))
    np.testing.assert_array_equal(samples[:, 2], np.zeros(32, dtype=bool))


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_detector_sampling_prob_consistency(backend):
    c = tc.Circuit(2)
    c.h(0)
    c.cx(0, 1)
    c.rx(0, theta=0.8)
    c.depolarizing(1, px=0.1, py=0.1, pz=0.1)
    c.measure_instruction(0)
    c.measure_instruction(1)
    c.detector_instruction([0, 1])

    probs = tc.backend.numpy(c.detector_probabilities())
    # probs has shape (2,) because there is only 1 detector
    p1 = probs[1]

    samples = np.asarray(c.sample_detector(batch_size=10000, seed=123))
    p1_sample = np.mean(samples[:, 0])
    assert np.isclose(p1, p1_sample, atol=0.03)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_detector_mr_reset_chain(backend):
    c = tc.Circuit(1)
    c.x(0)
    c.measure_instruction(0)  # m0=1
    c.reset_instruction(0)
    c.measure_instruction(0)  # m1=0
    c.reset_instruction(0)
    c.x(0)
    c.mr_instruction(0)  # m2=1, reset to 0
    c.measure_instruction(0)  # m3=0

    c.detector_instruction([0, 1])  # 1^0 = 1
    c.detector_instruction([1, 2])  # 0^1 = 1
    c.detector_instruction([2, 3])  # 1^0 = 1
    c.detector_instruction([0, 1, 2, 3])  # 1^0^1^0 = 0

    samples = np.asarray(c.sample_detector(batch_size=32, seed=123))
    assert samples.shape == (32, 4)
    np.testing.assert_array_equal(samples[:, 0], np.ones(32, dtype=bool))
    np.testing.assert_array_equal(samples[:, 1], np.ones(32, dtype=bool))
    np.testing.assert_array_equal(samples[:, 2], np.ones(32, dtype=bool))
    np.testing.assert_array_equal(samples[:, 3], np.zeros(32, dtype=bool))


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_detector_larger_circuit(backend):
    n = 5
    c = tc.Circuit(n)
    for i in range(n):
        c.h(i)
    for i in range(n - 1):
        c.cx(i, i + 1)
    for i in range(n):
        c.measure_instruction(i)

    # Parity of all qubits
    c.detector_instruction(list(range(n)))

    p = c.detector_probabilities()
    samples = np.asarray(c.sample_detector(batch_size=1000, seed=42))
    p_sample = np.mean(samples, axis=0)
    # p has shape (2,) because there is only 1 detector
    assert np.isclose(tc.backend.numpy(p)[1], p_sample[0], atol=0.1)


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_dm_detector_mr(backend):
    c = tc.DMCircuit(1)
    c.x(0)
    c.mr_instruction(0)  # m0=1, reset to 0
    c.x(0)
    c.detector_instruction([0])

    samples = np.asarray(c.sample_detector(batch_size=32, seed=123, allow_state=True))
    assert samples.shape == (32, 1)
    np.testing.assert_array_equal(samples[:, 0], np.ones(32, dtype=bool))


def _leakage_circuit(cls, p=0.2, ps=0.3, flip=0.05, one=0.8, stay=0.4, extra=False):
    c = cls(2, leakage=True)
    for _ in range(2):
        c.rx(0, theta=0.7)
        c.amplitudedamping(0, gamma=0.1, p=1.0)
        c.leakage(0, p=p, ps=ps)
        c.h(1)
        c.cz(0, 1)
        c.leakedphase(0, 1, phi=1.1)
        c.h(1)
        c.leakage(1, p=p, ps=ps)
        c.measure_instruction(1, p=flip, leaked=one)
        c.reset_instruction(1, leaked=stay)
    if extra:  # an operation on three levels
        c.any(0, unitary=np.eye(3))
    c.measure_instruction(0)
    for i in range(3):
        c.detector_instruction([i])
    return c


def _leakage_reference(p=0.2, ps=0.3, flip=0.05, one=0.8, stay=0.4):
    # explicit 9 * 9 density matrices for each measurement record
    def apply(rho, kraus):
        return sum(k @ rho @ k.conj().T for k in kraus)

    def unit(i, j, x=1.0):
        m = np.zeros([3, 3], dtype=complex)
        m[i, j] = x
        return m

    def qubit_gate(u):
        m = np.eye(3, dtype=complex)
        m[:2, :2] = u
        return m

    eye = np.eye(3)
    h = np.kron(eye, qubit_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2)))
    co, si = np.cos(0.35), np.sin(0.35)
    rx = np.kron(qubit_gate([[co, -1j * si], [-1j * si, co]]), eye)
    phase = np.exp(1.1j)
    cz = np.diag([1, 1, 1, 1, -1, phase, 1, phase, 1])
    damping = [np.diag([1, np.sqrt(0.9), 0]), unit(0, 1, np.sqrt(0.1)), unit(2, 2)]
    leakage = [
        np.diag([1, np.sqrt(1 - p), 0]),
        unit(2, 1, np.sqrt(p)),
        unit(1, 2, np.sqrt(ps)),
        unit(2, 2, np.sqrt(1 - ps)),
    ]
    reset = [
        unit(0, 0),
        unit(0, 1),
        unit(0, 2, np.sqrt(1 - stay)),
        unit(2, 2, np.sqrt(stay)),
    ]
    read_one = [flip, 1 - flip, one]
    states = {(): np.diag([1.0] + [0.0] * 8).astype(complex)}
    for _ in range(2):
        new_states = {}
        for record, rho in states.items():
            rho = apply(rho, [rx])
            rho = apply(rho, [np.kron(k, eye) for k in damping])
            rho = apply(rho, [np.kron(k, eye) for k in leakage])
            rho = apply(rho, [h @ cz @ h])
            rho = apply(rho, [np.kron(eye, k) for k in leakage])
            for m in (0, 1):
                effect = [np.sqrt(q if m else 1 - q) for q in read_one]
                projected = [np.kron(eye, unit(i, i, e)) for i, e in enumerate(effect)]
                rho_m = apply(rho, projected)
                rho_m = apply(rho_m, [np.kron(eye, k) for k in reset])
                new_states[record + (m,)] = rho_m
        states = new_states
    probs = np.zeros([2, 2, 2])
    for record, rho in states.items():
        levels = np.real(np.diag(rho)).reshape([3, 3]).sum(axis=1)
        probs[record] = [levels[0], levels[1] + levels[2]]
    return probs


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_leakage_detector_probabilities(backend, highp):
    expected = _leakage_reference()
    # the last operation on three levels turns off the compressed network
    for extra in (False, True):
        c = _leakage_circuit(tc.DMCircuit, extra=extra)
        merged_qir = c.to_qir(enable_instruction=True)
        assert (c._build_leakage_tn(merged_qir) is None) == extra
        np.testing.assert_allclose(c.detector_probabilities(), expected, atol=1e-8)
    np.testing.assert_allclose(
        _leakage_circuit(tc.DMCircuit_reference).outcome_probability([1, 0, 1]),
        expected[1, 0, 1],
        atol=1e-8,
    )


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_leakage_trajectory(backend):
    samples = _leakage_circuit(tc.Circuit).sample_detector(shots=8000, seed=5)
    samples = tc.backend.numpy(samples).astype(int)
    freq = np.bincount(samples @ [4, 2, 1], minlength=8) / 8000
    np.testing.assert_allclose(freq, _leakage_reference().reshape([-1]), atol=0.025)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_pair_leakage(backend, highp):
    def circuit(cls, extra=False):
        c = cls(2, leakage=True)
        c.x(0)
        c.x(1)
        c.pairleakage(0, 1, p20=0.1, p02=0.2)
        if extra:  # turns off the compressed network
            c.any(0, unitary=np.eye(3))
        c.x(0)  # |20> -> |20>, |02> -> |12>, |11> -> |01>
        for i in range(2):
            c.measure_instruction(i)
            c.detector_instruction([i])
        return c

    c = circuit(tc.DMCircuit)
    expected = np.zeros([3, 3])
    expected[2, 0], expected[1, 2], expected[0, 1] = 0.1, 0.2, 0.7
    probability = np.reshape(tc.backend.numpy(c.probability()), [3, 3])
    np.testing.assert_allclose(probability, expected, atol=1e-8)
    for extra in (False, True):
        c = circuit(tc.DMCircuit, extra)
        merged_qir = c.to_qir(enable_instruction=True)
        assert (c._build_leakage_tn(merged_qir) is None) == extra
        np.testing.assert_allclose(
            c.detector_probabilities(), [[0, 0.7], [0.1, 0.2]], atol=1e-8
        )
    # |20> returns to |11> with the same probability, and also goes to |02>
    c = tc.DMCircuit(2, inputs=np.eye(9)[6], leakage=True)
    c.pairleakage(0, 1, p20=0.1, p02=0.2)
    exchanged = 0.1 * 0.2 / (1 + np.sqrt(0.7)) ** 2
    np.testing.assert_allclose(
        tc.backend.numpy(c.probability())[[4, 6, 2]],
        [0.1, 0.9 - exchanged, exchanged],
        atol=1e-8,
    )
    if tc.backend.name in ["tensorflow", "jax"]:
        samples = circuit(tc.Circuit).sample_detector(shots=4000, seed=1)
        samples = tc.backend.numpy(samples).astype(int)
        freq = np.bincount(samples @ [2, 1], minlength=4) / 4000
        np.testing.assert_allclose(freq, [0, 0.7, 0.1, 0.2], atol=0.03)


def test_leakage_parameters_ad(jaxb, highp):
    def nll(params):
        c = _leakage_circuit(tc.DMCircuit, *tc.backend.unstack(params))
        return -tc.backend.log(c.outcome_probability([1, 0, 1]))

    params = np.array([0.2, 0.3, 0.05, 0.8, 0.4])
    grad = tc.backend.jit(tc.backend.grad(nll))(
        tc.array_to_tensor(params, dtype="float64")
    )
    expected = []
    for i in range(5):
        delta = 1e-5 * np.eye(5)[i]
        probs = [_leakage_reference(*(params + s * delta))[1, 0, 1] for s in (1, -1)]
        expected.append(-(np.log(probs[0]) - np.log(probs[1])) / 2e-5)
    np.testing.assert_allclose(grad, expected, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_leakage_circuit_semantics(backend):
    c = tc.Circuit(2, leakage=True)
    c.h(0)
    c.cx(0, 1)
    c.any(1, unitary=np.array([[0.0, 1.0], [1.0, 0.0]]))
    state = tc.backend.numpy(c.state()).reshape([3, 3])
    expected = np.zeros([3, 3])
    expected[0, 1] = expected[1, 0] = np.sqrt(0.5)
    np.testing.assert_allclose(state, expected, atol=1e-5)
    # leaked qubits are untouched by qubit operations
    swap_levels = np.eye(3)[[2, 1, 0]]
    for operation in ("x", "reset"):
        c = tc.Circuit(1, leakage=True)
        c.any(0, unitary=swap_levels)
        getattr(c, operation)(0)
        level = 2 if operation == "x" else 0  # a reset clears the leakage
        np.testing.assert_allclose(np.abs(c.state()), np.eye(3)[level], atol=1e-5)
    restored = tc.Circuit.from_json(tc.Circuit(1, leakage=True).to_json())
    assert restored.circuit_param["leakage"]
    with pytest.raises(ValueError):
        tc.Circuit(1, dim=3, leakage=True)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("gate", ["multicontrol", "diagonal", "rzm", "cmz"])
def test_leakage_network_gates(backend, gate, highp):
    params = {
        "multicontrol": {"unitary": tc.gates.y(), "ctrl": [1, 0]},
        "diagonal": {"diag": np.exp(1j * np.arange(8))},
        "rzm": {"theta": 0.4},
        "cmz": {},
    }[gate]

    def output(state, **kws):
        c = tc.Circuit(3, inputs=tc.array_to_tensor(state), **kws)
        getattr(c, gate)(0, 1, 2, **params)
        return tc.backend.numpy(c.state())

    state = np.arange(1, 28) * np.exp(1j * np.arange(27))
    unleaked = np.all(np.indices([3] * 3).reshape([3, -1]) < 2, axis=0)
    expected = state.copy()
    expected[unleaked] = output(state[unleaked])
    np.testing.assert_allclose(output(state, leakage=True), expected, atol=1e-8)

    def probabilities(extra):
        c = tc.DMCircuit(3, leakage=True)
        for q in range(3):
            c.rx(q, theta=0.5 + q)
            c.leakage(q, p=0.3)
        getattr(c, gate)(0, 1, 2, **params)
        if extra:  # turns off the compressed network
            c.any(0, unitary=np.eye(3))
        for q in range(3):
            c.h(q)
            c.measure_instruction(q)
            c.detector_instruction([q])
        assert (c._build_leakage_tn(c.to_qir(enable_instruction=True)) is None) == extra
        return c.detector_probabilities()

    np.testing.assert_allclose(probabilities(False), probabilities(True), atol=1e-8)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_leakage_expectation(backend, cls, highp):
    state = np.arange(1, 10) * np.exp(1j * np.arange(9))
    state /= np.linalg.norm(state)
    c = cls(2, inputs=tc.array_to_tensor(state), leakage=True)
    unleaked = state.reshape([3, 3])[:2, :2].reshape([-1])
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    xy = np.kron(x, y)
    expected = np.real(unleaked.conj() @ xy @ unleaked)
    for value in (
        c.expectation_ps(x=[0], y=[1]),
        c.expectation((tc.gates.x(), [0]), (tc.gates.y(), [1])),
        c.expectation((tc.array_to_tensor(xy), [0, 1])),
        c.sample_expectation_ps(x=[0], y=[1]),
    ):
        np.testing.assert_allclose(tc.backend.numpy(value), expected, atol=1e-8)
    # only the measured qubit must be unleaked
    probs = np.abs(state.reshape([3, 3])) ** 2
    expected = np.sum(probs[0] - probs[1])
    np.testing.assert_allclose(
        tc.backend.numpy(c.expectation_ps(z=[0])), expected, atol=1e-8
    )
    readout = [[0.9, 0.8], [0.7, 0.6]]
    status = tc.array_to_tensor((np.arange(20000) + 0.5) / 20000, dtype="float64")
    noisy = np.sum(0.8 * probs[0] - 0.6 * probs[1])
    for kws, value, atol in (
        ({"shots": 20000, "status": status}, expected, 1e-3),
        ({"readout_error": readout}, noisy, 1e-8),
    ):
        result = tc.backend.numpy(c.sample_expectation_ps(z=[0], **kws))
        np.testing.assert_allclose(result, value, atol=atol)
