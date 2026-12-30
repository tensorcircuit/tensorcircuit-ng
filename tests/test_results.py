import pytest
import numpy as np


import tensorcircuit as tc
from tensorcircuit.results import counts
from tensorcircuit.results.readout_mitigation import ReadoutMit

d = {"000": 2, "101": 3, "100": 4}
d_higher = {"A00": 2, "9BC": 3, "XYZ": 4}


def test_marginal_count():
    assert counts.marginal_count(d, [1, 2])["00"] == 6
    assert counts.marginal_count(d, [1])["0"] == 9
    assert counts.marginal_count(d, [2, 1, 0])["001"] == 4


def test_merge_count():
    c1 = {"00": 10, "01": 20, "11": 30}
    c2 = {"00": 5, "10": 15, "11": 25}
    c3 = {"01": 10, "10": 20}

    # Test merging two count dicts
    merged = counts.merge_count(c1, c2)
    assert merged["00"] == 15
    assert merged["01"] == 20
    assert merged["10"] == 15
    assert merged["11"] == 55

    # Test merging three count dicts
    merged = counts.merge_count(c1, c2, c3)
    assert merged["00"] == 15
    assert merged["01"] == 30
    assert merged["10"] == 35
    assert merged["11"] == 55

    # Test merging single count dict
    merged = counts.merge_count(c1)
    assert merged == c1

    # Test merging empty dicts
    merged = counts.merge_count({}, {})
    assert merged == {}

    # Test merging empty with non-empty
    merged = counts.merge_count({}, c1)
    assert merged == c1


def test_sort_count():
    assert counts.sort_count({}) == {}
    d1 = {"a": 1, "b": 3, "c": 2}
    sorted_d1 = counts.sort_count(d1)
    assert list(sorted_d1.keys()) == ["b", "c", "a"]
    assert list(sorted_d1.values()) == [3, 2, 1]
    d2 = {"a": 2, "b": 2, "c": 1}
    sorted_d2 = counts.sort_count(d2)
    assert list(sorted_d2.keys()) == ["a", "b", "c"]


def test_reverse_count():
    assert counts.reverse_count({}) == {}
    d = {"01": 10, "11": 20}
    reversed_d = counts.reverse_count(d)
    assert reversed_d == {"10": 10, "11": 20}


def test_normalized_count():
    d = {"00": 5, "01": 15}
    normalized_d = counts.normalized_count(d)
    assert normalized_d == {"00": 0.25, "01": 0.75}


def test_count2vec():
    assert counts.vec2count(counts.count2vec(d, normalization=False), prune=True) == d
    assert (
        counts.vec2count(
            counts.count2vec(d, normalization=False, dim=36), prune=True, dim=36
        )
        == d
    )


def test_count_labels():
    c = counts.count2vec({"0a": 2, "Z0": 3}, normalization=False, dim=36)
    assert counts.vec2count(c, prune=True, dim=36) == {"0A": 2.0, "Z0": 3.0}
    for label, dim in [("B1", 2), ("X6", 16), ("0b1", 2), (" 1", 2), ("12", 2)]:
        with pytest.raises(ValueError):
            counts.count2vec({label: 1}, dim=dim)
    with pytest.raises(NotImplementedError):
        counts.vec2count(np.ones(37), dim=37)
    v = np.array([0, 1e-8, 0.5, 0], dtype=np.float32)
    assert counts.vec2count(v, prune=True) == {"10": 0.5}


def test_count2vec_case_aliases():
    counts_by_label = {"A": 2, "a": 3, "0": 5}
    expected = np.zeros(16)
    expected[[0, 10]] = 5
    np.testing.assert_array_equal(
        counts.count2vec(counts_by_label, normalization=False, dim=16), expected
    )
    np.testing.assert_allclose(counts.count2vec(counts_by_label, dim=16), expected / 10)


def test_kl():
    a = {"00": 512, "11": 512}
    assert counts.kl_divergence(a, a) == 0


def test_kl_zero_key():
    # a zero-probability key in c1 must contribute 0 (0*log(0/p)=0),
    # not nan via 0*(-inf).
    a = {"00": 0, "01": 2}
    b = {"00": 1, "01": 1}
    val = counts.kl_divergence(a, b)
    assert np.isfinite(val)


def test_expectation():
    assert counts.expectation(d, [0, 1]) == -5 / 9
    assert counts.expectation(d, None, [[1, -1], [1, 0], [1, 1]]) == -5 / 9
    assert counts.expectation(d, [0, 0, 2]) == counts.expectation(d, [0, 2])
    dt = {tuple(int(b) for b in k): v for k, v in d.items()}
    assert counts.expectation(dt, [0, 2]) == counts.expectation(d, [0, 2])


def test_expectation_differentiable_counts(jaxb):
    def f(p):
        return counts.expectation({"0": p[0], "1": p[1]}, z=[0])

    g = tc.backend.grad(f)(tc.backend.convert_to_tensor(np.array([0.3, 0.7])))
    np.testing.assert_allclose(g, [1.4, -0.6], atol=1e-5)


def test_plot_histogram():
    d = {"00": 10, "01": 2, "11": 8}
    d1 = {"00": 11, "11": 9}
    print(counts.plot_histogram([d, d1]))


def test_readout():
    nqubit = 4
    shots = 4096
    c = tc.Circuit(nqubit)
    c.H(0)
    c.cnot(0, 1)
    c.x(3)

    idea_count = c.sample(batch=shots, allow_state=True, format="count_dict_bin")
    raw_count = run([c], shots)[0]

    # test "inverse",  "constrained_least_square", "M3"
    mit = ReadoutMit(execute=run)
    mit.cals_from_system([0, 1, 2, 3, 6], shots=10000, method="local")

    mit_count1 = mit.apply_correction(
        raw_count, [1, 3, 2], method="inverse"
    )  #  direct(Max2),iterative(Max3), inverse,square
    mit_count2 = mit.apply_correction(
        raw_count, [1, 3, 2], method="constrained_least_square"
    )
    idea_count2 = counts.marginal_count(idea_count, [1, 3, 2])

    assert counts.kl_divergence(idea_count2, mit_count1) < 0.05
    assert counts.kl_divergence(idea_count2, mit_count2) < 0.05

    # test "global" and "equal"
    mit = ReadoutMit(execute=run)
    mit.cals_from_system([0, 1, 2, 3], shots=100000, method="global")
    A_global = mit.get_matrix([1, 3, 2])
    mit_countg = mit.apply_correction(
        raw_count, [1, 3, 2], method="constrained_least_square"
    )

    mit = ReadoutMit(execute=run)
    mit.cals_from_system([0, 1, 2, 3], shots=100000, method="local")
    A_local = mit.get_matrix([1, 3, 2])
    mit_countl = mit.apply_correction(
        raw_count, [1, 3, 2], method="constrained_least_square"
    )

    np.testing.assert_allclose(A_global, A_local, atol=1e-2)
    assert counts.kl_divergence(mit_countg, mit_countl) < 0.05


def test_readout_masks():
    mit = ReadoutMit(execute=run)
    mit.cals_from_system(
        [1, 2, 4], shots=8192, method="local", masks=["01010", "10101", "11111"]
    )
    np.testing.assert_allclose(
        mit.single_qubit_cals[1][0, 0], 0.02 * np.sin(2) + 0.978, atol=1e-2
    )


def test_readout_masks_missing_basis_raises():
    # qubit 0 is always '0' across masks ['00','01'] -> cannot calibrate its
    # '1' basis, must raise instead of silently producing NaN in the cal matrix.
    mit = ReadoutMit(execute=run)
    with pytest.raises(ValueError):
        mit.cals_from_system([0, 1], shots=8192, method="local", masks=["00", "01"])


def test_readout_expv():
    nqubit = 4
    c = tc.Circuit(nqubit)
    c.H(0)
    c.cnot(0, 1)
    c.x(3)

    idea_count = c.sample(batch=100000, allow_state=True, format="count_dict_bin")
    raw_count = run([c], 100000)[0]

    cal_qubits = [0, 1, 2, 3]
    use_qubits = [0, 1]

    # idea_value = c.expectation_ps(z=[0,1])
    idea_count2 = counts.marginal_count(idea_count, use_qubits)
    idea_value = counts.expectation(idea_count2, z=[0, 1])

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    mit_count = mit.apply_correction(raw_count, use_qubits, method="inverse")
    mit_value = counts.expectation(mit_count, z=[0, 1])

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    mit_value1 = mit.expectation(raw_count, z=[0, 1], method="inverse")

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="global")
    mit_value2 = mit.expectation(raw_count, z=[0, 1], method="square")

    np.testing.assert_allclose(idea_value, mit_value, atol=1e-2)
    np.testing.assert_allclose(idea_value, mit_value1, atol=1e-2)
    np.testing.assert_allclose(idea_value, mit_value2, atol=1e-2)

    # test large size
    nqubit = 20
    c = tc.Circuit(nqubit)
    c.H(0)
    for i in range(nqubit - 1):
        c.cnot(i, i + 1)
    c.rx(1, theta=0.9)

    idea_count = c.sample(batch=100000, allow_state=True, format="count_dict_bin")
    raw_count = run([c], 100000)[0]

    cal_qubits = list(range(nqubit))
    use_qubits = list(range(nqubit))

    # idea_value = c.expectation_ps(z=[0,1])
    idea_count2 = counts.marginal_count(idea_count, use_qubits)
    idea_value = counts.expectation(idea_count2, z=list(range(nqubit)))

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    mit_value1 = mit.expectation(raw_count, z=list(range(nqubit)), method="inverse")

    np.testing.assert_allclose(idea_value, mit_value1, atol=1e-1)


def test_readout_expv_diagonal_op_local():
    # local=True + z=None + diagonal_op path used to raise TypeError at
    # `range(diagonal_op)`; verify it now runs and matches the z= path.
    nqubit = 2
    c = tc.Circuit(nqubit)
    c.H(0)
    c.cnot(0, 1)

    raw_count = run([c], 100000)[0]
    cal_qubits = [0, 1]

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    via_z = mit.expectation(raw_count, z=[0, 1], method="inverse")
    via_op = mit.expectation(
        raw_count,
        diagonal_op=[[1, -1], [1, -1]],
        method="inverse",
    )
    np.testing.assert_allclose(via_op, via_z, atol=1e-6)


def test_M3():
    try:
        import mthree  # pylint: disable=unused-import
    except ImportError:
        pytest.skip("****** No mthree, skipping test suit *******")

    nqubit = 20
    c = tc.Circuit(nqubit)
    c.H(0)
    for i in range(nqubit - 1):
        c.cnot(i, i + 1)
    c.rx(1, theta=0.9)

    idea_count = c.sample(batch=100000, allow_state=True, format="count_dict_bin")
    raw_count = run([c], 100000)[0]

    cal_qubits = list(range(nqubit))
    use_qubits = list(range(nqubit))

    idea_count2 = counts.marginal_count(idea_count, use_qubits)
    idea_value = counts.expectation(idea_count2, z=list(range(nqubit)))

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    mit_count = mit.apply_correction(raw_count, use_qubits, method="M3_auto")
    mit_value = counts.expectation(mit_count, z=list(range(nqubit)))
    np.testing.assert_allclose(idea_value, mit_value, atol=1e-1)

    nqubit = 4
    shots = 4096
    c = tc.Circuit(nqubit)
    c.H(0)
    c.cnot(0, 1)
    c.x(3)

    idea_count = c.sample(batch=shots, allow_state=True, format="count_dict_bin")
    raw_count = run([c], shots)[0]

    mit_count3 = mit.apply_correction(raw_count, [1, 3, 2], method="M3_direct")
    mit_count4 = mit.apply_correction(raw_count, [1, 3, 2], method="M3_iterative")
    idea_count2 = counts.marginal_count(idea_count, [1, 3, 2])
    assert counts.kl_divergence(idea_count2, mit_count3) < 0.05
    assert counts.kl_divergence(idea_count2, mit_count4) < 0.05


def partial_sample(c, batch, readout_error=None):
    measure_index = []
    for inst in c._extra_qir:
        if inst["name"] == "measure":
            measure_index.append(inst["index"][0])
    if len(measure_index) == 0:
        measure_index = list(range(c._nqubits))

    ct = c.sample(
        allow_state=True,
        batch=batch,
        readout_error=readout_error,
        format="count_dict_bin",
    )
    return tc.results.counts.marginal_count(ct, measure_index)


def run(cs, shots):
    # customized backend for mitigation test
    ts = []
    for c in cs:
        count = simulator(c, shots)
        ts.append(count)
    return ts


def simulator(c, shots, logical_physical_mapping=None):
    # with readout_error noise
    nqubit = c._nqubits
    if logical_physical_mapping is None:
        logical_physical_mapping = {i: i for i in range(nqubit)}

    gg = []
    for i in range(200):
        gg.append(np.sin(i) * 0.02 + 0.978)
        # gg.append(0.98 - i * 0.01)
    readout_error = np.reshape(gg[0 : nqubit * 2], (nqubit, 2))
    mapped_readout_error = [[1, 1]] * nqubit
    for lq, phyq in logical_physical_mapping.items():
        mapped_readout_error[lq] = readout_error[phyq]
    return partial_sample(c, shots, mapped_readout_error)


def test_mapping():
    nqubit = 15
    shots = 100000
    c = tc.Circuit(nqubit)
    c.H(4)
    c.cnot(4, 5)
    c.cnot(5, 6)
    c.cnot(6, 7)
    c.rx(4, theta=0.8)
    c.rx(7, theta=1.8)
    c.measure_instruction(4)
    c.measure_instruction(5)
    c.measure_instruction(6)
    c.measure_instruction(7)

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(list(range(15)), shots=100000, method="local")

    show_qubits = [6, 7, 5]

    idea_count = c.sample(batch=shots, allow_state=True, format="count_dict_bin")
    idea_count1 = counts.marginal_count(idea_count, show_qubits)

    def miti_kl_mean(logical_physical_mapping):
        ls = []
        for _ in range(10):
            raw_count = simulator(c, shots, logical_physical_mapping)
            mit_count1 = mit.apply_correction(
                raw_count,
                qubits=show_qubits,
                positional_logical_mapping={1: 5, 0: 4, 2: 6, 3: 7},
                logical_physical_mapping=logical_physical_mapping,
                method="square",
            )
            ls.append(counts.kl_divergence(idea_count1, mit_count1))
        # print("std", np.std(listtt), np.mean(listtt)) # smaller error rate and larger shots, better mititation.
        np.testing.assert_allclose(np.mean(ls), 0.01, atol=1e-2)

    logical_physical_mapping = {4: 0, 6: 2, 7: 3, 5: 1}
    miti_kl_mean(logical_physical_mapping)

    logical_physical_mapping = {4: 4, 5: 5, 6: 6, 7: 7}
    miti_kl_mean(logical_physical_mapping)

    logical_physical_mapping = {4: 8, 5: 9, 6: 10, 7: 11}
    miti_kl_mean(logical_physical_mapping)


def test_readout_expv_map():
    shots = 100000
    nqubit = 7
    c = tc.Circuit(nqubit)
    c.H(3)
    c.cnot(3, 4)
    c.cnot(4, 5)
    c.rx(3, theta=0.8)
    c.rx(4, theta=1.2)
    c.measure_instruction(3)
    c.measure_instruction(4)
    c.measure_instruction(5)

    idea_count = c.sample(batch=100000, allow_state=True, format="count_dict_bin")
    idea_value = counts.expectation(idea_count, z=[4, 5])

    # logical_physical_mapping = {3: 3, 4: 4, 5: 5}
    logical_physical_mapping = {3: 1, 5: 3, 4: 6}
    positional_logical_mapping = {1: 4, 0: 3, 2: 5}

    raw_count = simulator(c, shots, logical_physical_mapping)

    cal_qubits = list(range(nqubit))

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="local")
    mit_value1 = mit.expectation(
        raw_count,
        z=[4, 5],
        positional_logical_mapping=positional_logical_mapping,
        logical_physical_mapping=logical_physical_mapping,
        method="inverse",
    )

    mit_count = mit.apply_correction(
        raw_count,
        qubits=[3, 4, 5],
        positional_logical_mapping=positional_logical_mapping,
        logical_physical_mapping=logical_physical_mapping,
        method="inverse",
    )
    mit_value = counts.expectation(mit_count, z=[1, 2])
    # print("idea", idea_value)
    # print("mit", mit_value)

    mit = ReadoutMit(execute=run)
    mit.cals_from_system(cal_qubits, shots=100000, method="global")
    mit_value2 = mit.expectation(
        raw_count,
        z=[4, 5],
        positional_logical_mapping=positional_logical_mapping,
        logical_physical_mapping=logical_physical_mapping,
        method="inverse",
    )

    # print("mit1", mit_value1)
    # print("mit2", mit_value2)
    np.testing.assert_allclose(idea_value, mit_value, atol=3 * 1e-2)
    np.testing.assert_allclose(idea_value, mit_value1, atol=3 * 1e-2)
    np.testing.assert_allclose(idea_value, mit_value2, atol=3 * 1e-2)


def test_readout_mit_rejects_repeated_measurements():
    # e.g. a qubit measured twice in a circuit with mid-circuit measurements
    mit = ReadoutMit(execute=run)
    with pytest.raises(ValueError, match="more than once"):
        mit.mapping_preprocess(
            {"01": 50, "10": 50}, [0], positional_logical_mapping={0: 0, 1: 0}
        )


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("zero_to_one, one_to_zero", [(2, 10), (1, 18)])
def test_square_feasible_initial_point(zero_to_one, one_to_zero):
    calibration = [
        {"0": 100 - zero_to_one, "1": zero_to_one},
        {"0": one_to_zero, "1": 100 - one_to_zero},
    ]
    mit = ReadoutMit(execute=lambda circuits, shots: calibration)
    mit.cals_from_system([0], shots=100, method="local")
    counts_in = {"0": 100 * one_to_zero, "1": 100 * zero_to_one}
    corrected = mit.apply_correction(counts_in, [0], method="square")
    np.testing.assert_allclose(
        [corrected[k] for k in counts_in], list(counts_in.values())
    )


def test_square_ill_conditioned_calibration():
    mit = ReadoutMit(execute=run)
    matrix = np.array([[0.500005, 0.499995], [0.499995, 0.500005]])
    mit.cal_qubits = [0]
    mit.single_qubit_cals = [matrix]
    expected = np.array([0.8, 0.2])
    observed = matrix @ expected
    corrected = mit.mitigate_probability(observed, method="square")
    np.testing.assert_allclose(corrected, expected, atol=1e-7)
    gradient = matrix.T @ (matrix @ corrected - observed)
    np.testing.assert_allclose(corrected @ (gradient - gradient.min()), 0, atol=1e-12)


def test_square_reports_iteration_limit():
    mit = ReadoutMit(execute=run)
    calibration = np.array([[0.55, 0.45], [0.45, 0.55]])
    mit.cal_qubits = [0, 1, 2]
    mit.single_qubit_cals = [calibration] * 3
    weights = np.arange(1, 9, dtype=float) ** 2
    observed = mit.get_matrix() @ (weights / weights.sum())
    with pytest.warns(RuntimeWarning, match="simplex duality gap"):
        corrected = mit.mitigate_probability(observed, method="square")
    np.testing.assert_allclose(corrected.sum(), 1.0)
    assert np.all(corrected >= 0.0)
