import sys
import os
import numpy as np
import pytest
from pytest_lazyfixture import lazy_fixture as lf
from scipy.optimize import minimize

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)
import tensorcircuit as tc
from tensorcircuit.noisemodel import NoiseConf, circuit_with_noise
from tensorcircuit.channels import (
    depolarizingchannel,
    amplitudedampingchannel,
    phasedampingchannel,
    resetchannel,
    composedkraus,
    generaldepolarizingchannel,
)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_channel_identity(backend):
    cs = depolarizingchannel(0.1, 0.15, 0.2)
    tc.channels.single_qubit_kraus_identity_check(cs)
    cs = amplitudedampingchannel(0.25, 0.3)
    tc.channels.single_qubit_kraus_identity_check(cs)
    cs = phasedampingchannel(0.6)
    tc.channels.single_qubit_kraus_identity_check(cs)
    cs = resetchannel()
    tc.channels.single_qubit_kraus_identity_check(cs)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_dep(backend):
    cs = tc.channels.generaldepolarizingchannel(0.1, 1)
    tc.channels.kraus_identity_check(cs)

    cs = tc.channels.generaldepolarizingchannel([0.1, 0.1, 0.1], 1)
    tc.channels.kraus_identity_check(cs)

    cs = tc.channels.generaldepolarizingchannel(0.02, 2)
    tc.channels.kraus_identity_check(cs)

    cs3 = tc.channels.generaldepolarizingchannel(0.01, 3)
    tc.channels.kraus_identity_check(cs3)

    cs2 = tc.channels.isotropicdepolarizingchannel(0.02 * 15, 2)
    for c1, c2 in zip(cs, cs2):
        np.testing.assert_allclose(c1.tensor, c2.tensor)

    with pytest.raises(ValueError):
        tc.channels.generaldepolarizingchannel(0.5, 1)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_dep_tensor_strength(backend):
    def f(p):
        c = tc.DMCircuit(2)
        c.h(0)
        c.cnot(0, 1)
        c.apply_general_kraus(tc.channels.isotropicdepolarizingchannel(p, 2), [(0, 1)])
        c.apply_general_kraus(
            tc.channels.generaldepolarizingchannel([p / 3, 0.0, p / 6], 1), [(1,)]
        )
        return tc.backend.real(c.expectation_ps(x=[0, 1]))

    v, g = tc.backend.jit(tc.backend.value_and_grad(f))(
        tc.backend.convert_to_tensor(0.3)
    )
    # <XX> = (1 - 16p/15) (1 - p/3) for the two channels above
    np.testing.assert_allclose(v, 0.68 * 0.9, atol=1e-5)
    np.testing.assert_allclose(g, -16 / 15 * 0.9 - 0.68 / 3, atol=1e-5)

    # the identity weight of a Python number stays exact at the fully depolarizing end
    cs = tc.channels.isotropicdepolarizingchannel(1.0, 2)
    np.testing.assert_allclose(tc.backend.numpy(cs[0].tensor), 0, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_rep_transformation(backend):
    kraus_set = []
    kraus_set.append(tc.channels.phasedampingchannel(0.2))
    kraus_set.append(tc.channels.resetchannel())
    kraus_set.append(tc.channels.generaldepolarizingchannel(0.1, 1))
    kraus_set.append(tc.channels.phasedampingchannel(0.5))

    density_set = []
    dx = np.array([[0.5, 0.5], [0.5, 0.5]])
    dy = np.array([[0.5, 0.5 * 1j], [-0.5 * 1j, 0.5]])
    density_set.append(dx)
    density_set.append(dy)
    density_set.append(0.1 * dx + 0.9 * dy)

    for density_matrix in density_set:
        for kraus in kraus_set:
            tc.channels.check_rep_transformation(kraus, density_matrix, verbose=False)

    kraus = tc.channels.generaldepolarizingchannel(0.01, 2)
    density_matrix = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
        ]
    )
    tc.channels.check_rep_transformation(kraus, density_matrix, verbose=False)

    # test
    choi = np.zeros([4, 4])
    kraus = tc.channels.choi_to_kraus(choi)
    np.testing.assert_allclose(kraus, [np.zeros([2, 2])], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_thermal(backend):
    t2 = 100
    time = 100

    t1 = 180
    kraus = tc.channels.thermalrelaxationchannel(t1, t2, time, "AUTO", 0.1)
    supop1 = tc.channels.kraus_to_super(kraus)

    kraus = tc.channels.thermalrelaxationchannel(t1, t2, time, "ByKraus", 0.1)
    supop2 = tc.channels.kraus_to_super(kraus)

    np.testing.assert_allclose(supop1, supop2, atol=1e-5)

    t1 = 80
    kraus = tc.channels.thermalrelaxationchannel(t1, t2, time, "AUTO", 0.1)
    supop1 = tc.channels.kraus_to_super(kraus)

    kraus = tc.channels.thermalrelaxationchannel(t1, t2, time, "ByChoi", 0.1)
    supop2 = tc.channels.kraus_to_super(kraus)

    np.testing.assert_allclose(supop1, supop2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_thermal_jit_grad(backend, highp):
    def f(t1, t2, t, method):
        c = tc.DMCircuit(1)
        c.h(0)
        kraus = tc.channels.thermalrelaxationchannel(t1, t2, t, method, 0)
        c.apply_general_kraus(kraus, [(0,)])
        return tc.backend.real(c.expectation_ps(x=[0]) + c.expectation_ps(z=[0]))

    t = tc.backend.convert_to_tensor(3.0)
    # ByKraus with zero excited-state population used to give a nan gradient
    g1 = tc.backend.grad(lambda t: f(50.0, 30.0, t, "ByKraus"))(t)
    g2 = tc.backend.grad(lambda t: f(50.0, 30.0, t, "ByChoi"))(t)
    np.testing.assert_allclose(g1, g2, atol=1e-8)

    # AUTO is jitable with tensor T1, T2 on either side of T1 = T2
    auto = tc.backend.jit(lambda t1, t2: f(t1, t2, t, "AUTO"))
    for t1, t2 in [(50.0, 30.0), (30.0, 50.0)]:
        np.testing.assert_allclose(
            auto(tc.backend.convert_to_tensor(t1), tc.backend.convert_to_tensor(t2)),
            f(t1, t2, t, "AUTO"),
            atol=1e-8,
        )

    # a small nonzero excited-state population keeps the |0> -> |1> transition
    def excite(t1, t2):
        c = tc.DMCircuit(1)
        kraus = tc.channels.thermalrelaxationchannel(t1, t2, 3.0, "AUTO", 0.0005)
        c.apply_general_kraus(kraus, [(0,)])
        rho = c.densitymatrix()
        return tc.backend.real(rho[1, 1]), tc.backend.real(rho[0, 0] + rho[1, 1])

    p1, tr = tc.backend.jit(excite)(
        tc.backend.convert_to_tensor(50.0), tc.backend.convert_to_tensor(30.0)
    )
    np.testing.assert_allclose(p1, 0.0005 * (1 - np.exp(-3 / 50)), atol=1e-10)
    np.testing.assert_allclose(tr, 1.0, atol=1e-10)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_noisecircuit(backend):
    # Monte carlo simulation
    def noisecircuit(X):
        n = 1
        c = tc.Circuit(n)
        c.x(0)
        # noise = tc.channels.thermalrelaxationchannel(300, 400, 1000, "AUTO", 0)
        # c.general_kraus(noise, 0, status=X)
        c.thermalrelaxation(
            0,
            t1=300,
            t2=400,
            time=1000,
            method="ByChoi",
            excitedstatepopulation=0,
            status=X,
        )

        val = c.expectation_ps(z=[0])
        return val

    noisec_vmap = tc.backend.vmap(noisecircuit, vectorized_argnums=0)
    noisec_jit = tc.backend.jit(noisec_vmap)

    nmc = 1000
    X = tc.backend.implicit_randu(nmc)
    valuemc = sum(tc.backend.numpy(noisec_jit(X))) / nmc

    # Density matrix simulation
    def noisecircuitdm():
        n = 1
        dmc = tc.DMCircuit(n)
        dmc.x(0)
        dmc.thermalrelaxation(
            0, t1=300, t2=400, time=1000, method="ByChoi", excitedstatepopulation=0
        )
        val = dmc.expectation_ps(z=[0])
        return val

    noisec_jit = tc.backend.jit(noisecircuitdm)
    valuedm = noisec_jit()

    np.testing.assert_allclose(valuemc, valuedm, atol=1e-1)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_readout(backend):
    nqubit = 3
    c = tc.Circuit(nqubit)
    c.X(0)

    value = c.sample_expectation_ps(z=[0, 1, 2])
    valueaim = -1
    np.testing.assert_allclose(value, valueaim, atol=1e-3)

    readout_error = []
    readout_error.append([0.9, 0.75])  # readout error of qubit 0
    readout_error.append([0.4, 0.7])  # readout error of qubit 1
    readout_error.append([0.7, 0.9])  # readout error of qubit 2

    # readout_error is a list
    value = c.sample_expectation_ps(z=[0, 1, 2], readout_error=readout_error)
    valueaim = 0.04
    np.testing.assert_allclose(value, valueaim, atol=1e-1)

    # readout_error is a tensor
    readout_error = tc.array_to_tensor(readout_error)
    value = c.sample_expectation_ps(z=[0, 1, 2], readout_error=readout_error)
    valueaim = 0.04
    np.testing.assert_allclose(value, valueaim, atol=1e-1)

    # test jitble
    def jitest(readout_error):
        nqubit = 3
        c = tc.Circuit(nqubit)
        c.X(0)
        return c.sample_expectation_ps(z=[0, 1, 2], readout_error=readout_error)

    calvalue = tc.backend.jit(jitest)
    value = calvalue(readout_error)
    valueaim = 0.04
    np.testing.assert_allclose(value, valueaim, atol=1e-1)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_noisesample(backend):
    readout_error = []
    readout_error.append([0.9, 0.75])  # readout error of qubit 0
    readout_error.append([0.4, 0.7])  # readout error of qubit 1
    readout_error.append([0.7, 0.9])  # readout error of qubit 2

    c = tc.Circuit(3)
    c.H(0)
    c.cnot(0, 1)

    # single sample: tuple of (config, probability)
    single = c.sample(allow_state=True, readout_error=readout_error)
    assert len(single) == 2
    assert tc.backend.shape_tuple(single[0]) == (3,)
    assert 0.0 <= float(tc.backend.numpy(single[1])) <= 1.0

    # batch=8: list of 8 (config, probability) pairs
    batched = c.sample(batch=8, allow_state=True, readout_error=readout_error)
    assert len(batched) == 8
    for conf, prob in batched:
        assert tc.backend.shape_tuple(conf) == (3,)
        assert 0.0 <= float(tc.backend.numpy(prob)) <= 1.0

    # seeded determinism: same random_generator yields identical samples
    key = tc.backend.get_random_state(42)
    s1 = c.sample(
        batch=8,
        allow_state=True,
        readout_error=readout_error,
        random_generator=key,
    )
    key = tc.backend.get_random_state(42)
    s2 = c.sample(
        batch=8,
        allow_state=True,
        readout_error=readout_error,
        random_generator=key,
    )
    np.testing.assert_allclose(tc.backend.numpy(s1[0][0]), tc.backend.numpy(s2[0][0]))
    np.testing.assert_allclose(tc.backend.numpy(s1[0][1]), tc.backend.numpy(s2[0][1]))

    # count_dict_bin format sums to the batch size
    key = tc.backend.get_random_state(42)
    bs = c.sample(
        batch=1000,
        allow_state=True,
        format_="count_dict_bin",
        random_generator=key,
    )
    assert sum(bs.values()) == 1000

    key = tc.backend.get_random_state(42)
    bs = c.sample(
        batch=1000,
        allow_state=True,
        readout_error=readout_error,
        format_="count_dict_bin",
        random_generator=key,
    )
    assert sum(bs.values()) == 1000

    # test jitble
    def jitest(readout_error):
        c = tc.Circuit(3)
        c.H(0)
        c.cnot(0, 1)
        return c.sample(batch=8, allow_state=True, format_="sample_int")

    calsample = tc.backend.jit(jitest)
    sampletest = calsample(readout_error)
    assert tc.backend.shape_tuple(sampletest) == (8,)
    assert int(tc.backend.numpy(sampletest).max()) < 8
    assert int(tc.backend.numpy(sampletest).min()) >= 0


# mitigate readout error
def miti_readout_circ(nqubit):
    miticirc = []
    for i in range(2**nqubit):
        name = "{:0" + str(nqubit) + "b}"
        lisbs = [int(x) for x in name.format(i)]
        c = tc.Circuit(nqubit)
        for k in range(nqubit):
            if lisbs[k] == 1:
                c.X(k)
        miticirc.append(c)
    return miticirc


def probability_bs(bs):
    nqubit = len(list(bs.keys())[0])
    probability = [0] * 2**nqubit
    shots = sum([bs[s] for s in bs])
    for s in bs:
        probability[int(s, 2)] = bs[s] / shots
    return probability


def mitigate_probability(probability_noise, calmatrix, method="inverse"):
    if method == "inverse":
        X = np.linalg.inv(calmatrix)
        Y = probability_noise
        probability_cali = X @ Y
    else:  # method="square"

        def fun(x):
            return sum((probability_noise - calmatrix @ x) ** 2)

        x0 = np.random.rand(len(probability_noise))
        cons = {"type": "eq", "fun": lambda x: 1 - sum(x)}
        bnds = tuple((0, 1) for x in x0)
        res = minimize(fun, x0, method="SLSQP", constraints=cons, bounds=bnds, tol=1e-6)
        probability_cali = res.x
    return probability_cali


def mitigate_readout(nqubit, circ, readout_error):
    key = tc.backend.get_random_state(42)
    keys = []
    for _ in range(2**nqubit):
        key, subkey = tc.backend.random_split(key)
        keys.append(subkey)

    # calibration matrix
    miticirc = miti_readout_circ(nqubit)
    shots = 100000
    calmatrix = np.zeros((2**nqubit, 2**nqubit))
    for i in range(2**nqubit):
        c = miticirc[i]
        bs = c.sample(
            batch=shots,
            allow_state=True,
            readout_error=readout_error,
            format_="count_dict_bin",
            random_generator=keys[i],
        )
        for s in bs:
            calmatrix[int(s, 2)][i] = bs[s] / shots

    key, subkey = tc.backend.random_split(key)
    bs = circ.sample(
        batch=shots, allow_state=True, format_="count_dict_bin", random_generator=subkey
    )
    probability_perfect = probability_bs(bs)
    print("probability_without_readouterror", probability_perfect)

    key, subkey = tc.backend.random_split(key)
    bs = circ.sample(
        batch=shots,
        allow_state=True,
        readout_error=readout_error,
        format_="count_dict_bin",
        random_generator=subkey,
    )
    probability_noise = probability_bs(bs)
    print("probability_with_readouterror", probability_noise)

    probability_miti = mitigate_probability(
        probability_noise, calmatrix, method="inverse"
    )
    print("mitigate_readouterror_method1", probability_miti)

    probability_miti = mitigate_probability(
        probability_noise, calmatrix, method="square"
    )
    print("mitigate_readouterror_method2", probability_miti)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_readout_mitigate(backend):
    nqubit = 3
    c = tc.Circuit(nqubit)
    c.H(0)
    c.cnot(0, 1)
    c.X(2)

    readout_error = []
    readout_error.append([0.9, 0.75])  # readout error of qubit 0, p0|0=0.9, p1|1=0.75
    readout_error.append([0.4, 0.7])  # readout error of qubit 1
    readout_error.append([0.7, 0.9])  # readout error of qubit 2

    mitigate_readout(nqubit, c, readout_error)


def test_valid_kraus_operators():
    # Test with phase damping channel - should pass
    kraus = phasedampingchannel(0.3)
    assert tc.DMCircuit.check_kraus(kraus) is True

    # Test with depolarizing channel - should pass
    kraus = depolarizingchannel(0.1, 0.1, 0.1)
    assert tc.DMCircuit.check_kraus(kraus) is True

    # Test with reset channel - should pass
    kraus = resetchannel()
    assert tc.DMCircuit.check_kraus(kraus) is True

    # Test with amplitude damping channel - should pass
    kraus = amplitudedampingchannel(0.2, 0.3)
    assert tc.DMCircuit.check_kraus(kraus) is True


def test_invalid_kraus_operators():
    # Create invalid Kraus operators that don't sum to identity
    invalid_kraus = [
        tc.gates.Gate(np.array([[1.0, 0], [0, 1.0]])),
        tc.gates.Gate(np.array([[1.0, 0], [0, 1.0]])),
    ]

    with pytest.raises(ValueError):
        tc.DMCircuit.check_kraus(invalid_kraus)


def test_single_kraus_operator():
    # Test with single unitary operator (should pass)
    kraus = [tc.gates.Gate(np.array([[1.0, 0], [0, 1.0]]))]
    assert tc.DMCircuit.check_kraus(kraus) is True


def test_non_square_matrices():
    # Test with non-square matrices (should raise error during matmul)
    invalid_kraus = [
        tc.gates.Gate(np.array([[1.0, 0]])),
    ]
    with pytest.raises(ValueError):
        tc.DMCircuit.check_kraus(invalid_kraus)


def test_multi_qubit_kraus_operators():
    # multi-qubit Kraus operators are stored as [2] * (2 * n) leg tensors and must
    # be reshaped to square matrices before the completeness check, mirroring
    # ``channels.kraus_identity_check``.
    kraus = generaldepolarizingchannel(0.02, 2)
    assert tc.DMCircuit.check_kraus(kraus) is True

    kraus = generaldepolarizingchannel(0.01, 3)
    assert tc.DMCircuit.check_kraus(kraus) is True


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_composedkraus(backend):
    # requires at least two channels
    a = tc.channels.generaldepolarizingchannel(0.1, 1)
    with pytest.raises(ValueError):
        composedkraus(a)
    with pytest.raises(ValueError):
        composedkraus()

    b = tc.channels.phasedampingchannel(0.3)
    c = tc.channels.amplitudedampingchannel(0.2, 0.4)

    # m=2 path: direct pairwise Kraus multiplication, operators identical
    comp2 = composedkraus(a, b)
    ref2 = []
    for i in a:
        for j in b:
            ref2.append(tc.backend.reshapem(i.tensor) @ tc.backend.reshapem(j.tensor))
    comp2_m = [tc.backend.reshapem(g.tensor) for g in comp2]
    np.testing.assert_allclose(comp2_m, ref2, atol=1e-12)
    assert len(comp2) == len(a) * len(b)

    # m>=3 path: superoperator round-trip, channel-equivalent (not operator-identical)
    channels = [a, b, c]
    comp3 = composedkraus(*channels)
    # operator count bounded by D^2 = (2^1)^2 = 4
    assert len(comp3) <= 4

    super_composed = tc.channels.kraus_to_super(comp3)
    super_seq = tc.channels.kraus_to_super(channels[0])
    for ch in channels[1:]:
        super_seq = super_seq @ tc.channels.kraus_to_super(ch)
    np.testing.assert_allclose(super_composed, super_seq, atol=1e-6)

    # longer chain (m=6) must stay bounded and remain channel-equivalent
    chain = [a, b, c, a, b, c]
    comp6 = composedkraus(*chain)
    assert len(comp6) <= 4
    super_composed6 = tc.channels.kraus_to_super(comp6)
    super_seq6 = tc.channels.kraus_to_super(chain[0])
    for ch in chain[1:]:
        super_seq6 = super_seq6 @ tc.channels.kraus_to_super(ch)
    np.testing.assert_allclose(super_composed6, super_seq6, atol=1e-6)

    # channel action on a density matrix matches sequential application.
    # composedkraus(k0, k1, ..., k_{m-1}) composes with k0 outermost, i.e. the
    # rightmost channel is applied first to the state (matches the m=2 pairwise
    # {K_i L_j} semantics where kraus1 is the outer operator).
    rho = np.array([[0.7, 0.3 + 0.1j], [0.3 - 0.1j, 0.3]])
    rho_from_composed = tc.channels.evol_kraus(rho, comp6)
    rho_seq = rho
    for ch in reversed(chain):
        rho_seq = tc.channels.evol_kraus(rho_seq, ch)
    np.testing.assert_allclose(rho_from_composed, rho_seq, atol=1e-6)

    # cross-check m=2 and m=3 produce the same channel action on a state
    rho_m2 = tc.channels.evol_kraus(rho, composedkraus(a, b))
    rho_m2_seq = tc.channels.evol_kraus(tc.channels.evol_kraus(rho, b), a)
    np.testing.assert_allclose(rho_m2, rho_m2_seq, atol=1e-6)


def test_composedkraus_m3_jit(jaxb):
    # Regression: the m>=3 path used to branch on singular values
    # (``if e > atol``) and crashed under jax.jit with
    # TracerBoolConversionError. It now caps Kraus count at D^2 via a
    # static-integer loop, so it must trace.
    ch = [
        tc.channels.depolarizingchannel(0.1, 0.1, 0.1),
        tc.channels.phasedampingchannel(0.3),
        tc.channels.amplitudedampingchannel(0.2, 0.4),
    ]
    D = 2

    def composed_super():
        comp = composedkraus(*ch)
        # output length is fixed at D^2 (may include zero operators)
        assert len(comp) == D * D
        return tc.channels.kraus_to_super(comp)

    jit_super = tc.backend.jit(composed_super)()
    eager_super = tc.channels.kraus_to_super(composedkraus(*ch))
    np.testing.assert_allclose(jit_super, eager_super, atol=1e-6)

    # still trace-preserving: sum_k K_k^\dagger K_k == I
    comp = composedkraus(*ch)
    kk = [tc.backend.reshapem(g.tensor) for g in comp]
    s = sum(tc.backend.adjoint(k) @ k for k in kk)
    np.testing.assert_allclose(s, np.eye(D), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("count", [2, 3, 6])
@pytest.mark.parametrize("superposition", [False, True])
def test_composedkraus_normalized_trajectories(backend, count, superposition):
    channel = tc.channels.depolarizingchannel(0.25, 0.25, 0.25)
    combined = composedkraus(*([channel] * count))
    initial = np.array([np.sqrt(0.7), 1j * np.sqrt(0.3)] if superposition else [1, 0])
    initial = tc.array_to_tensor(initial)
    noise = NoiseConf()
    noise.add_noise("i", combined)
    circuit = tc.Circuit(1, inputs=initial)
    circuit.i(0)
    density = tc.DMCircuit(1, inputs=initial)
    density.i(0)
    reference = tc.backend.numpy(circuit_with_noise(density, noise).densitymatrix())
    sequential = np.outer(tc.backend.numpy(initial), tc.backend.numpy(initial).conj())
    for _ in range(count):
        sequential = tc.channels.evol_kraus(sequential, channel)
    np.testing.assert_allclose(reference, tc.backend.numpy(sequential), atol=1e-6)

    def trajectory(status):
        return circuit_with_noise(circuit, noise, status).state()

    compiled = tc.backend.jit(trajectory)
    weights = [
        np.linalg.norm(tc.backend.numpy(k.tensor) @ tc.backend.numpy(initial)) ** 2
        for k in combined
    ]
    ensemble = np.zeros((2, 2), dtype=np.complex128)
    cumulative = 0.0
    for weight in weights:
        if weight > 1e-7:
            status = tc.backend.convert_to_tensor([cumulative + weight / 2])
            state = tc.backend.numpy(trajectory(status))
            np.testing.assert_allclose(np.vdot(state, state), 1, atol=1e-6)
            compiled_state = tc.backend.numpy(compiled(status))
            np.testing.assert_allclose(compiled_state, state, atol=1e-6)
            ensemble += weight * np.outer(state, state.conj())
        cumulative += weight
    np.testing.assert_allclose(ensemble, reference, atol=1e-6)
    assert combined.is_unitary is (count == 2)
    assert not composedkraus(combined, tc.channels.resetchannel()).is_unitary


def test_readout_probability_shape(npb):
    readout = tc.Circuit(2).readouterror_bs
    identity = [1.0, 1.0]
    probs = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(readout([identity, identity], probs), probs.ravel())
    np.testing.assert_allclose(readout([], np.array(1.0)), [1.0])
    with pytest.raises(ValueError):
        readout([identity], probs)
