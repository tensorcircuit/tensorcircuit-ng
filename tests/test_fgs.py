import numpy as np
import pytest
from pytest_lazyfixture import lazy_fixture as lf
import tensorflow as tf
from scipy.linalg import expm

import tensorcircuit as tc

F = tc.fgs.FGSSimulator
FT = tc.fgs.FGSTestSimulator


@pytest.fixture
def requires_openfermion():
    pytest.importorskip("openfermion")


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_cmatrix(backend, highp):
    import openfermion

    def asymmetric_hopping(J, gamma, i, j, L):
        m0 = tc.fgs.onehot_matrix(i, j, 2 * L) - tc.fgs.onehot_matrix(
            j + L, i + L, 2 * L
        )
        m = (J + gamma) * m0 + (J - gamma) * tc.backend.adjoint(m0)
        return m / 2

    def asymmetric_hopping_jw(J, gamma, i, j, L):
        op = (J + gamma) * openfermion.FermionOperator(f"{str(i)}^ {str(j)}") + np.conj(
            J - gamma
        ) * openfermion.FermionOperator(f"{str(j)}^ {str(i)}")
        sop = openfermion.transforms.jordan_wigner(op)
        m = openfermion.get_sparse_operator(sop, n_qubits=L).todense()
        return m

    c = tc.fgs.FGSSimulator(4, [0])
    c1 = tc.fgs.FGSTestSimulator(4, [0])
    c.evol_hp(0, 1, 1.2)
    c1.evol_hp(0, 1, 1.2)
    c.evol_icp(2, 0.5)
    c1.evol_icp(2, 0.5)
    c.evol_cp(0, -0.8)
    c1.evol_cp(0, -0.8)
    c.evol_sp(1, 0, 0.5)
    c1.evol_sp(1, 0, 0.5)
    c.evol_ghamiltonian(asymmetric_hopping(1, 0.5, 0, 2, 4))
    c1.evol_ghamiltonian(np.array(asymmetric_hopping_jw(1, 0.5, 0, 2, 4)))
    c.evol_sp(1, 2, 1.5)
    c1.evol_sp(1, 2, 1.5)
    c.evol_ihamiltonian(c.chemical_potential(1.0, 1, 4))
    c1.evol_ihamiltonian(c1.chemical_potential_jw(1.0, 1, 4))
    np.testing.assert_allclose(
        c1.get_cmatrix_majorana(), c.get_cmatrix_majorana(), atol=1e-5
    )
    np.testing.assert_allclose(c1.get_cmatrix(), c.get_cmatrix(), atol=1e-5)
    np.testing.assert_allclose(c1.entropy([0, 2]), c.entropy([0, 2]), atol=1e-5)
    np.testing.assert_allclose(
        c1.renyi_entropy(2, [1]), c.renyi_entropy(2, [1]), atol=1e-5
    )


def test_full_trace():
    c = tc.FGSSimulator(4)
    with pytest.raises(ValueError):
        c.entropy([0, 1, 2, 3])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_entropy_stability_and_ad(backend):
    # entropy() must stay finite on the default complex64 backend: eigh can
    # return eigenvalues slightly above 1, and the (1 - lbd) * log(1 - lbd + eps)
    # term then hits log(negative)/log(0). The eps floor is also below float32
    # machine epsilon, so under jit 0 * log(0) = NaN unless the 0*log(0)=0
    # convention is applied explicitly. Verifies clip + where are AD/jit-safe.
    N = 6
    hc = (
        tc.fgs.FGSSimulator.hopping(1.0, 0, 1, N)
        + tc.fgs.FGSSimulator.hopping(1.0, 2, 3, N)
        + tc.fgs.FGSSimulator.hopping(1.0, 4, 5, N)
        + tc.fgs.FGSSimulator.sc_pairing(1.2, 0, 1, N)
        + tc.fgs.FGSSimulator.sc_pairing(1.2, 2, 3, N)
        + tc.fgs.FGSSimulator.chemical_potential(0.3, 0, N)
        - tc.fgs.FGSSimulator.chemical_potential(0.3, 1, N)
    )
    c = tc.fgs.FGSSimulator(N, hc=hc)
    s = c.entropy([0, 1, 2])
    assert np.isfinite(s)
    # ~ln(2): one bit of entanglement, sanity bound
    assert 0.6 < float(np.real(s)) < 0.8

    # pure-state (product) limit: eigenvalues hit 0/1 exactly -> entropy 0,
    # must remain finite (the boundary that produced NaN under jit).
    c0 = tc.fgs.FGSSimulator(N, filled=[0, 1])
    s0 = c0.entropy([0, 1])
    assert np.isfinite(s0)
    assert abs(float(np.real(s0))) < 1e-5

    # clip/where primitives must support jit and grad.
    def entropy_of(t):
        h = tc.fgs.FGSSimulator.hopping(t, 0, 1, N)
        return tc.fgs.FGSSimulator(N, hc=h).entropy([0, 1])

    if tc.backend.name != "numpy":
        t0 = tc.backend.convert_to_tensor(0.5, "float32")
        sjit = tc.backend.jit(entropy_of)(t0)
        assert np.isfinite(sjit)
        g = tc.backend.grad(entropy_of)(t0)
        assert np.isfinite(g)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_otoc(backend, highp):
    c = tc.FGSSimulator(4, [0, 1])
    c1 = tc.fgs.FGSTestSimulator(4, [0, 1])
    h = c.hopping(0.6, 1, 2, 4)
    h += c.hopping(-0.8, 3, 2, 4)
    h += c.chemical_potential(0.3, 2, 4)
    h1 = c1.hopping_jw(0.6, 1, 2, 4)
    h1 += c1.hopping_jw(-0.8, 3, 2, 4)
    h1 += c1.chemical_potential_jw(0.3, 2, 4)
    c.evol_hamiltonian(h)
    m = c.get_cmatrix(now_i=True, now_j=False)
    m0 = c1.get_ot_cmatrix(h1)
    np.testing.assert_allclose(m, m0, atol=1e-5)
    m = c.get_cmatrix(now_i=False, now_j=True)
    m0 = c1.get_ot_cmatrix(h1, now_i=False)
    np.testing.assert_allclose(m, m0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_fgs_ad(backend, highp):
    import optax

    N = 18

    def f(chi):
        c = tc.fgs.FGSSimulator(N, [0])
        for i in range(N - 1):
            c.evol_hp(i, i + 1, chi[i])
        cm = c.get_cmatrix()
        return -tc.backend.real(1 - cm[N, N])

    chi_vg = tc.backend.jit(tc.backend.value_and_grad(f))

    if tc.backend.name == "tensorflow":
        opt = tc.backend.optimizer(tf.keras.optimizers.Adam(1e-2))
    else:
        opt = tc.backend.optimizer(optax.adam(1e-2))

    param = tc.backend.ones([N - 1], dtype="float64")
    for _ in range(300):
        vs, gs = chi_vg(param)
        param = opt.update(gs, param)

    np.testing.assert_allclose(vs, -0.9986, atol=1e-2)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_hamiltonian_generation(backend):
    hc = F.chemical_potential(0.8, 0, 3)
    h1 = FT.get_hmatrix(hc, 3) + 0.4 * tc.backend.eye(2**3)
    # constant shift
    h2 = FT.chemical_potential_jw(0.8, 0, 3)
    np.testing.assert_allclose(h1, h2, atol=1e-5)

    hc = F.hopping(0.8j, 0, 1, 3)
    h1 = FT.get_hmatrix(hc, 3)
    h2 = FT.hopping_jw(0.8j, 0, 1, 3)
    np.testing.assert_allclose(h1, h2, atol=1e-5)

    hc = F.sc_pairing(0.8, 1, 0, 3)
    h1 = FT.get_hmatrix(hc, 3)
    h2 = FT.sc_pairing_jw(0.8, 1, 0, 3)
    np.testing.assert_allclose(h1, h2, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_ground_state(backend, highp):
    N = 3
    hc = (
        F.hopping(1.0, 0, 1, N)
        + F.hopping(1.0, 1, 2, N)
        + F.chemical_potential(0.4, 0, N)
        - F.chemical_potential(0.4, 1, N)
        + F.sc_pairing(0.8, 0, 1, N)
    )

    c = F(N, hc=hc)
    c1 = FT(N, hc=hc)

    np.testing.assert_allclose(c.get_cmatrix(), c1.get_cmatrix(), atol=1e-6)
    np.testing.assert_allclose(c1.entropy([0]), c.entropy([0]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_post_select(backend, highp):
    for ind in [0, 1, 2]:
        for keep in [0, 1]:
            c = F(3, filled=[0, 2])
            c.evol_hp(0, 1, 0.2)
            c.evol_cp(0, 0.5)
            c.evol_hp(1, 2, 0.3j)
            c.evol_cp(1, -0.8)
            c.evol_sp(0, 2, 0.3)
            c.post_select(ind, keep)
            c1 = FT(3, filled=[0, 2])
            c1.evol_hp(0, 1, 0.2)
            c1.evol_cp(0, 0.5)
            c1.evol_hp(1, 2, 0.3j)
            c1.evol_cp(1, -0.8)
            c1.evol_sp(0, 2, 0.3)
            c1.post_select(ind, keep)
            np.testing.assert_allclose(c.get_cmatrix(), c1.get_cmatrix(), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_post_select_cmatrix_refresh(backend, highp):
    sim_post = tc.FGSSimulator(L=2, filled=[0])
    sim_post.evol_hp(0, 1, np.pi / 4)
    sim_post.post_select(0, keep=1)
    np.testing.assert_allclose(1 - sim_post.get_cmatrix()[0, 0], 1, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_post_select_jit(backend, highp):
    """Test that post_select works correctly within JIT compilation."""

    @tc.backend.jit
    def jitted_post_select(keep):
        c = F(3, filled=[0, 2])
        c.evol_hp(0, 1, 0.2)
        c.evol_cp(0, 0.5)
        c.post_select(0, 1)
        c.evol_hp(1, 2, 0.3j)
        c.evol_cp(1, -0.8)
        c.evol_sp(0, 2, 0.3)
        c.post_select(1, keep)
        return c.get_cmatrix()

    def baseline_post_select(keep):
        c = FT(3, filled=[0, 2])
        c.evol_hp(0, 1, 0.2)
        c.evol_cp(0, 0.5)
        c.post_select(0, 1)
        c.evol_hp(1, 2, 0.3j)
        c.evol_cp(1, -0.8)
        c.evol_sp(0, 2, 0.3)
        c.post_select(1, keep)
        return c.get_cmatrix()

    for keep in [0, 1]:
        m = jitted_post_select(tc.backend.convert_to_tensor(keep))
        m1 = baseline_post_select(keep)
        np.testing.assert_allclose(m, m1, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_jittable_measure(backend):
    @tc.backend.jit
    def get_cmatrix(status):
        r = []
        c = F(3, filled=[0])
        c.evol_hp(0, 1, 0.2)
        c.evol_cp(0, 0.5)
        c.evol_hp(1, 2, 0.3j)
        r.append(c.cond_measure(1, status[0]))
        c.evol_cp(1, -0.8)
        r.append(c.cond_measure(2, status[1]))
        r.append(c.cond_measure(1, status[3]))
        c.evol_sp(0, 2, 0.3)
        c.evol_hp(2, 1, 0.2)
        c.evol_hp(0, 1, 0.8)
        return c.get_cmatrix(), tc.backend.stack(r)

    def get_cmatrix_baseline(status):
        r = []
        c = FT(3, filled=[0])
        c.evol_hp(0, 1, 0.2)
        c.evol_cp(0, 0.5)
        c.evol_hp(1, 2, 0.3j)
        r.append(c.cond_measure(1, status[0]))
        c.evol_cp(1, -0.8)
        r.append(c.cond_measure(2, status[1]))
        r.append(c.cond_measure(1, status[3]))
        c.evol_sp(0, 2, 0.3)
        c.evol_hp(2, 1, 0.2)
        c.evol_hp(0, 1, 0.8)
        return c.get_cmatrix(), np.array(r)

    status = np.array([0.2, 0.83, 0.61, 0.07])
    m, his = get_cmatrix(tc.backend.convert_to_tensor(status))
    m1, his1 = get_cmatrix_baseline(status)
    np.testing.assert_allclose(m, m1, atol=1e-5)
    np.testing.assert_allclose(his, his1, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_exp_2body(backend):
    c = F(3, filled=[1])
    np.testing.assert_allclose(c.expectation_2body(4, 1), 1.0, atol=1e-5)
    np.testing.assert_allclose(c.expectation_2body(5, 2), 0.0, atol=1e-5)
    np.testing.assert_allclose(c.expectation_2body(1, 4), 0.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_overlap(backend):
    def compute_overlap(FGScls):
        c = FGScls(3, filled=[0, 2])
        c.evol_hp(0, 1, 1.2)
        c.evol_hp(1, 2, 0.3)
        c.evol_cp(0, 0.5)
        c.evol_sp(0, 2, 0.3)
        c1 = FGScls(3, filled=[0, 2])
        c1.evol_hp(0, 1, 0.2)
        c1.evol_hp(1, 2, 0.6)
        c1.evol_sp(1, 0, -1.1)
        return tc.backend.abs(c.overlap(c1))

    np.testing.assert_allclose(
        compute_overlap(tc.FGSSimulator), compute_overlap(tc.fgs.FGSTestSimulator), 1e-5
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_entanglement_asymmetry(backend, highp):
    def discrete_c(c):
        c.evol_sp(0, 1, 0.3)
        c.evol_sp(1, 3, 1.1)
        c.evol_hp(0, 1, -0.2)
        c.evol_hp(2, 3, 1.4)
        c.evol_hp(3, 4, -0.6)
        c.evol_hp(4, 5, -0.8)
        c.evol_sp(2, 6, 2.1)
        return c

    c = discrete_c(tc.fgs.FGSSimulator(7, filled=[0, 2, 4, 6]))
    c1 = discrete_c(tc.fgs.FGSTestSimulator(7, filled=[0, 2, 4, 6]))
    for k in [2, 3, 4]:
        for traceout in [[1, 2, 4, 5], [2, 3, 5], [0, 3, 4, 5, 6]]:
            sa_ans = c1.renyi_entropy(k, traceout)
            saq_ans = c1.renyi_entanglement_asymmetry(k, traceout)
            np.testing.assert_allclose(
                np.log(c.charge_moment([0 for _ in range(k)], k, traceout))
                * 1
                / (1 - k),
                sa_ans,
                atol=2e-4,
            )
            saq, std = c.renyi_entanglement_asymmetry(
                k, traceout, batch=400, with_std=True
            )
            np.testing.assert_allclose(
                saq,
                saq_ans,
                atol=6 * std,
            )


def test_fgs_entropy_dual_and_validation():
    N = 4
    # Cross-cut hopping (1,2) entangles the two halves; distinct intracell
    # couplings and a chemical potential make non-complementary subsystems
    # differ, so a keep/trace_out routing bug would change the result.
    hc = (
        F.hopping(1.0, 0, 1, N)
        + F.hopping(0.5, 2, 3, N)
        + F.hopping(0.8, 1, 2, N)
        + F.chemical_potential(0.3, 0, N)
    )
    sim = F(N, hc=hc)

    # legacy trace_out == subsystem_to_keep complement
    e_to = sim.entropy([0, 1])
    e_keep = sim.entropy(subsystem_to_keep=[2, 3])
    np.testing.assert_allclose(np.real(e_to), np.real(e_keep), atol=1e-6)
    # None / [] == full system
    np.testing.assert_allclose(
        np.real(sim.entropy()), np.real(sim.entropy([])), atol=1e-6
    )
    # renyi_entropy dual
    r_to = sim.renyi_entropy(2, [0, 1])
    r_keep = sim.renyi_entropy(2, subsystem_to_keep=[2, 3])
    np.testing.assert_allclose(np.real(r_to), np.real(r_keep), atol=1e-6)

    # Asymmetry guard: complementary halves of a pure state have equal
    # entropy, so compare non-complementary subsystems — otherwise a routing
    # bug picking the wrong subsystem would still pass.
    e_01 = np.real(sim.entropy([0, 1]))
    e_02 = np.real(sim.entropy([0, 2]))
    assert not np.isclose(
        e_01, e_02, atol=1e-3
    ), "fixture is symmetric; test is vacuous"

    # validation
    with pytest.raises(ValueError, match="only one of"):
        sim.entropy(subsystem_to_keep=[0], subsystems_to_trace_out=[1])
    with pytest.raises(ValueError, match="out of range"):
        sim.entropy(subsystems_to_trace_out=[N])
    with pytest.raises(ValueError, match="the full system is traced out"):
        sim.entropy([0, 1, 2, 3])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
@pytest.mark.usefixtures("requires_openfermion")
def test_exp_4body(backend, highp):
    # Cross-check the Wick's-theorem fast path ``FGSSimulator.expectation_4body``
    # against the brute-force openfermion reference ``FGSTestSimulator.expectation_4body``
    # (which contracts the full 4-fermion operator against the JW-represented state).
    L = 4
    c = F(L, filled=[0, 2])
    c1 = FT(L, filled=[0, 2])
    for sim in (c, c1):
        sim.evol_hp(0, 1, 0.3)
        sim.evol_hp(2, 3, 0.3)
        sim.evol_sp(0, 3, 0.5)
        sim.evol_sp(0, 2, 0.9)
        sim.evol_cp(0, -0.4)

    # indices >= L denote creation operators (c_{i-L}^dagger); mix creation and
    # annihilation so all four string-building branches are exercised.
    quad_indices = [
        (0, 1, 4, 5),
        (0, 4, 1, 5),
        (0, 4, 2, 6),
        (0, 2, 3, 1),
        (0, 1, 4, 6),
        (1, 0, 6, 7),
        (4, 5, 6, 7),
        (0, 5, 4, 1),
    ]
    for i, j, k, l in quad_indices:
        fast = tc.backend.numpy(c.expectation_4body(i, j, k, l))
        # ``FGSTestSimulator`` is hardcoded to numpy (``npb``), so its result is
        # already a numpy scalar and must not be routed through ``backend.numpy``.
        exact = np.asarray(c1.expectation_4body(i, j, k, l))
        np.testing.assert_allclose(fast, exact, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("precision", ["single", lf("highp")])
@pytest.mark.parametrize("pairing", [False, True])
@pytest.mark.parametrize("chi", [0.0, 1e-9, 0.0199, 0.0201, -0.3, 0.7j, 0.3 - 0.7j])
def test_local_evolution_matches_exponential(backend, precision, pairing, chi):
    filled = [] if pairing else [0]
    actual = tc.FGSSimulator(3, filled=filled)
    reference = tc.FGSSimulator(3, filled=filled)
    if pairing:
        actual.evol_sp(0, 2, chi)
        h = reference.sc_pairing(chi, 0, 2, 3)
    else:
        actual.evol_hp(0, 2, chi)
        h = reference.hopping(chi, 0, 2, 3)
    expected = expm(-1j * tc.backend.numpy(h).astype(np.complex128)) @ tc.backend.numpy(
        reference.alpha
    )
    atol = 1e-6 if tc.dtypestr == "complex64" else 1e-12
    np.testing.assert_allclose(
        tc.backend.numpy(actual.alpha),
        expected,
        atol=atol,
        rtol=atol,
    )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("pairing", [False, True])
@pytest.mark.parametrize("precision", ["single", lf("highp")])
@pytest.mark.parametrize(
    "parameters", [[0.0, 0.0], [1e-9, -1e-9], [0.0199, 0.0], [0.0201, 0.0], [0.3, -0.7]]
)
def test_local_evolution_gradient(backend, precision, pairing, parameters):
    def loss(p):
        sim = tc.FGSSimulator(2, filled=[] if pairing else [0])
        chi = tc.backend.cast(p[0], tc.dtypestr) + 1j * tc.backend.cast(
            p[1], tc.dtypestr
        )
        if pairing:
            sim.evol_sp(0, 1, chi)
        else:
            sim.evol_hp(0, 1, chi)
        c = sim.get_cmatrix()[0, 3 if pairing else 1]
        return tc.backend.real(c) + tc.backend.imag(c)

    p = tc.backend.convert_to_tensor(np.array(parameters, dtype=tc.rdtypestr))
    atol = 1e-6 if tc.dtypestr == "complex64" else 1e-10
    initial = tc.FGSSimulator(2, filled=[] if pairing else [0])
    hamiltonian = initial.sc_pairing if pairing else initial.hopping
    hx = tc.backend.numpy(hamiltonian(1.0, 0, 1, 2)).astype(np.complex128)
    hy = tc.backend.numpy(hamiltonian(1.0j, 0, 1, 2)).astype(np.complex128)
    alpha = tc.backend.numpy(initial.alpha)

    def reference(p):
        evolved = expm(-1j * (p[0] * hx + p[1] * hy)) @ alpha
        c = (evolved @ evolved.conj().T)[0, 3 if pairing else 1]
        return c.real + c.imag

    point = tc.backend.numpy(p).astype(np.float64)
    step = 1e-5
    expected = np.array(
        [
            (reference(point + step * d) - reference(point - step * d)) / (2 * step)
            for d in np.eye(2)
        ]
    )
    actual = tc.backend.grad(loss)(p)
    compiled = tc.backend.jit(tc.backend.grad(loss))(p)
    np.testing.assert_allclose(tc.backend.numpy(actual), expected, atol=atol)
    np.testing.assert_allclose(tc.backend.numpy(compiled), expected, atol=atol)
    if parameters == [0.0, 0.0]:
        np.testing.assert_allclose(
            tc.backend.numpy(actual)[0], 0.5 if pairing else -0.5, atol=atol
        )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("pairing", [False, True])
@pytest.mark.parametrize("direction", [1.0, 1j])
def test_local_evolution_zero_curvature(backend, highp, pairing, direction):
    def population(t):
        sim = tc.FGSSimulator(2, filled=[] if pairing else [0])
        chi = tc.backend.cast(t, tc.dtypestr) * direction
        if pairing:
            sim.evol_sp(0, 1, chi)
        else:
            sim.evol_hp(0, 1, chi)
        return tc.backend.real(sim.get_cmatrix()[0, 0])

    zero = tc.backend.convert_to_tensor(np.array(0.0))
    second = tc.backend.grad(tc.backend.grad(population))
    expected = -0.5 if pairing else 0.5
    np.testing.assert_allclose(tc.backend.numpy(second(zero)), expected, atol=1e-10)
    np.testing.assert_allclose(
        tc.backend.numpy(tc.backend.jit(second)(zero)), expected, atol=1e-10
    )


def test_asymmetry_reuses_larger_status_table(npb, highp):
    sim = tc.FGSSimulator(4, filled=[0])
    sim.evol_sp(1, 2, 0.63)
    angles = np.random.default_rng(114).uniform(-np.pi, np.pi, (12, 4))
    kwargs = dict(n=2, batch=8, subsystem_to_keep=[1, 2], with_std=True)
    reference = sim.renyi_entanglement_asymmetry(status=angles[:8, :2], **kwargs)
    np.testing.assert_allclose(
        sim.renyi_entanglement_asymmetry(status=angles[:8], **kwargs), reference
    )
