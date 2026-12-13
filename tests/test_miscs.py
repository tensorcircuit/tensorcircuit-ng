# pylint: disable=invalid-name

import sys
import os
import subprocess
import warnings
from functools import partial
import numpy as np
import tensorflow as tf
import tensornetwork as tn
import pytest
from pytest_lazyfixture import lazy_fixture as lf

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)
import tensorcircuit as tc
from tensorcircuit import experimental
from tensorcircuit.quantum import PauliString2COO, PauliStringSum2COO
from tensorcircuit.applications.vqes import construct_matrix_v2
from tensorcircuit.applications.physics.baseline import TFIM1Denergy, Heisenberg1Denergy

i, x, y, z = [t.tensor for t in tc.gates.pauli_gates]

# note i is in use!

check_pairs = [
    ([0, 0], np.eye(4)),
    ([0, 1], np.kron(i, x)),
    ([2, 1], np.kron(y, x)),
    ([3, 1], np.kron(z, x)),
    ([3, 2, 2, 0], np.kron(np.kron(np.kron(z, y), y), i)),
    ([0, 1, 1, 1], np.kron(np.kron(np.kron(i, x), x), x)),
]


def test_about():
    print(tc.about())


def test_cite():
    print(tc.cite())
    print(tc.cite("aps"))


def test_ps2coo(tfb):
    for l, a in check_pairs:
        r1 = PauliString2COO(tf.constant(l, dtype=tf.int64))
        np.testing.assert_allclose(tc.backend.to_dense(r1), a, atol=1e-5)


def test_pss2coo(tfb):
    l = [t[0] for t in check_pairs[:4]]
    a = sum([t[1] for t in check_pairs[:4]])
    r1 = PauliStringSum2COO(tf.constant(l, dtype=tf.int64))
    np.testing.assert_allclose(tc.backend.to_dense(r1), a, atol=1e-5)
    l = [t[0] for t in check_pairs[4:]]
    r1 = PauliStringSum2COO(tf.constant(l, dtype=tf.int64), weight=[0.5, 1])
    a = check_pairs[4][1] * 0.5 + check_pairs[5][1] * 1.0
    np.testing.assert_allclose(tc.backend.to_dense(r1), a, atol=1e-5)
    # eager to_dense validates the canonical row-major index order
    np.testing.assert_allclose(tf.sparse.to_dense(r1), a, atol=1e-5)
    # the deprecated tf-native builder stays differentiable in the weights;
    # each gradient is the sum of all entries of the Pauli matrix
    wv = tf.Variable([0.5, 1.0])
    with tf.GradientTape() as tape:
        r2 = tc.quantum.PauliStringSum2COO_tf(l, tf.cast(wv, tf.complex64))
        e = tf.math.real(tf.reduce_sum(r2.values))
    np.testing.assert_allclose(tape.gradient(e, wv), [0.0, 16.0], atol=1e-5)


def _pauli_sum_case():
    rng = np.random.default_rng(7)
    ls = rng.integers(0, 4, size=(8, 4)).tolist()
    ls += [[1, 1, 0, 0], [2, 2, 0, 0], [3, 3, 0, 0], [0, 3, 0, 3], ls[0]]
    w = rng.normal(size=len(ls)) + 0.5j * rng.normal(size=len(ls))
    w[-5:-3] = 1.0
    a = 0
    for s, wi in zip(ls, w):
        m = np.eye(1)
        for p in s:
            m = np.kron(m, [i, x, y, z][p])
        a = a + wi * m
    return ls, w, a


def _sparse_to_numpy(m):
    if hasattr(m, "toarray"):
        return m.toarray()
    return tc.backend.numpy(tc.backend.to_dense(m))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_pss2sparse_backends(backend, fmt):
    ls, w, a = _pauli_sum_case()
    f = tc.quantum.PauliStringSum2COO if fmt == "coo" else tc.quantum.PauliStringSum2CSR
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "TensorFlow has no CSR")
        r = f(ls, tc.backend.convert_to_tensor(w))
    np.testing.assert_allclose(_sparse_to_numpy(r), a, atol=1e-5)
    rnp = f(ls, w, numpy=True)
    np.testing.assert_allclose(rnp.toarray(), a, atol=1e-5)
    np.testing.assert_allclose(
        tc.backend.numpy(tc.quantum.PauliStringSum2Dense(ls, w)), a, atol=1e-5
    )
    # [1, 1, 0, 0] + [2, 2, 0, 0] cancels exactly; host matrices drop the zeros
    assert rnp.nnz == np.count_nonzero(np.abs(a) > 1e-6)
    if fmt == "coo":
        rows, cols = rnp.row.astype(np.int64), rnp.col.astype(np.int64)
        assert np.all(np.diff(rows * a.shape[1] + cols) > 0)
        if tc.backend.name == "pytorch":
            assert r.is_coalesced()


def test_pss2csr_tf_warns(tfb):
    ls, w, a = _pauli_sum_case()
    with pytest.warns(UserWarning):
        r = tc.quantum.PauliStringSum2CSR(ls, w)
    np.testing.assert_allclose(tf.sparse.to_dense(r), a, atol=1e-5)


def test_pss2coo_jax_jit_grad(jaxb):
    ls, w, _ = _pauli_sum_case()
    w = np.real(w).astype(np.float32)
    v = np.random.default_rng(3).normal(size=16).astype(np.complex64)

    def energy(weights, structures):
        h = tc.quantum.PauliStringSum2COO(structures, weights)
        return tc.backend.real(tc.backend.sum(np.conj(v) * (h @ v)))

    grad_ref = np.array(
        [np.real(np.vdot(v, PauliStringSum2COO([s], numpy=True) @ v)) for s in ls]
    )
    # static structures take the grouped path, traced ones the per-term path
    f_traced = tc.backend.jit(tc.backend.value_and_grad(energy))
    f_static = tc.backend.jit(tc.backend.value_and_grad(lambda p: energy(p, ls)))
    for e, g in (f_static(w), f_traced(w, tc.backend.convert_to_tensor(np.array(ls)))):
        np.testing.assert_allclose(e, grad_ref @ w, rtol=1e-4)
        np.testing.assert_allclose(g, grad_ref, rtol=1e-4, atol=1e-4)
    h = tc.quantum.PauliStringSum2COO(ls, w)
    ngroups = len({tuple(p in (1, 2) for p in s) for s in ls})
    assert h.nse == ngroups * 16
    # nested lists of traced entries also take the per-term path
    f_nested = tc.backend.jit(
        lambda s, p: tc.quantum.PauliStringSum2COO(s, p).todense()
    )
    np.testing.assert_allclose(
        f_nested(ls, w), PauliStringSum2COO(ls, w, numpy=True).toarray(), atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("tfb"), lf("torchb")])
def test_pss_weight_precision(backend, highp):
    # weights become global-dtype tensors directly, without a float32 detour
    a = _sparse_to_numpy(PauliStringSum2COO([[3]], [1.0000000001]))
    np.testing.assert_allclose(np.diag(a) - [1, -1], [1e-10, -1e-10], atol=1e-14)
    mvp = tc.quantum.PauliStringSum2MVP([[0], [1]], [1.0000000001, 1.0])
    psi = tc.backend.convert_to_tensor(np.array([1.0, 0.0], dtype=np.complex128))
    r = tc.backend.numpy(mvp(psi))
    np.testing.assert_allclose(r - [1, 1], [1e-10, 0], atol=1e-14)


def test_sparse(benchmark, tfb):
    def sparse(h):
        return PauliStringSum2COO(h)

    h = [[1 for _ in range(12)], [2 for _ in range(12)]]
    h = tf.constant(h, dtype=tf.int64)
    sparse(h)
    benchmark(sparse, h)


def test_dense(benchmark, tfb):
    def dense(h):
        return construct_matrix_v2(h, dtype=tf.complex64)

    h = [[1 for _ in range(12)], [2 for _ in range(12)]]
    h = [[1.0] + hi for hi in h]
    dense(h)
    benchmark(dense, h)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_adaptive_vmap(backend):
    def f(x):
        return x**2

    x = tc.backend.ones([30, 2])

    vf = experimental.adaptive_vmap(f, chunk_size=6)
    np.testing.assert_allclose(vf(x), tc.backend.ones([30, 2]), atol=1e-5)

    vf2 = experimental.adaptive_vmap(f, chunk_size=7)
    np.testing.assert_allclose(vf2(x), tc.backend.ones([30, 2]), atol=1e-5)

    def f2(x):
        return tc.backend.sum(x)

    vf3 = experimental.adaptive_vmap(f2, chunk_size=7)
    np.testing.assert_allclose(vf3(x), 2 * tc.backend.ones([30]), atol=1e-5)

    vf3_jit = tc.backend.jit(vf3)
    np.testing.assert_allclose(vf3_jit(x), 2 * tc.backend.ones([30]), atol=1e-5)

    # chunk_size >= batch_size must degenerate to a single full chunk
    # rather than crashing on an empty concat
    vf4 = experimental.adaptive_vmap(f, chunk_size=64)
    np.testing.assert_allclose(vf4(x), tc.backend.ones([30, 2]), atol=1e-5)
    vf5 = experimental.adaptive_vmap(f, chunk_size=30)
    np.testing.assert_allclose(vf5(x), tc.backend.ones([30, 2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_adaptive_vmap_mul_io(backend):
    def f(x, y, a):
        return x + y + a

    vf = experimental.adaptive_vmap(f, chunk_size=6, vectorized_argnums=(0, 1))
    x = tc.backend.ones([30, 2])
    a = tc.backend.ones([2])
    # jax vmap has some weird behavior in terms of keyword arguments...
    # TODO(@refraction-ray): further investigate jax vmap behavior with kwargs
    np.testing.assert_allclose(vf(x, x, a), 3 * tc.backend.ones([30, 2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_qng(backend):
    n = 3

    def f(params):
        params = tc.backend.reshape(params, [4, n])
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, params)
        return c.state()

    params = tc.backend.ones([4 * n])
    fim = experimental.qng(f)(params)
    assert tc.backend.shape_tuple(fim) == (4 * n, 4 * n)
    dynamics = experimental.dynamics_matrix(f)(params)
    assert tc.backend.shape_tuple(dynamics) == (4 * n, 4 * n)
    assert np.all(np.isfinite(tc.backend.numpy(dynamics)))


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_dynamic_rhs(backend):
    h1 = tc.array_to_tensor(tc.gates._z_matrix)

    def f(param):
        c = tc.Circuit(1)
        c.rx(0, theta=param)
        return c.state()

    rhsf = experimental.dynamics_rhs(f, h1)
    np.testing.assert_allclose(rhsf(tc.backend.ones([])), -np.sin(1.0) / 2, atol=1e-5)

    h2 = tc.backend.coo_sparse_matrix(
        indices=tc.array_to_tensor(np.array([[0, 0], [1, 1]]), dtype="int64"),
        values=tc.array_to_tensor(np.array([1, -1])),
        shape=[2, 2],
    )

    rhsf = experimental.dynamics_rhs(f, h2)
    np.testing.assert_allclose(rhsf(tc.backend.ones([])), -np.sin(1.0) / 2, atol=1e-5)


@pytest.mark.parametrize("backend", ["tensorflow", "jax"])
def test_two_qng_approaches(backend):
    n = 3
    nlayers = 2
    with tc.runtime_backend(backend) as K:
        with tc.runtime_dtype("complex128"):

            def state(params):
                params = K.reshape(params, [2 * nlayers, n])
                c = tc.Circuit(n)
                c = tc.templates.blocks.example_block(c, params, nlayers=nlayers)
                return c.state()

            params = K.ones([2 * nlayers * n])
            params = K.cast(params, "float32")
            n1 = experimental.qng(state)(params)
            n2 = experimental.qng2(state)(params)
            np.testing.assert_allclose(n1, n2, atol=1e-7)


def test_arg_alias():
    @partial(tc.utils.arg_alias, alias_dict={"theta": ["alpha", "gamma"]})
    def f(theta: float, beta: float) -> float:
        """
        f doc

        :param theta: theta angle
        :type theta: float
        :param beta: beta angle
        :type beta: float
        :return: sum angle
        :rtype: float
        """
        return theta + beta

    np.testing.assert_allclose(f(beta=0.2, alpha=0.1), 0.3, atol=1e-5)
    print(f.__doc__)
    assert len(f.__doc__.strip().split("\n")) == 12

    @partial(tc.utils.arg_alias, alias_dict={"theta": "alpha"})
    def g(theta: float) -> float:
        """
        g doc

        :param theta: theta angle
        :type theta: float
        :return: theta
        """
        return theta

    np.testing.assert_allclose(g(alpha=1.0), 1.0, atol=1e-5)
    assert "alpha: alias for the argument ``theta``" in g.__doc__


def test_finite_difference_tf(tfb):
    def f(param1, param2):
        n = 4
        c = tc.Circuit(n)
        for i in range(n):
            c.rx(i, theta=param1[i])
        for i in range(n - 1):
            c.cx(i, i + 1)
        for i in range(n - 1):
            c.rzz(i, i + 1, theta=param2[i])
        r = [c.expectation_ps(z=[i]) for i in range(n)]
        return tc.backend.stack(r)

    def fsum(param1, param2):
        return tc.backend.mean(f(param1, param2))

    p1 = tf.ones([4])
    p2 = tf.ones([3])
    g1, g2 = tc.backend.value_and_grad(fsum)(p1, p2)

    f1 = experimental.finite_difference_differentiator(
        f, argnums=(0, 1), shifts=(np.pi / 2, 2)
    )

    def fsum1(param1, param2):
        return tc.backend.mean(f1(param1, param2))

    g3, g4 = tc.backend.value_and_grad(fsum1)(p1, p2)

    np.testing.assert_allclose(g1, g3, atol=1e-5)
    np.testing.assert_allclose(g2, g4, atol=1e-5)


def test_energy_baseline():
    print(TFIM1Denergy(10))
    print(Heisenberg1Denergy(10))


def test_jax_function_load(jaxb, tmp_path):
    K = tc.backend

    @K.jit
    def f(weights):
        c = tc.Circuit(3)
        c.rx(range(3), theta=weights)
        return K.real(c.expectation_ps(z=[0]))

    print(f(K.ones([3])))

    experimental.jax_jitted_function_save(
        os.path.join(tmp_path, "temp.bin"), f, K.ones([3])
    )

    f_load = tc.experimental.jax_jitted_function_load(
        os.path.join(tmp_path, "temp.bin")
    )
    np.testing.assert_allclose(f_load(K.ones([3])), 0.5403, atol=1e-4)


def test_distrubuted_contractor(jaxb):
    def nodes_fn(params):
        c = tc.Circuit(4)
        c.rx(range(4), theta=params["x"])
        c.cnot([0, 1, 2], [1, 2, 3])
        c.ry(range(4), theta=params["y"])
        return c.expectation_before([tc.gates.z(), [-1]], reuse=False)

    params = {"x": np.ones([4]), "y": 0.3 * np.ones([4])}
    dc = experimental.DistributedContractor(
        nodes_fn,
        params,
        {
            "slicing_reconf_opts": {"target_size": 2**3},
            "max_repeats": 8,
            "minimize": "write",
            "parallel": False,
        },
    )
    value, grad = dc.value_and_grad(params)
    assert grad["y"].shape == (4,)

    def baseline(params):
        c = tc.Circuit(4)
        c.rx(range(4), theta=params["x"])
        c.cnot([0, 1, 2], [1, 2, 3])
        c.ry(range(4), theta=params["y"])
        return c.expectation_ps(z=[-1])

    np.testing.assert_allclose(value, baseline(params), atol=1e-6)
    expected_grad = tc.backend.grad(lambda p: tc.backend.real(baseline(p)))(params)
    for key in params:
        np.testing.assert_allclose(grad[key], expected_grad[key], atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_runtime_nodes_capture(backend):
    with tc.cons.runtime_nodes_capture() as captured:
        c = tc.Circuit(3)
        c.h(0)
        c.amplitude("010")
    assert len(captured["nodes"]) == 7


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_function_nodes_capture(backend):
    @tc.cons.function_nodes_capture
    def exp(theta):
        c = tc.Circuit(3)
        c.h(0)
        return c.expectation_ps(z=[-3], reuse=False)

    assert len(exp(0.3)) == 9


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_parameter_shift_grad(backend):
    def f(params):
        c = tc.Circuit(2)
        c.rx(0, theta=params[0])
        c.ry(1, theta=params[1])
        c.cnot(0, 1)
        return tc.backend.real(c.expectation_ps(z=[0, 1]))

    params = tc.array_to_tensor(np.array([0.1, 0.2]))

    # Standard AD gradient
    g_ad = tc.backend.grad(f)(params)

    # Parameter shift gradient
    g_ps = experimental.parameter_shift_grad(f)(params)

    np.testing.assert_allclose(g_ad, g_ps, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
@pytest.mark.parametrize(
    "ps_grad",
    [experimental.parameter_shift_grad, experimental.parameter_shift_grad_v2],
)
@pytest.mark.parametrize("argnums", [1, (1, 0)])
def test_parameter_shift_grad_argnums(backend, ps_grad, argnums):
    K = tc.backend

    def f(x, params):
        return K.sum(K.sin(x)) + K.sum(K.cos(params))

    x = tc.array_to_tensor(np.array([0.3, 0.4]), dtype=tc.rdtypestr)
    params = tc.array_to_tensor(np.array([0.1, 0.2]), dtype=tc.rdtypestr)

    g_ad = K.grad(f, argnums=argnums)(x, params)
    g_ps = ps_grad(f, argnums=argnums)(x, params)
    np.testing.assert_allclose(g_ps, g_ad, atol=1e-5)

    caller_argnums = [1, 0]
    g_ps_list = ps_grad(f, argnums=caller_argnums)
    caller_argnums.reverse()
    np.testing.assert_allclose(
        g_ps_list(x, params), K.grad(f, argnums=(1, 0))(x, params), atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_parameter_shift_grad_v2_random_argnums_tuple(backend):
    K = tc.backend

    def f(x, params, noise):
        return K.sum(K.sin(x)) + K.sum(K.cos(params)) * noise

    x = tc.array_to_tensor(np.array([0.3, 0.4]), dtype=tc.rdtypestr)
    params = tc.array_to_tensor(np.array([0.1, 0.2]), dtype=tc.rdtypestr)
    noise = tc.array_to_tensor(np.ones([2, 2]), dtype=tc.rdtypestr)

    g_ps = experimental.parameter_shift_grad_v2(f, argnums=1, random_argnums=(2,))(
        x, params, noise
    )
    np.testing.assert_allclose(g_ps, -np.sin([0.1, 0.2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_parameter_shift_grad_v2(backend):
    # v2 is mainly for jax and supports randomness
    def f(params):
        c = tc.Circuit(2)
        c.rx(0, theta=params[0])
        c.ry(1, theta=params[1])
        return tc.backend.real(c.expectation_ps(z=[0]))

    params = tc.array_to_tensor(np.array([0.5, 0.5]))
    g_ps = experimental.parameter_shift_grad_v2(f)(params)
    g_ad = tc.backend.grad(f)(params)
    np.testing.assert_allclose(g_ps, g_ad, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_parameter_shift_grad_v2_status(backend):
    shots = 1000

    def f(params, status):
        c = tc.Circuit(1)
        c.rx(0, theta=params[0])
        return tc.backend.real(
            c.sample_expectation_ps(z=[0], shots=shots, status=status)
        )

    params = tc.backend.convert_to_tensor(np.array([0.5]))
    params = tc.backend.cast(params, "float32")
    status = tc.backend.stateful_randu(
        tc.backend.get_random_state(42), shape=[2, 1, shots]
    )
    status = tc.backend.cast(status, "float32")

    # Test with random_argnums=1 (the status argument)
    g_ps_fn = experimental.parameter_shift_grad_v2(f, argnums=0, random_argnums=1)
    g_ps = g_ps_fn(params, status)

    def f_exact(p):
        c = tc.Circuit(1)
        c.rx(0, theta=p[0])
        return tc.backend.real(c.expectation_ps(z=[0]))

    g_ad = tc.backend.grad(f_exact)(params)
    np.testing.assert_allclose(g_ps, g_ad, atol=5e-2)


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_parameter_shift_grad_v2_jax_key(backend):
    shots = 1000

    def f(params, key):
        c = tc.Circuit(1)
        c.rx(0, theta=params[0])
        return tc.backend.real(
            c.sample_expectation_ps(z=[0], shots=shots, random_generator=key)
        )

    params = tc.backend.convert_to_tensor(np.array([0.5]))
    params = tc.backend.cast(params, "float32")
    key = tc.backend.get_random_state(42)

    # Test with random_argnums=1 (the JAX key)
    g_ps_fn = experimental.parameter_shift_grad_v2(f, argnums=0, random_argnums=1)
    g_ps = g_ps_fn(params, key)

    def f_exact(p):
        c = tc.Circuit(1)
        c.rx(0, theta=p[0])
        return tc.backend.real(c.expectation_ps(z=[0]))

    g_ad = tc.backend.grad(f_exact)(params)
    np.testing.assert_allclose(g_ps, g_ad, atol=5e-2)


def test_broadcast_py_object_single_process(jaxb):
    # In a single process environment, broadcast should just return the object
    # though it uses jax.experimental.multihost_utils.broadcast_one_to_all
    obj = {"a": 1, "b": [1, 2, 3]}
    res = experimental.broadcast_py_object(obj)
    assert res == obj


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_jax_jitted_function_save_load_v2(backend, tmp_path):
    K = tc.backend

    @K.jit
    def f(x):
        return x**2 + 1.0

    x = K.ones([2])
    path = os.path.join(tmp_path, "f.bin")
    experimental.jax_jitted_function_save(path, f, x)

    f_load = experimental.jax_jitted_function_load(path)
    np.testing.assert_allclose(f_load(x), f(x), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
def test_qng_options(backend):
    def f(params):
        c = tc.Circuit(2)
        c.rx(0, theta=params[0])
        c.ry(1, theta=params[1])
        c.cnot(0, 1)
        c.rz(1, theta=params[2])
        return c.state()

    params = tc.backend.convert_to_tensor(np.array([0.1, 0.4, 0.9]))
    # test different options in qng to hit more lines
    qng_fn = experimental.qng(f, mode="fwd")
    fim = qng_fn(params)

    qng_fn2 = experimental.qng(f, mode="rev")
    np.testing.assert_allclose(qng_fn2(params), fim, atol=1e-5)

    qng_fn3 = experimental.qng(f, kernel="dynamics", postprocess=None)
    qng_fn3(params)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_qng2_options(backend):
    def f(params):
        c = tc.Circuit(1)
        c.rx(0, theta=params[0])
        return c.state()

    params = tc.backend.ones([1])
    qng_fn = experimental.qng2(f, mode="fwd")
    qng_fn(params)

    qng_fn2 = experimental.qng2(f, mode="rev")
    qng_fn2(params)

    qng_fn3 = experimental.qng2(f, kernel="dynamics", postprocess=None)
    qng_fn3(params)


def test_vis_extra():
    c = tc.Circuit(2)
    c.h(0)
    c.cx(0, 1)
    tex = tc.vis.qir2tex(c.to_qir(), 2)
    assert "\\qw" in tex

    assert tc.vis.gate_name_trans("ccnot") == (2, "not")
    assert tc.vis.gate_name_trans("h") == (0, "h")


def test_cons_extra(jaxb):
    # set_function_backend
    @tc.cons.set_function_backend("jax")
    def f():
        return tc.backend.name

    # set_function_dtype
    @tc.cons.set_function_dtype("complex128")
    def g():
        return tc.dtypestr

    outer_backend = tc.backend.name
    outer_dtype = tc.dtypestr

    assert f() == "jax"
    assert tc.backend.name == outer_backend

    assert g() == "complex128"
    assert tc.dtypestr == outer_dtype


def test_get_subgraph_dangling():
    a = tn.Node(np.ones([2, 2, 2]))
    b = tn.Node(np.ones([2, 2, 2]))
    c = tn.Node(np.ones([2, 2]))
    a[0] ^ b[0]
    b[1] ^ b[2]
    a[1] ^ c[0]
    nodes = [a, b]
    expected = {a[1], a[2]}
    assert tc.cons.get_subgraph_dangling(nodes) == expected
    assert tc.cons.get_subgraph_dangling(nodes) == tn.get_subgraph_dangling(nodes)
    assert tc.cons.get_subgraph_dangling([a, b, c]) == {a[2], c[1]}


def test_ascii_art():
    # hit some lines in asciiart.py

    try:
        tc.set_ascii("wrong")
    except AttributeError:
        pass

    # lucky() is only available after set_ascii
    assert not hasattr(tc, "lucky")


def test_utils_extra():
    from tensorcircuit import utils

    # return_partial
    f = lambda x: [x, x**2, x**3]
    f1 = utils.return_partial(f, return_argnums=1)
    assert f1(2) == 4
    f2 = utils.return_partial(f, return_argnums=[0, 2])
    assert f2(2) == (2, 8)

    # append
    f3 = utils.append(lambda x: x**2, lambda x: x + 1)
    assert f3(2) == 5

    # is_m1mac
    utils.is_m1mac()

    # is_sequence, is_number
    assert utils.is_sequence([1])
    assert utils.is_number(1.0)

    # benchmark
    def h(x):
        return x + 1

    utils.benchmark(h, 1.0, tries=2)


@pytest.mark.parametrize(
    "stmt",
    [
        "import tensorcircuit.zx",
        "import tensorcircuit.applications.vqes",
        "import tensorcircuit.tnalg",
        "tc.tnalg",
        "import tensorcircuit.results.qem",
        "tc.set_backend('cupy')",
    ],
)
def test_experimental_module_warning(stmt):
    if "cupy" in stmt:
        pytest.importorskip("cupy")
    script = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    import tensorcircuit as tc\n"
        "    n0 = len([r for r in w if r.category is tc.utils.ExperimentalWarning])\n"
        f"    {stmt}\n"
        f"    {stmt}\n"
        "    n1 = len([r for r in w if r.category is tc.utils.ExperimentalWarning])\n"
        "print(n0, n1)\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script],
        cwd=modulepath,
        capture_output=True,
        text=True,
        check=True,
    )
    assert r.stdout.split()[-2:] == ["0", "1"]
