# pylint: disable=invalid-name

import os
import sys
from collections import namedtuple
from functools import partial
import pytest
from pytest_lazyfixture import lazy_fixture as lf
from scipy import optimize
import tensorflow as tf
import jax
from jax import numpy as jnp

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)

try:
    import torch

    is_torch = True
except ImportError:
    is_torch = False

import numpy as np
import tensorcircuit as tc


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
@pytest.mark.parametrize(
    "case,jit,enable_dlpack",
    [
        ("real_input", True, False),
        ("complex_input", True, True),
        ("multiple", False, False),
    ],
)
def test_torch_interface_complex_vjp(backend, jit, enable_dlpack, case):
    def f(x):
        if case == "real_input":
            return (1 + 2j) * tc.backend.cast(x, "complex64")
        if case == "complex_input":
            return tc.backend.real(x**2)
        return x**2, tc.backend.conj(x)

    wrapped = tc.interfaces.torch_interface(f, jit=jit, enable_dlpack=enable_dlpack)
    if case == "real_input":
        x = torch.tensor([1.0, -2.0], requires_grad=True)
        loss = wrapped(x).imag.sum()
        expected = [2.0, 2.0]
    else:
        x = torch.tensor([1 + 2j, -2 + 1j], requires_grad=True)
        if case == "complex_input":
            loss = wrapped(x).sum()
            expected = [2 - 4j, -4 - 2j]
        else:
            y, z = wrapped(x)
            loss = y.real.sum() + z.imag.sum()
            expected = [2 - 5j, -4 - 3j]
    loss.backward()
    np.testing.assert_allclose(x.grad, expected, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
@pytest.mark.parametrize(
    "case,jit,enable_dlpack",
    [
        ("real_input", True, False),
        ("complex_input", True, True),
        ("multiple", False, False),
    ],
)
def test_tf_interface_complex_vjp(backend, jit, enable_dlpack, case):
    def f(x):
        if case == "real_input":
            return (1 + 2j) * tc.backend.cast(x, "complex64")
        if case == "complex_input":
            return tc.backend.real(x**2)
        return x**2, tc.backend.conj(x)

    ydtype = {
        "real_input": "complex64",
        "complex_input": "float32",
        "multiple": ("complex64", "complex64"),
    }[case]
    wrapped = tc.interfaces.tensorflow_interface(
        f, ydtype=ydtype, jit=jit, enable_dlpack=enable_dlpack
    )

    def loss(x):
        if case == "real_input":
            return tf.reduce_sum(tf.math.imag(wrapped(x)))
        if case == "complex_input":
            return tf.reduce_sum(wrapped(x))
        y, z = wrapped(x)
        return tf.reduce_sum(tf.math.real(y) + tf.math.imag(z))

    if jit:
        loss = tf.function(loss)
    if case == "real_input":
        x = tf.constant([1.0, -2.0])
        expected = [2.0, 2.0]
    else:
        x = tf.constant([1 + 2j, -2 + 1j], dtype=tf.complex64)
        expected = [2 - 4j, -4 - 2j] if case == "complex_input" else [2 - 5j, -4 - 3j]
    with tf.GradientTape() as tape:
        tape.watch(x)
        value = loss(x)
    np.testing.assert_allclose(tape.gradient(value, x), expected, atol=1e-6)


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_torch_interface(backend):
    n = 4

    def f(param):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, param)
        loss = c.expectation(
            [
                tc.gates.x(),
                [
                    1,
                ],
            ]
        )
        return tc.backend.real(loss)

    f_jit = tc.backend.jit(f)

    f_jit_torch = tc.interfaces.torch_interface(f_jit, enable_dlpack=True)

    param = torch.ones([4, n], requires_grad=True)
    l = f_jit_torch(param)
    l = l**2
    l.backward()

    pg = param.grad
    np.testing.assert_allclose(pg.shape, [4, n])
    np.testing.assert_allclose(pg[0, 1], -2.146e-3, atol=1e-5)

    def f2(paramzz, paramx):
        c = tc.Circuit(n)
        for i in range(n):
            c.H(i)
        for j in range(2):
            for i in range(n - 1):
                c.exp1(i, i + 1, unitary=tc.gates._zz_matrix, theta=paramzz[j, i])
            for i in range(n):
                c.rx(i, theta=paramx[j, i])
        loss1 = c.expectation(
            [
                tc.gates.x(),
                [
                    1,
                ],
            ]
        )
        loss2 = c.expectation(
            [
                tc.gates.x(),
                [
                    2,
                ],
            ]
        )
        return tc.backend.real(loss1), tc.backend.real(loss2)

    f2_torch = tc.interfaces.torch_interface(f2, jit=True, enable_dlpack=True)

    paramzz = torch.ones([2, n], requires_grad=True)
    paramx = torch.ones([2, n], requires_grad=True)

    l1, l2 = f2_torch(paramzz, paramx)
    l = l1 - l2
    l.backward()

    pg = paramzz.grad
    np.testing.assert_allclose(pg.shape, [2, n])
    np.testing.assert_allclose(pg[0, 0], -0.41609, atol=1e-5)

    def f3(x):
        return tc.backend.real(x**2)

    f3_torch = tc.interfaces.torch_interface(f3)
    param3 = torch.ones([2], dtype=torch.complex64, requires_grad=True)
    l3 = f3_torch(param3)
    l3 = torch.sum(l3)
    l3.backward()
    pg = param3.grad
    np.testing.assert_allclose(pg, 2 * np.ones([2]).astype(np.complex64), atol=1e-5)


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_torch_interface_kws(backend):
    def f(param, n):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, param)
        loss = c.expectation(
            [
                tc.gates.x(),
                [
                    1,
                ],
            ]
        )
        return tc.backend.real(loss)

    f_jit_torch = tc.interfaces.torch_interface_kws(f, jit=True, enable_dlpack=True)

    param = torch.ones([4, 4], requires_grad=True)
    l = f_jit_torch(param, n=4)
    l = l**2
    l.backward()

    pg = param.grad
    np.testing.assert_allclose(pg.shape, [4, 4])
    np.testing.assert_allclose(pg[0, 1], -2.146e-3, atol=1e-5)

    def f2(paramzz, paramx, n, nlayer):
        c = tc.Circuit(n)
        for i in range(n):
            c.H(i)
        for j in range(nlayer):  # 2
            for i in range(n - 1):
                c.exp1(i, i + 1, unitary=tc.gates._zz_matrix, theta=paramzz[j, i])
            for i in range(n):
                c.rx(i, theta=paramx[j, i])
        loss1 = c.expectation(
            [
                tc.gates.x(),
                [
                    1,
                ],
            ]
        )
        loss2 = c.expectation(
            [
                tc.gates.x(),
                [
                    2,
                ],
            ]
        )
        return tc.backend.real(loss1), tc.backend.real(loss2)

    f2_torch = tc.interfaces.torch_interface_kws(f2, jit=True, enable_dlpack=True)

    paramzz = torch.ones([2, 4], requires_grad=True)
    paramx = torch.ones([2, 4], requires_grad=True)

    l1, l2 = f2_torch(paramzz, paramx, n=4, nlayer=2)
    l = l1 - l2
    l.backward()

    pg = paramzz.grad
    np.testing.assert_allclose(pg.shape, [2, 4])
    np.testing.assert_allclose(pg[0, 0], -0.41609, atol=1e-5)


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.xfail(
    tuple(int(v) for v in tf.__version__.split(".")[:2]) < (2, 9)
    or tuple(int(v) for v in jax.__version__.split(".")[:3]) < (0, 3, 14),
    reason="version too low for tf or jax",
)
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_torch_interface_dlpack_complex(backend):
    def f3(x):
        return tc.backend.real(x**2)

    f3_torch = tc.interfaces.torch_interface(f3, enable_dlpack=True)
    param3 = torch.ones([2], dtype=torch.complex64, requires_grad=True)
    l3 = f3_torch(param3)
    l3 = torch.sum(l3)
    l3.backward()
    pg = param3.grad
    np.testing.assert_allclose(pg, 2 * np.ones([2]).astype(np.complex64), atol=1e-5)


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("jit", [False, True])
def test_torch_interface_pytree(backend, jit):
    def f4(x, y):
        a = tc.backend.sum(x["a"] ** 2)
        return {"r1": a, "r2": [tc.backend.sum(x["b"] ** 3 * y[0])]}

    f4_torch = tc.interfaces.torch_interface(f4, jit=jit)

    def f4_post(x, y):
        r = f4_torch(x, y)
        return r["r1"] + r["r2"][0]

    param4 = {"a": torch.ones([2]), "b": torch.ones([2])}
    pg = torch.func.grad(f4_post)(param4, [2 * torch.ones([2])])
    np.testing.assert_allclose(pg["a"], 2 * np.ones([2]), atol=1e-5)
    np.testing.assert_allclose(pg["b"], 6 * np.ones([2]), atol=1e-5)

    # different structures with the same repr
    params1, params2 = namedtuple("Params", "x"), namedtuple("Params", "x")
    f5_torch = tc.interfaces.torch_interface(
        lambda p: p.x**2 if isinstance(p, params1) else p.x**3, jit=jit
    )
    x = 2 * torch.ones([1])
    np.testing.assert_allclose(f5_torch(params1(x)), [4.0], atol=1e-5)
    np.testing.assert_allclose(f5_torch(params2(x)), [8.0], atol=1e-5)


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("enable_dlpack", [False, True])
def test_torch_interface_func_transforms(backend, highp, enable_dlpack):
    K = tc.backend
    n = 2

    def f(x, w):
        c = tc.Circuit(n)
        for i in range(n):
            c.rx(i, theta=x[i])
        c.cnot(0, 1)
        for i in range(n):
            c.ry(i, theta=w[i])
        c.cnot(1, 0)
        c.rx(0, theta=w[2])
        return K.stack([K.real(c.expectation_ps(z=[i])) for i in range(n)])

    def loss(x, w):
        return K.sum(f(x, w)) ** 2

    f_torch = tc.interfaces.torch_interface(f, jit=True, enable_dlpack=enable_dlpack)

    def loss_torch(x, w):
        return torch.sum(f_torch(x, w)) ** 2

    xnp, wnp = np.array([[0.3, -0.8], [0.5, 1.2], [-0.7, 0.1]]), np.array([0.4, 1.1, 2])
    xs, w = K.convert_to_tensor(xnp), K.convert_to_tensor(wnp)
    txs, tw = torch.tensor(xnp), torch.tensor(wnp)
    x, tx = xs[0], txs[0]
    F = torch.func

    np.testing.assert_allclose(
        F.vmap(F.grad(loss_torch, argnums=1), in_dims=(0, None))(txs, tw),
        K.vmap(K.grad(loss, argnums=1), vectorized_argnums=0)(xs, w),
        atol=1e-8,
    )
    jac = K.jacfwd(f, argnums=1)(x, w)
    hess = K.jacfwd(K.jacrev(lambda w: f(x, w)))(w)
    np.testing.assert_allclose(F.jacrev(f_torch, 1)(tx, tw), jac, atol=1e-8)
    np.testing.assert_allclose(F.jacfwd(f_torch, 1)(tx, tw), jac, atol=1e-8)
    np.testing.assert_allclose(F.hessian(f_torch, 1)(tx, tw), hess, atol=1e-8)
    np.testing.assert_allclose(
        F.jacrev(F.jacrev(f_torch, 1), 1)(tx, tw), hess, atol=1e-8
    )

    # mixed derivative through the classic interface, as in physics-informed losses
    tx.requires_grad_()
    tw.requires_grad_()
    (gx,) = torch.autograd.grad(loss_torch(tx, tw), tx, create_graph=True)
    gx.sum().backward()
    np.testing.assert_allclose(
        tw.grad, K.grad(lambda w: K.sum(K.grad(loss)(x, w)))(w), atol=1e-8
    )


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_torch_interface_func_complex(backend):
    def f(x):
        return x * x * tc.backend.conj(x) * (2 - 1j)

    def f_native(x):
        return x * x * torch.conj(x) * (2 - 1j)

    def grad_norm(fun):
        g = torch.func.grad(lambda x: torch.sum(fun(x).imag ** 2))
        return lambda x: torch.sum(torch.abs(g(x)) ** 2)

    def jvp(fun):
        return lambda x: torch.func.jvp(fun, (x,), (x * 1j + 1,))[1]

    f_torch = tc.interfaces.torch_interface(f, jit=True)
    x = torch.tensor([1 + 2j, -0.5 + 1j])
    for t in [
        jvp,
        lambda fun: torch.func.grad(grad_norm(fun)),
        lambda fun: torch.func.grad(lambda x: torch.sum(jvp(fun)(x).real)),
    ]:
        np.testing.assert_allclose(
            t(f_torch)(x).resolve_conj(), t(f_native)(x).resolve_conj(), rtol=1e-5
        )


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("nout", [2, 5])
def test_torch_interface_func_batched_crossing(backend, nout, monkeypatch):
    # one evaluation on the source backend covers the whole batch of a transform
    module = sys.modules["tensorcircuit.interfaces.torch"]
    transfer = module.general_args_to_backend
    calls = []

    def counted(args, *aux, **kws):
        if kws.get("target_backend") is None:
            calls.append(1)
        return transfer(args, *aux, **kws)

    monkeypatch.setattr(module, "general_args_to_backend", counted)
    f = tc.interfaces.torch_interface(
        lambda x: tc.backend.stack([tc.backend.sum(x**i) for i in range(nout)])
    )
    g = tc.interfaces.torch_interface(lambda x: (x**2, tc.backend.sum(x)))
    y, z = torch.func.vmap(g, in_dims=1, out_dims=(1, 0))(torch.ones([3, nout]))
    np.testing.assert_allclose(y, np.ones([3, nout]))
    np.testing.assert_allclose(z, 3 * np.ones([nout]))
    assert len(calls) == 1
    for transform, expected in [
        (torch.func.jacrev, 2),
        (torch.func.jacfwd, 2),
        (torch.func.hessian, 4),
    ]:
        calls.clear()
        transform(f)(torch.ones([3]))
        assert len(calls) == expected


@pytest.mark.skipif(is_torch is False, reason="torch not installed")
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("enable_dlpack", [False, True])
def test_torch_interface_scalar_and_slice(backend, highp, enable_dlpack):
    f = tc.interfaces.torch_interface(
        lambda x: tc.backend.sum(x**2), jit=True, enable_dlpack=enable_dlpack
    )
    x = torch.arange(4, dtype=torch.float64, requires_grad=True)
    y = f(x[1:])
    y.backward()
    np.testing.assert_allclose(y.detach(), 14.0)
    np.testing.assert_allclose(x.grad, [0.0, 2.0, 4.0, 6.0])


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_tf_interface(backend):
    def f0(params):
        c = tc.Circuit(1)
        c.rx(0, theta=params[0])
        c.ry(0, theta=params[1])
        return tc.backend.real(c.expectation([tc.gates.z(), [0]]))

    f = tc.interfaces.tf_interface(f0, ydtype=tf.float32, jit=True, enable_dlpack=True)

    tfb = tc.get_backend("tensorflow")
    grads = tfb.jit(tfb.grad(f))(tfb.ones([2], dtype="float32"))
    np.testing.assert_allclose(
        tfb.real(grads), np.array([-0.45464867, -0.45464873]), atol=1e-5
    )

    f = tc.interfaces.tf_interface(f0, ydtype="float32", jit=False)

    grads = tfb.grad(f)(tf.ones([2]))
    np.testing.assert_allclose(grads, np.array([-0.45464867, -0.45464873]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_tf_interface_2(backend):
    def f1(a, b):
        sa, sb = tc.backend.sum(a), tc.backend.sum(b)
        return sa + sb, sa - sb

    f = tc.interfaces.tf_interface(f1, ydtype=["float32", "float32"], jit=True)

    def f_post(a, b):
        p, m = f(a, b)
        return p + m

    tfb = tc.get_backend("tensorflow")

    grads = tfb.jit(tfb.grad(f_post))(
        tf.ones([2], dtype=tf.float32), tf.ones([2], dtype=tf.float32)
    )

    np.testing.assert_allclose(grads, 2 * np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb")])
def test_tf_interface_3(backend, highp):
    def f1(a, b):
        sa, sb = tc.backend.sum(a), tc.backend.sum(b)
        return sa + sb

    f = tc.interfaces.tf_interface(f1, ydtype="float64", jit=True)

    tfb = tc.get_backend("tensorflow")

    grads = tfb.jit(tfb.grad(f))(
        tf.ones([2], dtype=tf.float64), tf.ones([2], dtype=tf.float64)
    )
    np.testing.assert_allclose(grads, np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_scipy_interface(backend):
    n = 3

    def f(param):
        c = tc.Circuit(n)
        for i in range(n):
            c.rx(i, theta=param[0, i])
            c.rz(i, theta=param[1, i])
        loss = c.expectation(
            [
                tc.gates.y(),
                [
                    0,
                ],
            ]
        )
        return tc.backend.real(loss)

    if tc.backend.name != "numpy":
        f_scipy = tc.interfaces.scipy_optimize_interface(f, shape=[2, n])
        r = optimize.minimize(f_scipy, np.zeros([2 * n]), method="L-BFGS-B", jac=True)
        # L-BFGS-B may has issue with float32
        # see: https://github.com/scipy/scipy/issues/5832
        np.testing.assert_allclose(r["fun"], -1.0, atol=1e-5)

    f_scipy = tc.interfaces.scipy_optimize_interface(f, shape=[2, n], gradient=False)
    r = optimize.minimize(f_scipy, np.zeros([2 * n]), method="COBYLA")
    np.testing.assert_allclose(r["fun"], -1.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("torchb"), lf("tfb"), lf("jaxb")])
def test_numpy_interface(backend):
    def f(params, n):
        c = tc.Circuit(n)
        for i in range(n):
            c.rx(i, theta=params[i])
        for i in range(n - 1):
            c.cnot(i, i + 1)
        r = tc.backend.real(c.expectation_ps(z=[n - 1]))
        return r

    n = 3
    f_np = tc.interfaces.numpy_interface(f, jit=False)
    r = f_np(np.ones([n]), n)
    np.testing.assert_allclose(r, 0.1577285, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_args_transformation(backend):
    ans = tc.interfaces.general_args_to_numpy(
        (
            tc.backend.ones([2]),
            {
                "a": tc.get_backend("tensorflow").ones([]),
                "b": [tc.get_backend("numpy").zeros([2, 1])],
            },
        )
    )
    print(ans)
    np.testing.assert_allclose(ans[1]["b"][0], np.zeros([2, 1], dtype=np.complex64))
    ans1 = tc.interfaces.numpy_args_to_backend(
        ans, target_backend="jax", dtype="float32"
    )
    assert tc.get_backend("jax").numpy(ans1[1]["a"]).dtype == np.float32
    ans1 = tc.interfaces.numpy_args_to_backend(
        ans,
        target_backend="jax",
        dtype=("complex64", {"a": "float32", "b": ["complex64"]}),
    )
    assert tc.get_backend("jax").numpy(ans1[0]).dtype == np.complex64
    assert tc.get_backend("jax").numpy(ans1[1]["a"]).dtype == np.float32
    assert tc.get_backend("jax").numpy(ans1[1]["b"][0]).dtype == np.complex64


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_dlpack_transformation(backend):
    blist = ["tensorflow", "jax"]
    if is_torch is True:
        blist.append("pytorch")
    for b in blist:
        ans = tc.interfaces.general_args_to_backend(
            args=tc.backend.ones([2], dtype="float32"),
            target_backend=b,
            enable_dlpack=True,
        )
        ans = tc.interfaces.which_backend(ans).device_move(ans, "cpu")
        np.testing.assert_allclose(ans, np.ones([2]))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_args_to_tensor(backend):
    @partial(
        tc.interfaces.args_to_tensor,
        argnums=[0, 1, 2],
        gate_to_tensor=True,
        qop_to_tensor=True,
    )
    def f(a, b, c, d):
        return a, b, c, d

    r = f(np.ones([2]), tc.backend.ones([1, 2]), {"a": [tf.zeros([3])]}, np.ones([2]))
    a = r[0]
    b = r[1]
    c = r[2]["a"][0]
    d = r[3]
    assert tc.interfaces.which_backend(a, return_backend=False) == tc.backend.name
    assert tc.interfaces.which_backend(b, return_backend=False) == tc.backend.name
    assert tc.interfaces.which_backend(c, return_backend=False) == tc.backend.name
    assert tc.interfaces.which_backend(d, return_backend=False) == "numpy"
    # print(f([np.ones([2]), np.ones([1])], {"a": np.ones([3])}))
    # print(f([tc.Gate(np.ones([2, 2])), tc.Gate(np.ones([2, 2, 2, 2]))], np.ones([2])))

    a, b, c, d = f(
        [tc.Gate(np.ones([2, 2])), tc.Gate(np.ones([2, 2, 2, 2]))],
        tc.QuOperator.from_tensor(np.ones([2, 2, 2, 2, 2, 2])),
        np.ones([2, 2, 2, 2]),
        tf.zeros([1, 2]),
    )
    assert tc.interfaces.which_backend(a[0], return_backend=False) == tc.backend.name
    assert tc.backend.shape_tuple(a[1]) == (4, 4)
    assert tc.interfaces.which_backend(b, return_backend=False) == tc.backend.name
    assert tc.interfaces.which_backend(d, return_backend=False) == "tensorflow"
    assert tc.backend.shape_tuple(b) == (8, 8)
    assert tc.backend.shape_tuple(c) == (2, 2, 2, 2)

    @partial(
        tc.interfaces.args_to_tensor,
        argnums=[0, 1, 2],
        tensor_as_matrix=False,
        gate_to_tensor=True,
        gate_as_matrix=False,
        qop_to_tensor=True,
        qop_as_matrix=False,
    )
    def g(a, b, c):
        return a, b, c

    a, b, c = g(
        [tc.Gate(np.ones([2, 2])), tc.Gate(np.ones([2, 2, 2, 2]))],
        tc.QuOperator.from_tensor(np.ones([2, 2, 2, 2, 2, 2])),
        np.ones([2, 2, 2, 2]),
    )

    assert tc.interfaces.which_backend(a[0], return_backend=False) == tc.backend.name
    assert tc.backend.shape_tuple(a[1]) == (2, 2, 2, 2)
    assert tc.backend.shape_tuple(b.eval()) == (2, 2, 2, 2, 2, 2)
    assert tc.backend.shape_tuple(c) == (2, 2, 2, 2)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("torchb"), lf("jaxb")])
@pytest.mark.parametrize(
    "case,jit,enable_dlpack",
    [
        ("real_input", True, False),
        ("complex_input", True, True),
        ("multiple", False, False),
    ],
)
def test_jax_interface_complex_vjp(backend, jit, enable_dlpack, case):
    def f(x, *other):
        if case == "real_input":
            return (1 + 2j) * tc.backend.cast(x, "complex64")
        if case == "complex_input":
            return tc.backend.real(x**2)
        return x**2, tc.backend.conj(other[0])

    output_shape = ((2,), (2,)) if case == "multiple" else (2,)
    output_dtype = {
        "real_input": jnp.complex64,
        "complex_input": jnp.float32,
        "multiple": (jnp.complex64, jnp.complex64),
    }[case]
    wrapped = tc.interfaces.jax_interface(
        f,
        jit=jit,
        enable_dlpack=enable_dlpack,
        output_shape=output_shape,
        output_dtype=output_dtype,
    )

    def loss(*args):
        result = wrapped(*args)
        if case == "real_input":
            return jnp.sum(jnp.imag(result))
        if case == "complex_input":
            return jnp.sum(result)
        return jnp.sum(jnp.real(result[0]) + jnp.imag(result[1]))

    if case == "real_input":
        args = (jnp.array([1.0, -2.0], dtype=jnp.float32),)
        expected = ([2.0, 2.0],)
        expected_value = -2.0
    else:
        args = (jnp.array([1 + 2j, -2 + 1j], dtype=jnp.complex64),)
        expected = ([2 + 4j, -4 + 2j],)
        expected_value = 0.0
        if case == "multiple":
            args += (jnp.array([0.3 - 0.7j, -0.2 + 0.5j], dtype=jnp.complex64),)
            expected += ([1j, 1j],)
            expected_value = 0.2

    value_and_grad = jax.value_and_grad(loss, argnums=tuple(range(len(args))))
    if jit:
        value_and_grad = jax.jit(value_and_grad)
    value, gradients = value_and_grad(*args)
    np.testing.assert_allclose(value, expected_value, atol=1e-6)
    for actual, reference in zip(gradients, expected):
        np.testing.assert_allclose(actual, reference, atol=1e-6)


@pytest.mark.parametrize("enable_dlpack", [False, True])
def test_jax_interface_eager_output_ownership(torchb, enable_dlpack):
    buffer = torch.ones(4)
    calls = 0

    def f(x):
        nonlocal calls
        calls += 1
        return buffer

    wrapped = tc.interfaces.jax_interface(f, enable_dlpack=enable_dlpack)
    result = wrapped(jnp.ones(2))
    result.block_until_ready()
    assert calls == 1
    buffer.add_(1)
    np.testing.assert_allclose(result, np.ones(4))


def test_jax_interface_basic(tfb):
    def f(params):
        c = tc.Circuit(1)
        c.rx(0, theta=params[0])
        c.ry(0, theta=params[1])
        return tc.backend.real(c.expectation_ps(z=[0]))

    f_jax = tc.interfaces.jax_interface(f, jit=True)
    params = jnp.ones(2)

    # Test forward pass
    val = f_jax(params)
    assert isinstance(val, jnp.ndarray)
    np.testing.assert_allclose(val, 0.291927, atol=1e-5)

    # Test gradient computation
    val, grad = jax.value_and_grad(f_jax)(params)
    assert isinstance(grad, jnp.ndarray)
    assert grad.shape == params.shape


def test_jax_interface_multiple_inputs(tfb):
    def f(params1, params2):
        c = tc.Circuit(2)
        c.rx(0, theta=params1[0])
        c.ry(1, theta=params2[0])
        return tc.backend.real(c.expectation([tc.gates.z(), [0]]))

    f_jax = tc.interfaces.jax_interface(f, jit=False)
    p1 = jnp.array([1.0])
    p2 = jnp.array([2.0])

    # Test forward pass
    val = f_jax(p1, p2)
    assert isinstance(val, jnp.ndarray)

    # Test gradient computation

    val, (grad1, grad2) = jax.value_and_grad(f_jax, argnums=(0, 1))(p1, p2)
    assert isinstance(grad1, jnp.ndarray)
    assert isinstance(grad2, jnp.ndarray)
    assert grad1.shape == p1.shape
    assert grad2.shape == p2.shape


@pytest.mark.skip(
    reason="might fail when testing with other function",
)
def test_jax_interface_jit_dlpack(tfb):
    def f(params):
        c = tc.Circuit(2)
        c.rx(range(2), theta=params)
        return tc.backend.real(c.expectation([tc.gates.z(), [0]]))

    # Test with JIT
    f_jax = tc.interfaces.jax_interface(f, jit=True, enable_dlpack=True)
    params = jnp.array([np.pi, np.pi], dtype=jnp.float32)

    # First call compiles
    val1 = f_jax(params)
    # Second call should be faster
    val2, gs = jax.value_and_grad(f_jax)(params)

    assert isinstance(val1, jnp.ndarray)
    assert isinstance(gs, jnp.ndarray)
    np.testing.assert_allclose(val1, val2, atol=1e-5)


def test_jax_interface_pure_callback(tfb):
    def f(params):
        # Use TF operation to test pure_callback
        return tf.square(params)

    def f_jax1(params):
        return jnp.sum(tc.interfaces.jax_interface(f)(params))

    def f_jax2(params):
        return jnp.sum(
            tc.interfaces.jax_interface(
                f, jit=True, output_shape=[2], output_dtype=jnp.float32
            )(params)
        )

    params = jnp.array([1.0, 2.0])

    for f_jax in [f_jax1, f_jax2]:
        val = f_jax(params)
        assert isinstance(val, jnp.ndarray)
        np.testing.assert_allclose(val, 5.0, atol=1e-5)

        # Test gradient
        grad = jax.grad(f_jax)(params)
        assert isinstance(grad, jnp.ndarray)
        np.testing.assert_allclose(grad, [2.0, 4.0], atol=1e-5)


def test_jax_interface_multiple_outputs(tfb):
    def f(params):
        # Use TF operation to test pure_callback
        return tf.square(params), params

    def f_jax1(params):
        r = tc.interfaces.jax_interface(f)(params)
        return jnp.sum(r[0] + r[1] ** 2) / 2

    def f_jax2(params):
        r = tc.interfaces.jax_interface(
            f,
            jit=True,
            output_shape=([2], [2]),
            output_dtype=(jnp.float32, jnp.float32),
        )(params)
        return jnp.sum(r[0] + r[1] ** 2) / 2

    params = jnp.array([1.0, 2.0])

    for f_jax in [f_jax1, f_jax2]:
        val = f_jax(params)
        assert isinstance(val, jnp.ndarray)
        np.testing.assert_allclose(val, 5.0, atol=1e-5)

        # Test gradient
        grad = jax.grad(f_jax)(params)
        assert isinstance(grad, jnp.ndarray)
        np.testing.assert_allclose(grad, [2.0, 4.0], atol=1e-5)
