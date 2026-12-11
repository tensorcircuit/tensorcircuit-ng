# pylint: disable=invalid-name

import sys
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import numpy as np
import pytest
from pytest_lazyfixture import lazy_fixture as lf
import scipy
import scipy.sparse
import tensorflow as tf
import tensornetwork as tn

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)
import tensorcircuit as tc

dtype = np.complex64


def universal_vmap():
    def sum_real(x, y):
        return tc.backend.real(x + y)

    vop = tc.backend.vmap(sum_real, vectorized_argnums=(0, 1))
    t = tc.gates.array_to_tensor(np.ones([20, 1]))
    return vop(t, 2.0 * t)


def test_vmap_np():
    r = universal_vmap()
    assert r.shape == (20, 1)
    assert tc.backend.numpy(r)[0, 0] == 3.0


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_vmap_reordered_arguments(backend):
    K = tc.backend
    f = K.vmap(lambda x, y: x - 2 * y, vectorized_argnums=(1, 0))
    result = f(K.convert_to_tensor([1.0, 2.0]), K.convert_to_tensor([4.0, 8.0]))
    np.testing.assert_allclose(K.numpy(result), [-7, -14])


def test_vmap_jax(jaxb):
    r = universal_vmap()
    assert r.shape == (20, 1)
    assert tc.backend.numpy(r)[0, 0] == 3.0


def test_jax_is_tensor_traced(jaxb):
    K = tc.backend
    data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    tensor = K.convert_to_tensor(data)
    assert K.is_tensor(tensor)
    for host_value in (data, [1.0, 2.0], 1.0, np.float32(1.0)):
        assert not K.is_tensor(host_value)

    def loss(x):
        assert K.is_tensor(x)
        return K.sum(x**2)

    np.testing.assert_allclose(K.numpy(K.jit(loss)(tensor)), np.sum(data**2))
    np.testing.assert_allclose(K.numpy(K.jit(K.grad(loss))(tensor)), 2 * data)
    batched = K.jit(K.vmap(loss))(tensor)
    np.testing.assert_allclose(K.numpy(batched), np.sum(data**2, axis=1))


def test_vmap_tf(tfb):
    r = universal_vmap()
    assert r.numpy()[0, 0] == 3.0


def test_convert_to_tensor_dtype_tf(tfb):
    value = tc.backend.convert_to_tensor(2.1, dtype="complex128")
    np.testing.assert_allclose(value, np.complex128(2.1), atol=0.0, rtol=0.0)

    real_tensor = tc.backend.convert_to_tensor(np.float64(2.1))
    widened = tc.backend.convert_to_tensor(real_tensor, dtype="complex128")
    np.testing.assert_allclose(widened, np.complex128(2.1), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
def test_qr_rq_non_negative_diagonal_rank_deficient_complex(backend):
    matrix = np.array([[0.0, 1 + 2j], [0.0, 3 - 1j]])
    q, r = tc.backend.qr(tc.backend.convert_to_tensor(matrix), 1, True)
    np.testing.assert_allclose(tc.backend.numpy(q @ r), matrix, atol=1e-5)
    q_np = tc.backend.numpy(q)
    np.testing.assert_allclose(q_np.conj().T @ q_np, np.eye(2), atol=1e-5)
    diag = np.diagonal(tc.backend.numpy(r))
    np.testing.assert_allclose(diag.imag, np.zeros(2), atol=1e-5)
    assert np.all(diag.real >= -1e-6)

    matrix_rq = np.array([[0.0, 0.0], [1 + 2j, 3 - 1j]])
    r_rq, q_rq = tc.backend.rq(tc.backend.convert_to_tensor(matrix_rq), 1, True)
    np.testing.assert_allclose(tc.backend.numpy(r_rq @ q_rq), matrix_rq, atol=1e-5)
    q_np = tc.backend.numpy(q_rq)
    np.testing.assert_allclose(q_np @ q_np.conj().T, np.eye(2), atol=1e-5)
    diag_rq = np.diagonal(tc.backend.numpy(r_rq))
    np.testing.assert_allclose(diag_rq.imag, np.zeros(2), atol=1e-5)
    assert np.all(diag_rq.real >= -1e-6)


def test_convert_to_tensor_dtype_torch(torchb):
    value = tc.backend.convert_to_tensor(2.1, dtype="complex128")
    np.testing.assert_allclose(value, np.complex128(2.1), atol=0.0, rtol=0.0)


def test_vmap_torch(torchb):
    r = universal_vmap()
    assert r.numpy()[0, 0] == 3.0


def test_grad_torch(torchb):
    a = tc.backend.ones([2], dtype="float32")

    # @partial(tc.backend.jit, jit_compile=True)
    @tc.backend.grad
    def f(x):
        return tc.backend.sum(x)

    np.testing.assert_allclose(f(a), np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_sparse_csr_from_coo(backend):
    # Create a sparse matrix in COO format
    values = tc.backend.convert_to_tensor(np.array([1.0, 2.0, 3.0]))
    values = tc.backend.cast(values, "complex64")
    indices = tc.backend.convert_to_tensor(np.array([[0, 0], [1, 1], [2, 3]]))
    indices = tc.backend.cast(indices, "int64")
    coo_matrix = tc.backend.coo_sparse_matrix(indices, values, shape=[4, 4])

    # Convert COO to CSR
    csr_matrix = tc.backend.sparse_csr_from_coo(coo_matrix)

    # Check that the result is still recognized as sparse
    assert tc.backend.is_sparse(csr_matrix) is True

    # Check that the conversion preserves values by comparing dense representations
    coo_dense = tc.backend.to_dense(coo_matrix)
    csr_dense = tc.backend.to_dense(csr_matrix)
    np.testing.assert_allclose(coo_dense, csr_dense, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_flip(backend):
    a = np.arange(2**10).reshape([2] * 10)
    np.testing.assert_allclose(
        tc.backend.flip(tc.backend.convert_to_tensor(a), (0, 3, -1)),
        np.flip(a, (0, 3, -1)),
    )
    with pytest.raises(IndexError):
        tc.backend.flip(tc.backend.convert_to_tensor(a), (10,))
    with pytest.raises(IndexError):
        tc.backend.flip(tc.backend.convert_to_tensor(a), (-11,))
    with pytest.raises(ValueError):
        tc.backend.flip(tc.backend.convert_to_tensor(a), (0, -10))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_unstack(backend):
    a = np.arange(24, dtype=np.float32).reshape([2, 3, 4])
    parts = tc.backend.unstack(tc.backend.convert_to_tensor(a), axis=1)
    assert len(parts) == 3
    for i, part in enumerate(parts):
        np.testing.assert_allclose(tc.backend.numpy(part), a[:, i])
    thetas = tc.backend.unstack_scalars(tc.backend.convert_to_tensor(a))
    assert thetas.shape == a.shape
    np.testing.assert_allclose(tc.backend.numpy(thetas[1, 2, 3]), a[1, 2, 3])
    np.testing.assert_allclose(tc.backend.stack(list(thetas[1, 2])), a[1, 2])
    np.testing.assert_allclose(tc.backend.stack(list(thetas[:, 1, 2])), a[:, 1, 2])
    assert len(tc.backend.unstack_scalars(tc.backend.convert_to_tensor(a[0, 0]))) == 4


def test_jax_unstack_without_native_support(jaxb, monkeypatch):
    import jax.numpy as jnp

    monkeypatch.delattr(jnp, "unstack", raising=False)
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    parts = tc.backend.jit(lambda x: tc.backend.unstack(x, axis=-1))(jnp.asarray(a))
    np.testing.assert_allclose(parts, a.T)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_unstack_scalars_grad(backend):
    def f(params):
        thetas = tc.backend.unstack_scalars(params)
        c = tc.Circuit(2)
        c.rx(0, theta=thetas[0, 1])
        row = thetas[1]
        c.rzz(0, 1, theta=row[0])
        c.rx(1, theta=row[1])
        return tc.backend.real(c.expectation_ps(z=[0]) + c.expectation_ps(y=[1]))

    def f_ref(params):
        c = tc.Circuit(2)
        c.rx(0, theta=params[0, 1])
        c.rzz(0, 1, theta=params[1, 0])
        c.rx(1, theta=params[1, 1])
        return tc.backend.real(c.expectation_ps(z=[0]) + c.expectation_ps(y=[1]))

    params = tc.backend.convert_to_tensor(
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    )
    v, g = tc.backend.jit(tc.backend.value_and_grad(f))(params)
    v_ref, g_ref = tc.backend.value_and_grad(f_ref)(params)
    np.testing.assert_allclose(v, v_ref, atol=1e-5)
    np.testing.assert_allclose(g, g_ref, atol=1e-5)


def test_sparse_numpy_requires_grad(torchb):
    import torch

    values = torch.tensor([1.0, 2.0], requires_grad=True)
    coo = torch.sparse_coo_tensor(torch.tensor([[0, 1], [1, 0]]), values, (2, 2))
    np.testing.assert_allclose(tc.backend.numpy(coo).toarray(), [[0, 1], [2, 0]])


def test_flip_tf_dynamic_shape(tfb):
    f = tf.function(
        lambda x: tc.backend.flip(x, (1,)),
        input_signature=[tf.TensorSpec((None, 3), tf.int32)],
    )
    a = np.arange(6, dtype=np.int32).reshape(2, 3)
    np.testing.assert_allclose(f(a), np.flip(a, 1))


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("torchb")])
def test_csr_sparse_matrix(backend):
    a = np.array([[1.0, 0, 2.0], [0, 0, 3.0], [4.0, 5.0, 0]], dtype=np.complex64)
    m = tc.backend.csr_sparse_matrix_from_numpy(scipy.sparse.csr_matrix(a))
    assert tc.backend.is_sparse(m)
    np.testing.assert_allclose(tc.backend.to_dense(m), a, atol=1e-6)
    np.testing.assert_allclose(tc.backend.numpy(m).toarray(), a, atol=1e-6)
    v = np.array([1.0, 2.0, 3.0], dtype=np.complex64)
    np.testing.assert_allclose(
        tc.backend.sparse_dense_matmul(m, tc.backend.convert_to_tensor(v)),
        a @ v,
        atol=1e-5,
    )
    assert tc.backend.is_sparse(scipy.sparse.csr_matrix(a)) == (
        tc.backend.name == "numpy"
    )


def test_sparse_tensor_matmul_monkey_patch(tfb):
    """
    Test the monkey-patched __matmul__ method for tf.SparseTensor.
    This test specifically targets the line:
    tf.SparseTensor.__matmul__ = sparse_tensor_matmul
    """
    # Create a sparse matrix in COO format
    indices = tf.constant([[0, 0], [1, 1], [2, 3]], dtype=tf.int64)
    values = tf.constant([1.0, 2.0, 3.0], dtype=tf.complex64)
    shape = [4, 4]
    sparse_matrix = tf.SparseTensor(indices=indices, values=values, dense_shape=shape)

    # Test 1: Matrix-vector multiplication with 1D vector
    vector_1d = tf.constant([1.0, 2.0, 3.0, 4.0], dtype=tf.complex64)
    result_1d = sparse_matrix @ vector_1d  # Using the monkey-patched @ operator

    expected_1d = tf.constant([1.0, 4.0, 12.0, 0.0], dtype=tf.complex64)

    np.testing.assert_allclose(result_1d, expected_1d, atol=1e-6)
    vector_1d = tc.backend.reshape(vector_1d, [4, 1])
    result_1dn = sparse_matrix @ vector_1d  # Using the monkey-patched @ operator
    expected_1d = tc.backend.reshape(expected_1d, [4, 1])

    np.testing.assert_allclose(result_1dn, expected_1d, atol=1e-6)

    # Test 2: Matrix-matrix multiplication with 2D matrix
    matrix_2d = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=tf.complex64
    )
    result_2d = sparse_matrix @ matrix_2d  # Using the monkey-patched @ operator

    expected_2d = tf.sparse.sparse_dense_matmul(sparse_matrix, matrix_2d)

    np.testing.assert_allclose(result_2d.numpy(), expected_2d.numpy(), atol=1e-6)

    # Test 3: Verify that the operation is consistent with sparse_dense_matmul

    reference_result = tc.backend.sparse_dense_matmul(sparse_matrix, vector_1d)
    reference_result_squeezed = tc.backend.reshape(reference_result, [-1])

    np.testing.assert_allclose(result_1d, reference_result_squeezed, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_backend_jv(backend, highp):
    def calculate_M(k, x_val):
        safety_factor = 15
        M = max(k, int(abs(x_val))) + int(safety_factor * np.sqrt(abs(x_val)))
        M = max(M, k + 30)
        return M

    k_values = [5, 20, 50, 200, 500, 3000]
    x_values = [0.0, 0.1, 1.0, 10.0, 100, 1000, 6000]
    for k in k_values:
        for x_val in x_values:
            M = calculate_M(k, x_val)
            f_vals = tc.backend.special_jv(k, x_val, M)
            np.testing.assert_allclose(
                f_vals, scipy.special.jv(np.arange(k), x_val), atol=1e-6
            )


def test_backend_jv_float32_large_recurrence(jaxb):
    """Regression test for float32 Miller-recurrence rescaling."""
    k = 301
    x_val = tc.backend.cast(tc.backend.convert_to_tensor(273.645), "float32")
    f_vals = tc.backend.special_jv(k, x_val, 549)
    expected = scipy.special.jv(np.arange(k), 273.645)
    assert np.all(np.isfinite(np.asarray(f_vals)))
    np.testing.assert_allclose(f_vals, expected, atol=1e-5)


@pytest.mark.parametrize("z", [-0.7j, 0.4 - 0.7j])
def test_backend_jv_complex(jaxb, highp, z):
    """The JAX Miller recurrence supports complex Bessel arguments."""
    k = 20
    f_vals = tc.backend.special_jv(k, tc.backend.convert_to_tensor(z), 80)
    expected = scipy.special.jv(np.arange(k), z)
    np.testing.assert_allclose(f_vals, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_backend_scaled_modified_bessel(backend):
    k = 64
    x = 100.0
    values = tc.backend.special_ive(k, tc.backend.convert_to_tensor(x), k + 64)
    expected = scipy.special.ive(np.arange(k), x)
    np.testing.assert_allclose(
        np.asarray(tc.backend.numpy(values)), expected, atol=2e-6, rtol=2e-6
    )


def test_backend_scaled_modified_bessel_near_zero_values_and_jacobian(jaxb, highp):
    order = 4
    recurrence_length = 64
    for x in (0.0, 1.0e-12, 1.0e-9, 1.0e-6):
        x_tensor = tc.backend.convert_to_tensor(x, dtype=tc.rdtypestr)
        values = tc.backend.special_ive(order, x_tensor, recurrence_length)
        np.testing.assert_allclose(
            values,
            scipy.special.ive(np.arange(order), x),
            atol=2e-12,
            rtol=2e-12,
        )

    def component(x, index):
        return tc.backend.special_ive(order, x, recurrence_length)[index]

    zero = tc.backend.convert_to_tensor(0.0, dtype=tc.rdtypestr)
    s0_gradient = tc.backend.jit(tc.backend.grad(lambda x: component(x, 0)))(zero)
    s1_gradient = tc.backend.jit(tc.backend.grad(lambda x: component(x, 1)))(zero)
    np.testing.assert_allclose(s0_gradient, -1.0, atol=2e-12)
    np.testing.assert_allclose(s1_gradient, 0.5, atol=2e-12)

    for x in (1.0e-12, 1.0e-9, 1.0e-6):
        x_tensor = tc.backend.convert_to_tensor(x, dtype=tc.rdtypestr)
        values = tc.backend.special_ive(order, x_tensor, recurrence_length + 1)
        for index in (0, 1, 2):
            derivative = tc.backend.jit(
                tc.backend.grad(lambda q, index=index: component(q, index))
            )(x_tensor)
            if index == 0:
                expected = values[1] - values[0]
            else:
                expected = 0.5 * (values[index - 1] + values[index + 1]) - values[index]
            np.testing.assert_allclose(derivative, expected, atol=2e-12, rtol=2e-12)


def test_backend_scaled_modified_bessel_order_one_jacobian(jaxb, highp):
    recurrence_length = 32

    def component(x):
        return tc.backend.special_ive(1, x, recurrence_length)[0]

    for x in (0.0, 0.3):
        x_tensor = tc.backend.convert_to_tensor(x, dtype=tc.rdtypestr)
        values = tc.backend.special_ive(1, x_tensor, recurrence_length)
        np.testing.assert_allclose(
            values,
            scipy.special.ive(np.arange(1), x),
            atol=2e-12,
            rtol=2e-12,
        )
        derivative = tc.backend.jit(tc.backend.grad(component))(x_tensor)
        expected = -1.0 if x == 0.0 else scipy.special.ive(1, x) - values[0]
        np.testing.assert_allclose(derivative, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_backend_jaxy_scan(backend):
    def body_fun(carry, x):
        counter, decrementor = carry

        # 更新状态
        new_counter = counter + 1
        new_decrementor = decrementor - 1
        new_carry = (new_counter, new_decrementor)

        y = counter + decrementor

        return new_carry, y

    init_val = (0, 100)

    final_carry, stacked_ys = tc.backend.jaxy_scan(
        f=body_fun,
        init=init_val,
        xs=tc.backend.arange(5),
    )

    expected_final_carry = (5, 95)
    expected_stacked_ys = np.array([100, 100, 100, 100, 100])

    assert final_carry == expected_final_carry

    np.testing.assert_array_equal(np.asarray(stacked_ys), expected_stacked_ys)


def test_backend_jv_grad(jaxb, highp):
    def f(x):
        return tc.backend.sum(tc.backend.special_jv(5, x, 100))

    x = 2.0
    _, g = tc.backend.jit(tc.backend.value_and_grad(f))(x)
    eps = 1e-5
    fd = (float(f(x + eps)) - float(f(x - eps))) / (2 * eps)
    np.testing.assert_allclose(tc.backend.numpy(g), fd, atol=1e-4)


@pytest.mark.parametrize("x", [1.0e-3, 1.0e-6, 1.0e-9])
def test_backend_jv_grad_small_tau(jaxb, highp, x):
    """The analytic JVP avoids cancellation in the Miller recurrence gradient."""
    k = 5
    weights = tc.backend.convert_to_tensor([1.0, -2.0, 3.0, -4.0, 5.0])

    def f(tau):
        return tc.backend.sum(weights * tc.backend.special_jv(k, tau, 100))

    tau = tc.backend.convert_to_tensor(x)
    gradient = tc.backend.jit(tc.backend.grad(f))(tau)
    expected_jvp = scipy.special.jvp(np.arange(k), x)
    expected = np.dot(np.asarray(weights), expected_jvp)
    np.testing.assert_allclose(gradient, expected, atol=1e-13, rtol=1e-12)

    _, tangent = tc.backend.jvp(
        lambda value: tc.backend.special_jv(k, value, 100),
        tau,
        tc.backend.ones([], dtype=tc.rdtypestr),
    )
    np.testing.assert_allclose(tangent, expected_jvp, atol=1e-13, rtol=1e-12)


def _make_hermitian_matrix(n: int, dtype: str) -> np.ndarray:
    rng = np.random.RandomState(0)
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    z = a + 1j * b
    h = (z + z.conj().T) / 2.0
    return h.astype(dtype)


def _make_symmetric_matrix(n: int, dtype: str) -> np.ndarray:
    rng = np.random.RandomState(3)
    a = rng.normal(size=(n, n))
    h = (a + a.T) / 2.0
    return h.astype(dtype)


def _lobpcg_check(a: np.ndarray, x0: np.ndarray, tol: float) -> None:
    a_t = tc.backend.convert_to_tensor(a)
    a_t = tc.backend.cast(a_t, str(a.dtype))
    x0_t = tc.backend.convert_to_tensor(x0)
    x0_t = tc.backend.cast(x0_t, str(x0.dtype))

    # For torch backend, passing a concrete small tol helps avoid over-iterating into instability
    # using m=40 because for n=40 matrices, running m > n/k can cause singular subspace and linalg errors
    theta, u, _ = tc.backend.lobpcg_standard(a_t, x0_t, m=40, tol=tol)
    evals, _ = tc.backend.eigh(a_t)
    evals = tc.backend.numpy(evals)

    theta_np = np.sort(tc.backend.numpy(theta))[::-1]
    evals_topk = np.sort(evals)[::-1][: theta_np.shape[0]]

    # res norm
    r = a_t @ u - u * theta
    res = tc.backend.sum(tc.backend.conj(r) * r, axis=0)
    res = tc.backend.sqrt(tc.backend.real(res))
    res_np = tc.backend.numpy(res)

    np.testing.assert_allclose(theta_np, evals_topk, atol=3e-3, rtol=0)
    assert np.max(res_np) < 3e-2


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("npb")])
def test_backend_lobpcg_complex(backend, highp):
    n = 40
    k = 3
    a = _make_hermitian_matrix(n, "complex128")
    rng = np.random.RandomState(1)
    x0 = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
    x0 = x0.astype("complex128")
    _lobpcg_check(a, x0, tol=1e-6)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("npb"), lf("torchb")])
def test_backend_lobpcg_real(backend):
    n = 39
    k = 5
    a = _make_symmetric_matrix(n, "float32")
    rng = np.random.RandomState(4)
    x0 = rng.normal(size=(n, k)).astype("float32")
    _lobpcg_check(a, x0, tol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("npb"), lf("torchb")])
def test_backend_lobpcg_alias(backend):
    n = 20
    k = 2
    a = _make_symmetric_matrix(n, "float32")
    a_t = tc.backend.convert_to_tensor(a)
    x0 = np.random.normal(size=(n, k)).astype("float32")
    x0_t = tc.backend.convert_to_tensor(x0)

    # Test lobpcg alias
    evals, evecs, _ = tc.backend.lobpcg(a_t, x0_t)
    assert evals is not None
    assert evecs is not None
    evals_np = np.sort(tc.backend.numpy(evals))[::-1]
    exact_evals = np.sort(np.linalg.eigvalsh(a))[::-1][:k]
    np.testing.assert_allclose(evals_np, exact_evals, atol=3e-3)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("npb"), lf("torchb")])
def test_backend_lobpcg_sparse(backend):
    n = 20
    k = 2
    data = np.arange(1, n + 1).astype("float32")
    indices = np.array([[i, i] for i in range(n)])
    a_sp = tc.backend.coo_sparse_matrix(indices, data, (n, n))
    x0 = np.random.normal(size=(n, k)).astype("float32")
    x0_t = tc.backend.convert_to_tensor(x0)

    evals, evecs, _ = tc.backend.lobpcg(a_sp, x0_t)
    assert evecs is not None
    evals_np = np.sort(tc.backend.numpy(evals))
    np.testing.assert_allclose(evals_np[-2:], [float(n - 1), float(n)], atol=1e-3)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("npb")])
def test_backend_lobpcg_callable(backend):
    n = 20
    k = 2
    data = np.arange(1, n + 1).astype("float32")
    data_t = tc.backend.convert_to_tensor(data)

    def op(v):
        return tc.backend.reshape(data_t, (-1, 1)) * v

    x0 = np.random.normal(size=(n, k)).astype("float32")
    x0_t = tc.backend.convert_to_tensor(x0)

    evals, evecs, _ = tc.backend.lobpcg(op, x0_t)
    assert evecs is not None
    evals_np = np.sort(tc.backend.numpy(evals))
    np.testing.assert_allclose(evals_np[-2:], [float(n - 1), float(n)], atol=1e-3)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_scatter(backend):
    np.testing.assert_allclose(
        tc.backend.scatter(
            tc.array_to_tensor(np.arange(8), dtype="int32"),
            tc.array_to_tensor(np.array([[1], [4]]), dtype="int32"),
            tc.array_to_tensor(np.array([0, 0]), dtype="int32"),
        ),
        np.array([0, 0, 2, 3, 0, 5, 6, 7]),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        tc.backend.scatter(
            tc.array_to_tensor(np.arange(8).reshape([2, 4]), dtype="int32"),
            tc.array_to_tensor(np.array([[0, 2], [1, 2], [1, 3]]), dtype="int32"),
            tc.array_to_tensor(np.array([0, 99, 0]), dtype="int32"),
        ),
        np.array([[0, 1, 0, 3], [4, 5, 99, 0]]),
        atol=1e-4,
    )
    answer = np.arange(8).reshape([2, 2, 2])
    answer[0, 1, 0] = 99
    np.testing.assert_allclose(
        tc.backend.scatter(
            tc.array_to_tensor(np.arange(8).reshape([2, 2, 2]), dtype="int32"),
            tc.array_to_tensor(np.array([[0, 1, 0]]), dtype="int32"),
            tc.array_to_tensor(np.array([99]), dtype="int32"),
        ),
        answer,
        atol=1e-4,
    )


@pytest.mark.parametrize("precision", [None, lf("highp")])
def test_numpy_onehot_dtype(npb, precision):
    result = tc.backend.onehot(np.array([0, 2]), 3)
    assert result.dtype == np.dtype(tc.rdtypestr)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_methods(backend):
    # TODO(@refraction-ray): add more methods
    np.testing.assert_allclose(
        tc.backend.softmax(tc.array_to_tensor(np.ones([3, 2]), dtype="float32")),
        np.ones([3, 2]) / 6.0,
        atol=1e-4,
    )

    arr = np.random.normal(size=(6, 6))

    np.testing.assert_allclose(
        tc.backend.adjoint(tc.array_to_tensor(arr + 1.0j * arr)),
        arr.T - 1.0j * arr.T,
        atol=1e-4,
    )

    arr = tc.backend.zeros([5], dtype="float32")
    np.testing.assert_allclose(
        tc.backend.sigmoid(arr),
        tc.backend.ones([5]) * 0.5,
        atol=1e-4,
    )
    ans = np.array([[1, 0.5j], [-0.5j, 1]])
    ans2 = ans @ ans
    ansp = tc.backend.sqrtmh(tc.array_to_tensor(ans2))
    # print(ansp @ ansp, ans @ ans)
    np.testing.assert_allclose(ansp @ ansp, ans @ ans, atol=1e-4)
    singularm = tc.array_to_tensor(np.diag([4.0, -1e-3]), dtype="float32")
    for psd in (False, True):
        np.testing.assert_allclose(
            tc.backend.sqrtmh(singularm, psd=psd),
            np.diag([2.0, 0.0]),
            atol=1e-5,
        )

    np.testing.assert_allclose(
        tc.backend.sum(tc.array_to_tensor(np.arange(4))), 6, atol=1e-4
    )

    indices = np.array([[1, 2], [0, 1]])
    ans = np.array([[[0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0]]])
    np.testing.assert_allclose(
        tc.backend.one_hot(tc.array_to_tensor(indices, dtype="int32"), 3),
        ans,
        atol=1e-4,
    )

    a = tc.array_to_tensor(np.array([1, 1, 3, 2, 2, 1]), dtype="int32")
    np.testing.assert_allclose(tc.backend.unique_with_counts(a)[0].shape[0], 3)

    np.testing.assert_allclose(
        tc.backend.cumsum(tc.array_to_tensor(np.array([[0.2, 0.2], [0.2, 0.4]]))),
        np.array([0.2, 0.4, 0.6, 1.0]),
        atol=1e-4,
    )

    np.testing.assert_allclose(
        tc.backend.max(tc.backend.ones([2, 2], "float32")), 1.0, atol=1e-4
    )
    np.testing.assert_allclose(
        tc.backend.min(
            tc.backend.cast(
                tc.backend.convert_to_tensor(np.array([[1.0, 2.0], [2.0, 3.0]])),
                "float64",
            ),
            axis=1,
        ),
        np.array([1.0, 2.0]),
        atol=1e-4,
    )  # by default no keepdim

    np.testing.assert_allclose(
        tc.backend.concat([tc.backend.ones([2, 2]), tc.backend.ones([1, 2])]),
        tc.backend.ones([3, 2]),
        atol=1e-5,
    )

    np.testing.assert_allclose(
        tc.backend.gather1d(
            tc.array_to_tensor(np.array([0, 1, 2])),
            tc.array_to_tensor(np.array([2, 1, 0]), dtype="int32"),
        ),
        np.array([2, 1, 0]),
        atol=1e-5,
    )

    def sum_(carry, x):
        return carry + x

    r = tc.backend.scan(sum_, tc.backend.ones([10, 2]), tc.backend.zeros([2]))
    np.testing.assert_allclose(r, 10 * np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_methods_2(backend):
    np.testing.assert_allclose(tc.backend.mean(tc.backend.ones([10])), 1.0, atol=1e-5)
    # acos acosh asin asinh atan atan2 atanh cosh (cos) tan tanh sinh (sin)
    np.testing.assert_allclose(
        tc.backend.exp(tc.backend.ones([2, 3])), np.exp(np.ones([2, 3])), atol=1e-5
    )
    np.testing.assert_allclose(
        tc.backend.log(2.0 * tc.backend.ones([2, 3])),
        np.log(2.0 * np.ones([2, 3])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.expm(tc.backend.ones([3, 3])),
        scipy.linalg.expm(np.ones([3, 3])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.acos(tc.backend.ones([2], dtype="float32")),
        np.arccos(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.acosh(tc.backend.ones([2], dtype="float32")),
        np.arccosh(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.asin(tc.backend.ones([2], dtype="float32")),
        np.arcsin(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.asinh(tc.backend.ones([2], dtype="float32")),
        np.arcsinh(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.atan(0.5 * tc.backend.ones([2], dtype="float32")),
        np.arctan(0.5 * tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.atan2(
            tc.backend.ones([1], dtype="float32"), tc.backend.ones([1], dtype="float32")
        ),
        np.arctan2(
            tc.backend.ones([1], dtype="float32"), tc.backend.ones([1], dtype="float32")
        ),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.atanh(0.5 * tc.backend.ones([2], dtype="float32")),
        np.arctanh(0.5 * tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.cosh(tc.backend.ones([2], dtype="float32")),
        np.cosh(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.tan(tc.backend.ones([2], dtype="float32")),
        np.tan(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.tanh(tc.backend.ones([2], dtype="float32")),
        np.tanh(tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.sinh(0.5 * tc.backend.ones([2], dtype="float32")),
        np.sinh(0.5 * tc.backend.ones([2])),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        tc.backend.eigvalsh(tc.backend.ones([2, 2])), np.array([0, 2]), atol=1e-5
    )
    np.testing.assert_allclose(
        tc.backend.left_shift(
            tc.backend.convert_to_tensor(np.array([4, 3])),
            tc.backend.convert_to_tensor(np.array([1, 1])),
        ),
        np.array([8, 6]),
    )
    np.testing.assert_allclose(
        tc.backend.right_shift(
            tc.backend.convert_to_tensor(np.array([4, 3])),
            tc.backend.convert_to_tensor(np.array([1, 1])),
        ),
        np.array([2, 1]),
    )
    np.testing.assert_allclose(
        tc.backend.bitwise_and(
            tc.backend.convert_to_tensor(np.array([12, 7])),
            tc.backend.convert_to_tensor(np.array([10, 5])),
        ),
        np.array(
            [8, 5]
        ),  # 12 & 10 = 1100 & 1010 = 1000 = 8, 7 & 5 = 0111 & 0101 = 0101 = 5
    )
    np.testing.assert_allclose(
        tc.backend.bitwise_xor(
            tc.backend.convert_to_tensor(np.array([12, 7])),
            tc.backend.convert_to_tensor(np.array([10, 5])),
        ),
        np.array(
            [6, 2]
        ),  # 12 ^ 10 = 1100 ^ 1010 = 0110 = 6, 7 ^ 5 = 0111 ^ 0101 = 0010 = 2
    )
    np.testing.assert_allclose(
        tc.backend.bitwise_or(
            tc.backend.convert_to_tensor(np.array([12, 7])),
            tc.backend.convert_to_tensor(np.array([10, 5])),
        ),
        np.array(
            [14, 7]
        ),  # 12 | 10 = 1100 | 1010 = 1110 = 14, 7 | 5 = 0111 | 0101 = 0111 = 7
    )
    assert tc.backend.any(tc.backend.convert_to_tensor(np.array([True, False])))
    assert not tc.backend.any(tc.backend.convert_to_tensor(np.array([False, False])))
    assert tc.backend.all(tc.backend.convert_to_tensor(np.array([True, True])))
    assert not tc.backend.all(tc.backend.convert_to_tensor(np.array([True, False])))
    assert tc.backend.any(tc.backend.convert_to_tensor(np.array([1, 0])))
    assert not tc.backend.any(tc.backend.convert_to_tensor(np.array([0, 0])))
    assert tc.backend.all(tc.backend.convert_to_tensor(np.array([1, 1])))
    assert not tc.backend.all(tc.backend.convert_to_tensor(np.array([1, 0])))
    np.testing.assert_allclose(
        tc.backend.mod(
            tc.backend.convert_to_tensor(np.array([4, 3])),
            tc.backend.convert_to_tensor(np.array([2, 2])),
        ),
        np.array([0, 1]),
    )
    np.testing.assert_allclose(
        tc.backend.arange(3),
        np.array([0, 1, 2]),
    )
    np.testing.assert_allclose(
        tc.backend.arange(1, 5, 2),
        np.array([1, 3]),
    )
    assert tc.backend.dtype(tc.backend.ones([])) == "complex64"
    edges = [-1, 3.3, 9.1, 10.0]
    values = tc.backend.convert_to_tensor(np.array([0.0, 4.1, 12.0], dtype=np.float32))
    r = tc.backend.numpy(tc.backend.searchsorted(edges, values))
    np.testing.assert_allclose(r, np.array([1, 2, 4]))
    p = tc.backend.convert_to_tensor(
        np.array(
            [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.2, 0.4], dtype=np.float32
        )
    )
    r = tc.backend.probability_sample(10000, p, status=np.random.uniform(size=[10000]))
    _, r = np.unique(r, return_counts=True)
    np.testing.assert_allclose(
        r - tc.backend.numpy(p) * 10000.0, np.zeros([10]), atol=200, rtol=1
    )
    np.testing.assert_allclose(
        tc.backend.std(tc.backend.cast(tc.backend.arange(1, 4), "float32")),
        0.81649658,
        atol=1e-5,
    )
    arr = np.random.normal(size=(6, 6))
    np.testing.assert_allclose(
        tc.backend.relu(tc.array_to_tensor(arr, dtype="float32")),
        np.maximum(arr, 0),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        tc.backend.det(tc.backend.convert_to_tensor(np.eye(3) * 2)), 8, atol=1e-5
    )
    np.testing.assert_allclose(
        tc.backend.zeros_like(tc.backend.ones([2, 2])), np.zeros([2, 2]), atol=1e-5
    )
    np.testing.assert_allclose(
        tc.backend.ones_like(tc.backend.zeros([2, 2])), np.ones([2, 2]), atol=1e-5
    )
    # Test with explicit dtype
    z = tc.backend.zeros_like(tc.backend.ones([2, 2]), dtype="float32")
    assert tc.backend.dtype(z) == "float32"
    o = tc.backend.ones_like(tc.backend.zeros([2, 2]), dtype="complex64")
    assert tc.backend.dtype(o) == "complex64"


@pytest.mark.parametrize("backend", [lf("torchb")])
def test_backend_dtype_compiled_round(backend):
    import torch

    def ones_like_round(a):
        return torch.ones_like(a, dtype=getattr(torch, tc.backend.dtype(a)))

    compiled = torch.compile(
        ones_like_round, fullgraph=True, dynamic=False, backend="eager"
    )
    for dtype_name in ("complex64", "complex128", "float32"):
        a = torch.ones(3, dtype=getattr(torch, dtype_name))
        out = compiled(a)
        assert out.dtype == a.dtype
        np.testing.assert_allclose(tc.backend.numpy(out), np.ones(3))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_probability_sample_two_level(backend):
    n, shots = 2**18, 20000
    rng = np.random.default_rng(7)
    delta = 5e-3
    p = np.full([n], delta / (n - 1), dtype=np.float32)
    p[0] = 1 - delta
    status = np.stack(
        [rng.uniform(0, delta / 2, size=shots), rng.uniform(size=shots)], axis=1
    ).astype(np.float32)
    f = tc.backend.jit(lambda p, s: tc.backend.probability_sample(shots, p, s))
    r = tc.backend.numpy(
        f(tc.backend.convert_to_tensor(p), tc.backend.convert_to_tensor(status))
    )
    # the low tail of status[:, 0] maps to the upper half of the tiny-probability outcomes,
    # which float32 single-level sampling cannot resolve next to p[0];
    # 20000 uniform draws over 2**17 outcomes give about 18500 distinct ones
    assert r.min() > 0 and r.max() < n
    assert len(np.unique(r)) > 17500

    n = 5001
    p = rng.exponential(size=[n])
    p[rng.uniform(size=[n]) < 0.2] = 0
    p[-51:] = 0
    p = (p / p.sum()).astype(np.float32)
    shots = 200000
    r = tc.backend.numpy(
        tc.backend.probability_sample(
            shots, tc.backend.convert_to_tensor(p), g=tc.backend.get_random_state(42)
        )
    )
    counts = np.bincount(r, minlength=n)
    assert len(counts) == n
    assert counts[p == 0].sum() == 0
    np.testing.assert_allclose(
        counts[:-1].reshape([50, 100]).sum(axis=1) / shots,
        p[:-1].reshape([50, 100]).sum(axis=1),
        atol=3e-3,
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_floor(backend):
    """Test floor method (element-wise, dtype/device preservation, integers unchanged)."""
    a = tc.backend.convert_to_tensor([-1.7, -0.0, 0.0, 0.2, 3.9])
    r = tc.backend.floor(a)
    expected = tc.backend.convert_to_tensor([-2.0, -0.0, 0.0, 0.0, 3.0])
    np.testing.assert_allclose(r, expected, atol=1e-6)
    assert tc.backend.dtype(r) == tc.backend.dtype(a)
    assert tc.backend.device(r) == tc.backend.device(a)
    ai = tc.backend.convert_to_tensor([0, 1, -2, 3])
    ri = tc.backend.floor(ai)
    np.testing.assert_allclose(ri, ai)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_clip(backend):
    """Test clip method (scalar/tensor bounds, broadcasting, dtype/device)."""
    a = tc.backend.convert_to_tensor([-2.0, -0.5, 0.0, 0.5, 10.0])
    a_min = tc.backend.convert_to_tensor(-1.0)
    a_max = tc.backend.convert_to_tensor(1.0)
    r = tc.backend.clip(a, a_min, a_max)
    expected = tc.backend.convert_to_tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(r, expected, atol=1e-6)
    assert tc.backend.dtype(r) == tc.backend.dtype(a)
    assert tc.backend.device(r) == tc.backend.device(a)
    a2 = tc.backend.convert_to_tensor([[-5.0, 0.0, 5.0], [1.0, 2.0, 3.0]])
    a2_min = tc.backend.convert_to_tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 2.0]])
    a2_max = tc.backend.convert_to_tensor([[0.0, 0.0, 4.0], [1.0, 2.0, 2.0]])
    r2 = tc.backend.clip(a2, a2_min, a2_max)
    expected2 = tc.backend.convert_to_tensor([[-1.0, 0.0, 4.0], [1.0, 2.0, 2.0]])
    np.testing.assert_allclose(r2, expected2, atol=1e-6)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_device_cpu_only(backend):
    a = tc.backend.ones([])
    dev_str = tc.backend.device(a)
    assert dev_str in ["cpu", "gpu:0"]
    tc.backend.device_move(a, dev_str)


@pytest.mark.skipif(
    len(tf.config.list_physical_devices()) == 1, reason="no GPU detected"
)
@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_device_cpu_gpu(backend):
    a = tc.backend.ones([])
    a1 = tc.backend.device_move(a, "gpu:0")
    dev_str = tc.backend.device(a1)
    assert dev_str == "gpu:0"
    a2 = tc.backend.device_move(a1, "cpu")
    assert tc.backend.device(a2) == "cpu"


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_dlpack(backend):
    a = tc.backend.ones([2, 2], dtype="float64")
    cap = tc.backend.to_dlpack(a)
    a1 = tc.backend.from_dlpack(cap)
    np.testing.assert_allclose(a, a1, atol=1e-5)


@pytest.mark.parametrize("target", ["jax", "tensorflow", "pytorch"])
@pytest.mark.parametrize(
    "layout",
    ["contiguous", "offset", "real", "imag", "slice", "transpose", "broadcast"],
)
def test_torch_dlpack_layout(torchb, target, layout):
    values = np.arange(6, dtype=np.float32)
    tensor = tc.backend.convert_to_tensor(values + 1j * (values + 1))
    views = {
        "contiguous": tensor,
        "offset": tensor[1:],
        "real": tensor.real,
        "imag": tensor.imag,
        "slice": tensor[::2],
        "transpose": tensor.reshape(2, 3).T,
        "broadcast": tensor[:1].expand(4),
    }
    source = views[layout]
    expected = tc.backend.numpy(source).copy()
    target_backend = tc.get_backend(target)
    result = tc.interfaces.general_args_to_backend(
        source, target_backend=target_backend, enable_dlpack=True
    )
    np.testing.assert_array_equal(target_backend.numpy(result), expected)
    np.testing.assert_array_equal(tc.backend.numpy(source), expected)
    assert target_backend.dtype(result) == tc.backend.dtype(source)
    if target == "pytorch":
        assert result.data_ptr() == source.data_ptr()


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_basic(backend):
    a1 = tc.backend.convert_to_tensor(np.arange(27))
    r1 = tc.backend.reshaped(a1, 3)
    assert r1.shape == (3, 3, 3)
    np.testing.assert_allclose(tc.backend.numpy(r1), np.arange(27).reshape(3, 3, 3))
    d, n = 4, 3
    dim = d**n
    mat = np.arange(dim * dim, dtype=np.float32).reshape(dim, dim)
    a2 = tc.backend.convert_to_tensor(mat)
    r2 = tc.backend.reshaped(a2, d)
    assert r2.shape == (d,) * (2 * n)
    np.testing.assert_allclose(tc.backend.numpy(r2), mat.reshape((d,) * (2 * n)))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_zero_size(backend):
    """size == 0 returns a canonical empty vector shape (0,) regardless of input shape."""
    a0 = tc.backend.convert_to_tensor(np.array([], dtype=np.float32))
    r0 = tc.backend.reshaped(a0, 3)
    assert r0.shape == (0,)
    assert tc.backend.sizen(r0) == 0

    a1 = tc.backend.convert_to_tensor(np.zeros((2, 0), dtype=np.float32))
    r1 = tc.backend.reshaped(a1, 5)
    assert r1.shape == (0,)
    assert tc.backend.sizen(r1) == 0


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_dtype_device_preserved(backend):
    """Reshape should not change dtype or device."""
    a = tc.backend.ones([16], dtype="float32")
    dev = tc.backend.device(a)
    r = tc.backend.reshaped(a, 2)
    assert r.shape == (2, 2, 2, 2)
    assert tc.backend.dtype(r) == tc.backend.dtype(a)
    assert tc.backend.device(r) == dev


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_scalar_size_one(backend):
    """size == 1 stays scalar: nleg = 0 so shape () is kept."""
    a = tc.backend.ones([])  # scalar tensor, total size = 1
    r = tc.backend.reshaped(a, 2)
    assert r.shape == ()
    np.testing.assert_allclose(tc.backend.numpy(r), tc.backend.numpy(a))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_invalid_d_raises(backend):
    """d must be a positive integer: non-int or <=0 should raise."""
    a = tc.backend.ones([4], dtype="float32")
    with pytest.raises(ValueError):
        tc.backend.reshaped(a, 0)
    with pytest.raises(ValueError):
        tc.backend.reshaped(a, -2)
    with pytest.raises(ValueError):
        tc.backend.reshaped(a, 2.5)  # not an int


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_reshaped_non_power_raises(backend):
    """When size is not a power of d, raise ValueError."""
    a = tc.backend.convert_to_tensor(np.arange(10))
    with pytest.raises(ValueError):
        tc.backend.reshaped(a, 3)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_arg_cmp(backend):
    np.testing.assert_allclose(tc.backend.argmax(tc.backend.ones([3], "float64")), 0)
    np.testing.assert_allclose(
        tc.backend.argmax(
            tc.array_to_tensor(np.array([[1, 2], [3, 4]]), dtype="float64")
        ),
        np.array([1, 1]),
    )
    np.testing.assert_allclose(
        tc.backend.argmin(
            tc.array_to_tensor(np.array([[1, 2], [3, 4]]), dtype="float64"), axis=-1
        ),
        np.array([0, 0]),
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_argsort(backend):
    # Test basic argsort functionality
    a = tc.array_to_tensor(np.array([3, 1, 2]), dtype="float32")
    result = tc.backend.argsort(a)
    expected = np.array([1, 2, 0])  # indices that would sort the array
    np.testing.assert_allclose(result, expected)

    # Test argsort with 2D array, default axis=-1
    b = tc.array_to_tensor(np.array([[3, 1, 2], [4, 0, 1]]), dtype="float32")
    result = tc.backend.argsort(b)
    expected = np.array([[1, 2, 0], [1, 2, 0]])
    np.testing.assert_allclose(result, expected)

    # Test argsort with 2D array, axis=0
    result = tc.backend.argsort(b, axis=0)
    expected = np.array([[0, 1, 1], [1, 0, 0]])
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_tree_map(backend):
    def f(a, b):
        return a + b

    r = tc.backend.tree_map(
        f, {"a": tc.backend.ones([2])}, {"a": 2 * tc.backend.ones([2])}
    )
    np.testing.assert_allclose(r["a"], 3 * np.ones([2]), atol=1e-4)

    def _add(a, b):
        return a + b

    ans = tc.backend.tree_map(
        _add,
        {"a": tc.backend.ones([2]), "b": tc.backend.ones([3])},
        {"a": tc.backend.ones([2]), "b": tc.backend.ones([3])},
    )
    np.testing.assert_allclose(ans["a"], 2 * np.ones([2]))


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_randoms(backend):
    @partial(tc.backend.jit, static_argnums=0)
    def random_matrixn(key):
        tc.backend.set_random_state(key)
        r1 = tc.backend.implicit_randn(shape=[2, 2], mean=0.5)
        r2 = tc.backend.implicit_randn(shape=[2, 2], mean=0.5)
        return r1, r2

    key = 42
    if tc.backend.name == "tensorflow":
        key = tf.random.Generator.from_seed(42)
    r11, r12 = random_matrixn(key)
    if tc.backend.name == "tensorflow":
        key = tf.random.Generator.from_seed(42)
    r21, r22 = random_matrixn(key)
    np.testing.assert_allclose(r11, r21, atol=1e-4)
    np.testing.assert_allclose(r12, r22, atol=1e-4)
    assert not np.allclose(r11, r12, atol=1e-4)

    def random_matrixu(key):
        tc.backend.set_random_state(key)
        r1 = tc.backend.implicit_randu(shape=[2, 2], high=2)
        r2 = tc.backend.implicit_randu(shape=[2, 2], high=1)
        return r1, r2

    key = 42
    r31, r32 = random_matrixu(key)
    np.testing.assert_allclose(r31.shape, [2, 2])
    assert np.any(tc.backend.numpy(r32) > 0)
    assert not np.allclose(r31, r32, atol=1e-4)

    def random_matrixc(key):
        tc.backend.set_random_state(key)
        r1 = tc.backend.implicit_randc(a=[1, 2, 3], shape=(2, 2))
        r2 = tc.backend.implicit_randc(a=[1, 2, 3], shape=(2, 2), p=[0.1, 0.4, 0.5])
        return r1, r2

    r41, r42 = random_matrixc(key)
    np.testing.assert_allclose(r41.shape, [2, 2])
    assert np.any(tc.backend.numpy(r42 > 0) & tc.backend.numpy(r42 < 4))


def vqe_energy(inputs, param, n, nlayers):
    c = tc.Circuit(n, inputs=inputs)
    paramc = tc.backend.cast(param, "complex64")

    for i in range(n):
        c.H(i)
    for j in range(nlayers):
        for i in range(n - 1):
            c.ryy(i, i + 1, theta=paramc[2 * j, i])
            # c.any(
            #     i,
            #     i + 1,
            #     unitary=tc.backend.cos(paramc[2 * j, i]) * iir
            #     + tc.backend.sin(paramc[2 * j, i]) * 1.0j * yzr,
            # )
        for i in range(n):
            c.rx(i, theta=paramc[2 * j + 1, i])
    e = 0.0
    for i in range(n):
        e += c.expectation((tc.gates.x(), [i]))
    for i in range(n - 1):  # OBC
        e += c.expectation((tc.gates.z(), [i]), (tc.gates.z(), [(i + 1) % n]))
    e = tc.backend.real(e)
    return e


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_vvag(backend):
    n = 4
    nlayers = 3
    inp = tc.backend.ones([2**n]) / 2 ** (n / 2)
    param = tc.backend.ones([2 * nlayers, n])
    # inp = tc.backend.cast(inp, "complex64")
    # param = tc.backend.cast(param, "complex64")

    vqe_energy_p = partial(vqe_energy, n=n, nlayers=nlayers)

    vg = tc.backend.value_and_grad(vqe_energy_p, argnums=(0, 1))
    v0, (g00, g01) = vg(inp, param)

    batch = 8
    inps = tc.backend.ones([batch, 2**n]) / 2 ** (n / 2)
    inps = tc.backend.cast(inps, "complex64")

    pvag = tc.backend.vvag(vqe_energy_p, argnums=(0, 1))
    v1, (g10, g11) = pvag(inps, param)
    print(v1.shape, g10.shape, g11.shape)
    np.testing.assert_allclose(v1[0], v0, atol=1e-4)
    np.testing.assert_allclose(g10[0], g00, atol=1e-4)
    np.testing.assert_allclose(g11 / batch, g01, atol=1e-4)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_vvag_dict(backend):
    def dict_plus(x, y):
        a = x["a"]
        return tc.backend.real((a + y)[0])

    dp_vvag = tc.backend.vvag(dict_plus, vectorized_argnums=1, argnums=0)
    x = {"a": tc.backend.ones([1])}
    y = tc.backend.ones([20, 1])
    v, g = dp_vvag(x, y)
    np.testing.assert_allclose(v.shape, [20])
    np.testing.assert_allclose(g["a"], 20.0, atol=1e-4)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_vjp(backend):
    def f(x):
        return x**2

    inputs = tc.backend.ones([2, 2])
    v, g = tc.backend.vjp(f, inputs, inputs)
    np.testing.assert_allclose(v, inputs, atol=1e-5)
    np.testing.assert_allclose(g, 2 * inputs, atol=1e-5)

    def f2(x, y):
        return x + y, x - y

    inputs = [tc.backend.ones([2]), tc.backend.ones([2])]
    v = [2.0 * t for t in inputs]
    v, g = tc.backend.vjp(f2, inputs, v)
    np.testing.assert_allclose(v[1], np.zeros([2]), atol=1e-5)
    np.testing.assert_allclose(g[0], 4 * np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_vjp_complex(backend):
    def f(x):
        return tc.backend.conj(x)

    inputs = tc.backend.ones([1]) + 1.0j * tc.backend.ones([1])
    v = tc.backend.ones([1], dtype="complex64")
    v, g = tc.backend.vjp(f, inputs, v)
    np.testing.assert_allclose(tc.backend.numpy(g), np.ones([1]), atol=1e-5)

    def f2(x):
        return x**2

    inputs = tc.backend.ones([1]) + 1.0j * tc.backend.ones([1])
    v = tc.backend.ones([1], dtype="complex64")  # + 1.0j * tc.backend.ones([1])
    v, g = tc.backend.vjp(f2, inputs, v)
    # note how vjp definition on complex function is different in jax backend
    if tc.backend.name == "jax":
        np.testing.assert_allclose(tc.backend.numpy(g), 2 + 2j, atol=1e-5)
    else:
        np.testing.assert_allclose(tc.backend.numpy(g), 2 - 2j, atol=1e-5)


def test_vjp_vmap_torch(torchb):
    K = tc.backend
    x = K.convert_to_tensor([1.0, 2.0])
    cotangents = K.eye(2, dtype="float32")
    values, gradients = K.vmap(lambda v: K.vjp(lambda y: y**3, x, v))(cotangents)
    np.testing.assert_allclose(K.numpy(values), [[1.0, 8.0], [1.0, 8.0]])
    np.testing.assert_allclose(K.numpy(gradients), np.diag([3.0, 12.0]))


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
def test_derivative_higher_order_torch(torchb, mode):
    K = tc.backend
    x = K.convert_to_tensor([1.0, 2.0])

    def derivative(y):
        return K.sum(getattr(K, mode)(lambda z: z**3, y, K.ones_like(y))[1])

    np.testing.assert_allclose(K.numpy(K.grad(derivative)(x)), [6.0, 12.0])


def test_jac_sqrtmh_torch(torchb):
    K = tc.backend
    x = K.convert_to_tensor([1.0, 4.0])

    def root(y):
        return K.sqrtmh(K.diagflat(y), psd=True)

    forward = K.jacfwd(root)(x)
    reverse = K.jacrev(root)(x)
    np.testing.assert_allclose(K.numpy(forward), K.numpy(reverse), atol=1e-6)
    expected = np.zeros((2, 2, 2))
    expected[0, 0, 0], expected[1, 1, 1] = 0.5, 0.25
    np.testing.assert_allclose(K.numpy(forward), expected, atol=1e-6)


# TODO(@refraction-ray): consistent and unified pytree utils for pytorch backend?


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_vjp_pytree(backend):
    def f3(d):
        return d["a"] + d["b"], d["a"]

    inputs = {"a": tc.backend.ones([2]), "b": tc.backend.ones([1])}
    v = (tc.backend.ones([2]), tc.backend.zeros([2]))
    v, g = tc.backend.vjp(f3, inputs, v)
    np.testing.assert_allclose(v[0], 2 * np.ones([2]), atol=1e-5)
    np.testing.assert_allclose(g["a"], np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_jvp(backend):
    def f(x):
        return x**2

    inputs = tc.backend.ones([2, 2])
    v, g = tc.backend.jvp(f, inputs, inputs)
    np.testing.assert_allclose(v, inputs, atol=1e-5)
    np.testing.assert_allclose(g, 2 * inputs, atol=1e-5)

    def f2(x, y):
        return x + y, x - y

    inputs = [tc.backend.ones([2]), tc.backend.ones([2])]
    v = [2.0 * t for t in inputs]
    v, g = tc.backend.jvp(f2, inputs, v)
    np.testing.assert_allclose(v[1], np.zeros([2]), atol=1e-5)
    np.testing.assert_allclose(g[0], 4 * np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_jvp_complex(backend):
    def f(x):
        return tc.backend.conj(x)

    inputs = tc.backend.ones([1]) + 1.0j * tc.backend.ones([1])
    v = tc.backend.ones([1], dtype="complex64")
    v, g = tc.backend.jvp(f, inputs, v)
    # numpy auto numpy doesn't work for torch conjugate tensor
    np.testing.assert_allclose(tc.backend.numpy(g), np.ones([1]), atol=1e-5)

    def f2(x):
        return x**2

    inputs = tc.backend.ones([1]) + 1.0j * tc.backend.ones([1])
    v = tc.backend.ones([1]) + 1.0j * tc.backend.ones([1])
    v, g = tc.backend.jvp(f2, inputs, v)
    np.testing.assert_allclose(tc.backend.numpy(g), 4.0j, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_jvp_pytree(backend):
    def f3(d):
        return d["a"] + d["b"], d["a"]

    inputs = {"a": tc.backend.ones([2]), "b": tc.backend.ones([1])}
    tangents = {"a": tc.backend.ones([2]), "b": tc.backend.ones([1])}
    v, g = tc.backend.jvp(f3, inputs, tangents)
    np.testing.assert_allclose(tc.backend.numpy(v[0]), 2 * np.ones([2]), atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(v[1]), np.ones([2]), atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(g[0]), 2 * np.ones([2]), atol=1e-5)
    np.testing.assert_allclose(tc.backend.numpy(g[1]), np.ones([2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("mode", ["jacfwd", "jacrev"])
def test_jac(backend, mode):
    backend_jac = getattr(tc.backend, mode)

    def f(x):
        return x**2

    x = tc.backend.ones([3])
    jacf = backend_jac(f)
    np.testing.assert_allclose(jacf(x), 2 * np.eye(3), atol=1e-5)

    def f2(x):
        return x**2, x

    jacf2 = backend_jac(f2)
    np.testing.assert_allclose(jacf2(x)[1], np.eye(3), atol=1e-5)
    np.testing.assert_allclose(jacf2(x)[0], 2 * np.eye(3), atol=1e-5)

    def f3(x, y):
        return x + y**2

    jacf3 = backend_jac(f3, argnums=(0, 1))
    jacf3jit = tc.backend.jit(backend_jac(f3, argnums=(0, 1)))
    np.testing.assert_allclose(jacf3jit(x, x)[1], 2 * np.eye(3), atol=1e-5)
    np.testing.assert_allclose(jacf3(x, x)[1], 2 * np.eye(3), atol=1e-5)

    def f4(x, y):
        return x**2, y

    # note the subtle difference of two tuples order in jacrev and jacfwd for current API
    # the value happen to be the same here, though
    jacf4 = backend_jac(f4, argnums=(0, 1))
    jacf4jit = tc.backend.jit(backend_jac(f4, argnums=(0, 1)))
    np.testing.assert_allclose(jacf4jit(x, x)[1][1], np.eye(3), atol=1e-5)
    np.testing.assert_allclose(jacf4jit(x, x)[0][1], np.zeros([3, 3]), atol=1e-5)
    np.testing.assert_allclose(jacf4(x, x)[1][1], np.eye(3), atol=1e-5)
    np.testing.assert_allclose(jacf4(x, x)[0][1], np.zeros([3, 3]), atol=1e-5)

    def f5(x, y):
        return x**2, y * tc.backend.sum(x)

    jacf5 = backend_jac(f5, argnums=-1)(x, tc.backend.ones([2]))
    np.testing.assert_allclose(jacf5[0], np.zeros([3, 2]), atol=1e-5)
    np.testing.assert_allclose(jacf5[1], 3 * np.eye(2), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("mode", ["jacfwd", "jacrev"])
def test_jac_md_input(backend, mode):
    backend_jac = getattr(tc.backend, mode)

    def f(x):
        return x**2

    x = tc.backend.ones([2, 3])
    jacf = backend_jac(f)
    np.testing.assert_allclose(jacf(x).shape, [2, 3, 2, 3], atol=1e-5)

    def f2(x):
        return tc.backend.sum(x, axis=0)

    x = tc.backend.ones([2, 3])
    jacf2 = backend_jac(f2)
    np.testing.assert_allclose(jacf2(x).shape, [3, 2, 3], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
@pytest.mark.parametrize("mode", ["jacfwd", "jacrev"])
def test_jac_tall(backend, mode):
    backend_jac = getattr(tc.backend, mode)

    h = tc.backend.ones([5, 3])

    def f(x):
        x = tc.backend.reshape(x, [-1, 1])
        return tc.backend.reshape(h @ x, [-1])

    x = tc.backend.ones([3])
    jacf = backend_jac(f)
    np.testing.assert_allclose(jacf(x), np.ones([5, 3]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_vvag_has_aux(backend):
    def f(x):
        y = tc.backend.sum(x)
        return tc.backend.real(y**2), y

    fvvag = tc.backend.vvag(f, has_aux=True)
    (_, v1), _ = fvvag(tc.backend.ones([10, 2]))
    np.testing.assert_allclose(v1, 2 * tc.backend.ones([10]))


def test_torch_svd_complex(torchb, highp):
    matrix = tc.array_to_tensor(
        np.array([[1 + 2j, 3 - 1j, 2 + 0.5j], [-2 + 1j, 0.3 - 2j, 1 + 1j]])
    )
    u, s, vh, discarded = tc.backend.svd(matrix)
    np.testing.assert_allclose((u * s) @ vh, matrix, atol=1e-12)
    assert discarded.shape == (0,)

    def loss(a):
        u, s, vh, _ = tc.backend.svd(a)
        return tc.backend.sum(tc.backend.real((u * s) @ vh) ** 2)

    np.testing.assert_allclose(
        tc.backend.grad(loss)(matrix), 2 * tc.backend.real(matrix), atol=1e-12
    )
    node = tn.Node(matrix, backend="pytorch")
    left, singular, right, _ = tn.split_node_full_svd(node, [node[0]], [node[1]])
    np.testing.assert_allclose(
        left.tensor @ singular.tensor @ right.tensor, matrix, atol=1e-12
    )


def test_torch_svd_truncation(torchb):
    tensor = tc.array_to_tensor(
        np.array([[5j, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, 0]]).reshape(2, 2, 3)
    )
    for options, keep in [
        ({"max_singular_values": 2}, 2),
        ({"max_truncation_error": 1.1}, 2),
        ({"max_truncation_error": 0.22, "relative": True}, 2),
        ({"max_singular_values": 1, "max_truncation_error": 1.1}, 1),
    ]:
        u, s, vh, discarded = tc.backend.svd(tensor, pivot_axis=2, **options)
        assert u.shape == (2, 2, keep)
        assert vh.shape == (keep, 3)
        assert s.dtype == tensor.dtype
        np.testing.assert_allclose(s, np.array([5, 3, 1])[:keep])
        np.testing.assert_allclose(discarded, np.array([5, 3, 1])[keep:])
        expected = np.zeros((4, 3), dtype=np.complex64)
        expected[np.arange(keep), np.arange(keep)] = np.array([5j, 3, 1])[:keep]
        np.testing.assert_allclose(u.reshape(4, keep) @ (s[:, None] * vh), expected)


def test_jax_svd(jaxb, highp):
    def l(A):
        u, _, v, _ = tc.backend.svd(A)
        return tc.backend.real(u[0, 0] * v[0, 0])

    def numericald(A):
        eps = 1e-6
        DA = np.zeros_like(A)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                dA = np.zeros_like(A)
                dA[i, j] = 1
                DA[i, j] = (l(A + eps * dA) - l(A)) / eps - 1.0j * (
                    l(A + eps * 1.0j * dA) - l(A)
                ) / eps
        return DA

    def analyticald(A):
        A = tc.backend.convert_to_tensor(A)
        g = tc.backend.grad(l)
        return g(A)

    for shape in [(2, 2), (3, 3), (2, 3), (4, 2)]:
        m = np.random.normal(size=shape).astype(
            np.complex128
        ) + 1.0j * np.random.normal(size=shape).astype(np.complex128)
        print(m)
        np.testing.assert_allclose(numericald(m), analyticald(m), atol=1e-3)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
def test_qr(backend, highp):
    def get_random_complex(shape):
        result = np.random.random(shape) + np.random.random(shape) * 1j
        return tc.backend.convert_to_tensor(result.astype(dtype))

    np.random.seed(0)
    A1 = get_random_complex((2, 2))
    A2 = tc.backend.convert_to_tensor(np.array([[1.0, 0.0], [0.0, 0.0]]).astype(dtype))
    X = get_random_complex((2, 2))

    def func(A, x):
        x = tc.backend.cast(x, "complex64")
        Q, R = tc.backend.qr(A + X * x)
        return tc.backend.real(tc.backend.sum(tc.backend.matmul(Q, R)))

    def grad(A, x):
        return tc.backend.grad(func, argnums=1)(A, x)

    for A in [A1, A2]:
        epsilon = tc.backend.convert_to_tensor(1e-3)
        n_grad = (func(A, epsilon) - func(A, -epsilon)) / (2 * epsilon)
        a_grad = grad(A, tc.backend.convert_to_tensor(0.0))
        np.testing.assert_allclose(n_grad, a_grad, atol=1e-3)


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("operation", ["qr", "rq"])
@pytest.mark.parametrize("diagonal", [0.0, 1e-9, -1e-9])
def test_qr_rq_small_diagonal_gradient(backend, highp, operation, diagonal):
    matrix = np.array([[diagonal, 1 + 2j], [0.0, 3 - 1j]], dtype=np.complex128)
    if operation == "rq":
        matrix = matrix.conj().T
    tensor = tc.backend.convert_to_tensor(matrix)

    for non_negative in [False, True]:

        def loss(a):
            left, right = getattr(tc.backend, operation)(a, 1, non_negative)
            return tc.backend.real(tc.backend.sum(left @ right))

        np.testing.assert_allclose(
            tc.backend.numpy(tc.backend.grad(loss)(tensor)),
            np.ones_like(matrix),
            atol=2e-7,
        )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
@pytest.mark.parametrize("operation", ["qr", "rq"])
def test_qr_rq_zero_diagonal_gradient_single(backend, operation):
    matrix = np.array([[0.0, 1 + 2j], [0.0, 3 - 1j]], dtype=np.complex64)
    if operation == "rq":
        matrix = matrix.conj().T
    tensor = tc.backend.convert_to_tensor(matrix)

    for non_negative in [False, True]:

        def loss(a):
            left, right = getattr(tc.backend, operation)(a, 1, non_negative)
            return tc.backend.real(tc.backend.sum(left @ right))

        np.testing.assert_allclose(
            tc.backend.numpy(tc.backend.grad(loss)(tensor)),
            np.ones_like(matrix),
            atol=0.2,
        )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb")])
def test_qr_wide_ad(backend, highp):
    def qr_loss(p):
        # Create a non-square WIDE matrix (mimicking gate_to_MPO split)
        p_c = tc.backend.cast(p, "complex128")
        data = np.arange(64).reshape((4, 16)).astype(np.complex128)
        data = data + 1j * data[::-1, :]
        A = tc.backend.convert_to_tensor(data) * p_c

        Q1, R1 = tc.backend.qr(A)
        Q2, R2 = tc.backend.qr(R1)

        return tc.backend.real(
            tc.backend.sum(Q1) + tc.backend.sum(Q2) + tc.backend.sum(R2)
        )

    if tc.backend.name == "tensorflow":
        p = tf.Variable(1.0, dtype=tf.float64)
    else:
        p = tc.backend.convert_to_tensor(1.0, dtype="float64")

    vg = tc.backend.value_and_grad(qr_loss)
    _, grad_ad = vg(p)

    eps = 1e-7

    def loss_val(p_val):
        if tc.backend.name == "tensorflow":
            return float(qr_loss(tf.constant(p_val, dtype=tf.float64)))
        return float(qr_loss(tc.backend.convert_to_tensor(p_val, dtype="float64")))

    val_p = loss_val(1.0 + eps)
    val_m = loss_val(1.0 - eps)
    grad_num = (val_p - val_m) / (2 * eps)

    np.testing.assert_allclose(float(grad_ad), grad_num, atol=1e-5)


def test_torchqr_vmap(torchb):
    import torch
    from tensorcircuit.backends.pytorch_ops import torchqr

    inputs = torch.randn(6, 4, 4, dtype=torch.complex64)
    q, r = torch.func.vmap(torchqr.apply)(inputs)
    assert q.shape == (6, 4, 4)
    assert r.shape == (6, 4, 4)
    assert torch.allclose(q @ r, inputs, atol=1e-4)


def test_torchqr_vmap_grad_matches_eager(torchb):
    import torch
    from tensorcircuit.backends.pytorch_ops import torchqr

    inputs = torch.randn(3, 4, 4, dtype=torch.complex64)

    def loss(a):
        q, r = torchqr.apply(a)
        return (q @ r).abs().sum()

    g_batch = torch.func.vmap(torch.func.grad(loss))(inputs)
    assert g_batch.shape == (3, 4, 4)
    assert torch.isfinite(g_batch.real).all()
    for i in range(inputs.shape[0]):
        a = inputs[i].clone().requires_grad_(True)
        loss(a).backward()
        assert torch.allclose(g_batch[i], a.grad, atol=1e-4)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_sparse_methods(backend):
    values = tc.backend.convert_to_tensor(np.array([1.0, 2.0]))
    values = tc.backend.cast(values, "complex64")
    indices = tc.backend.convert_to_tensor(np.array([[0, 0], [1, 1]]))
    indices = tc.backend.cast(indices, "int64")
    spa = tc.backend.coo_sparse_matrix(indices, values, shape=[4, 4])
    vec = tc.backend.ones([4, 1])
    da = np.array(
        [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex64
    )
    assert tc.backend.is_sparse(spa) is True
    assert tc.backend.is_sparse(vec) is False
    np.testing.assert_allclose(
        tc.backend.to_dense(spa),
        da,
        atol=1e-5,
    )
    assert tc.backend.reshape(tc.backend.to_dense(spa), [-1]).shape == (16,)
    np.testing.assert_allclose(
        tc.backend.sparse_dense_matmul(spa, vec),
        np.array([[1], [2], [0], [0]], dtype=np.complex64),
        atol=1e-5,
    )
    spa_np = tc.backend.numpy(spa)
    np.testing.assert_allclose(spa_np.todense(), da, atol=1e-6)
    np.testing.assert_allclose(
        tc.backend.to_dense(tc.backend.coo_sparse_matrix_from_numpy(spa_np)),
        da,
        atol=1e-5,
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_randoms_v2(backend):
    g = tc.backend.get_random_state(42)
    for t in tc.backend.stateful_randc(g, 3, [3]):
        assert t >= 0
        assert t < 3
    key = tc.backend.get_random_state(42)
    r = []
    for _ in range(2):
        key, subkey = tc.backend.random_split(key)
        r.append(tc.backend.stateful_randc(subkey, 3, [5]))
    assert tuple(r[0]) != tuple(r[1])


def test_tf_adjacent_seeds_independent(tfb):
    r0 = tc.backend.stateful_randu(tc.backend.get_random_state(0), shape=[8])
    r1 = tc.backend.stateful_randu(tc.backend.get_random_state(1), shape=[8])
    # Philox emits four numbers per counter step, so a counter-only seed shift
    # would make r1 a copy of r0 shifted by four
    assert not np.allclose(r1[:4], r0[4:])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_randoms_v3(backend):
    tc.backend.set_random_state(42)
    for _ in range(2):
        r1 = tc.backend.implicit_randu()
    key = tc.backend.get_random_state(42)
    for _ in range(2):
        key, subkey = tc.backend.random_split(key)
        r2 = tc.backend.stateful_randu(subkey)
    np.testing.assert_allclose(r1, r2, atol=1e-5)

    @tc.backend.jit
    def f(key):
        tc.backend.set_random_state(key)
        r = []
        for _ in range(3):
            r.append(tc.backend.implicit_randu()[0])
        return r

    @tc.backend.jit
    def f2(key):
        r = []
        for _ in range(3):
            key, subkey = tc.backend.random_split(key)
            r.append(tc.backend.stateful_randu(subkey)[0])
        return r

    key = tc.backend.get_random_state(43)
    r = f(key)
    key = tc.backend.get_random_state(43)
    r1 = f2(key)
    np.testing.assert_allclose(r[-1], r1[-1], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_function_level_set(backend):
    def f(x):
        return tc.backend.ones([x])

    f_jax_128 = tc.set_function_backend("jax")(tc.set_function_dtype("complex128")(f))
    # note the order to enable complex 128 in jax backend

    assert f_jax_128(3).dtype.__str__() == "complex128"


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_function_level_set_contractor(backend):
    @tc.set_function_contractor("branch")
    def f():
        return tc.contractor

    print(f())
    print(tc.contractor)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_with_level_set(backend):
    with tc.runtime_backend("jax"):
        with tc.runtime_dtype("complex128"):
            with tc.runtime_contractor("branch"):
                assert tc.backend.ones([2]).dtype.__str__() == "complex128"
                print(tc.contractor)
    print(tc.contractor)
    print(tc.backend.name)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb")])
def test_with_level_set_return(backend):
    with tc.runtime_backend("jax") as K:
        assert K.name == "jax"


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_grad_has_aux(backend):
    def f(x):
        return tc.backend.real(x**2), x**3

    vg = tc.backend.value_and_grad(f, has_aux=True)

    np.testing.assert_allclose(
        vg(tc.backend.ones([]))[1], 2 * tc.backend.ones([]), atol=1e-5
    )

    def f2(x):
        return tc.backend.real(x**2), (x**3, tc.backend.ones([3]))

    gs = tc.backend.grad(f2, has_aux=True)
    np.testing.assert_allclose(gs(tc.backend.ones([]))[0], 2.0, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb")])
def test_solve(backend):
    A = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 1]], dtype=np.float32)
    A = tc.backend.convert_to_tensor(A)
    x = np.ones([3, 1], dtype=np.float32)
    x = tc.backend.convert_to_tensor(x)
    b = (A @ x)[:, 0]
    print(A.shape, b.shape)
    xp = tc.backend.solve(A, b, assume_a="her")
    np.testing.assert_allclose(xp, x[:, 0], atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_treeutils(backend):
    d0 = {"a": np.ones([2]), "b": [tc.backend.zeros([]), tc.backend.ones([1, 1])]}
    leaves, treedef = tc.backend.tree_flatten(d0)
    d1 = tc.backend.tree_unflatten(treedef, leaves)
    d2 = tc.backend.tree_map(lambda x: 2 * x, d1)
    np.testing.assert_allclose(2 * np.ones([1, 1]), d2["b"][1])


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_optimizers(backend):
    if tc.backend.name == "jax":
        try:
            import optax
        except ImportError:
            pytest.skip("optax is not installed")

    if tc.backend.name == "pytorch":
        try:
            import torch
        except ImportError:
            pytest.skip("torch is not installed")

    def f(params, n):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, params["a"])
        c = tc.templates.blocks.example_block(c, params["b"])
        return tc.backend.real(c.expectation([tc.gates.x(), [n // 2]]))

    vgs = tc.backend.jit(tc.backend.value_and_grad(f, argnums=0), static_argnums=1)

    def get_opt():
        if tc.backend.name == "tensorflow":
            optimizer1 = tf.keras.optimizers.Adam(5e-2)
            opt = tc.backend.optimizer(optimizer1)
        elif tc.backend.name == "jax":
            optimizer2 = optax.adam(5e-2)
            opt = tc.backend.optimizer(optimizer2)
        elif tc.backend.name == "pytorch":
            optimizer3 = partial(torch.optim.Adam, lr=5e-2)
            opt = tc.backend.optimizer(optimizer3)
        else:
            raise ValueError("%s doesn't support optimizer interface" % tc.backend.name)
        return opt

    n = 3
    opt = get_opt()

    params = {
        "a": tc.backend.ones([4, n], dtype="float32"),
        "b": tc.backend.ones([4, n], dtype="float32"),
    }

    for _ in range(20):
        loss, grads = vgs(params, n)
        params = opt.update(grads, params)
        print(loss)

    assert loss < -0.7

    def f2(params, n):
        c = tc.Circuit(n)
        c = tc.templates.blocks.example_block(c, params)
        return tc.backend.real(c.expectation([tc.gates.x(), [n // 2]]))

    vgs2 = tc.backend.jit(tc.backend.value_and_grad(f2, argnums=0), static_argnums=1)

    params = tc.backend.ones([4, n], dtype="float32")
    opt = get_opt()

    for _ in range(20):
        loss, grads = vgs2(params, n)
        params = opt.update(grads, params)
        print(loss)

    assert loss < -0.7


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_hessian(backend):
    # hessian support is now very fragile and especially has potential issues on tf backend
    def f(param):
        return tc.backend.sum(param**2)

    hf = tc.backend.hessian(f)
    param = tc.backend.ones([2])
    np.testing.assert_allclose(hf(param), 2 * tc.backend.eye(2), atol=1e-5)

    param = tc.backend.ones([2, 2])
    assert list(hf(param).shape) == [2, 2, 2, 2]  # possible tf retracing?

    def circuit_f(param):
        c = tc.Circuit(2)
        c.rx(0, theta=param[0])
        c.ry(1, theta=param[1])
        c.cnot(0, 1)
        return tc.backend.real(c.expectation_ps(z=[1]))

    param = tc.backend.convert_to_tensor([1.0, 0.7])
    diagonal = -np.cos(1.0) * np.cos(0.7)
    offdiagonal = np.sin(1.0) * np.sin(0.7)
    expected = [[diagonal, offdiagonal], [offdiagonal, diagonal]]
    np.testing.assert_allclose(
        tc.backend.hessian(circuit_f)(param), expected, atol=1e-5
    )


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_nested_vmap(backend):
    def f(x, w):
        c = tc.Circuit(4)
        for i in range(4):
            c.rx(i, theta=x[i])
            c.ry(i, theta=w[i])
        return tc.backend.stack([c.expectation_ps(z=[i]) for i in range(4)])

    def fa1(*args):
        r = tc.backend.vmap(f, vectorized_argnums=1)(*args)
        return r

    def fa2(*args):
        r = tc.backend.vmap(fa1, vectorized_argnums=0)(*args)
        return r

    fa2jit = tc.backend.jit(fa2)

    ya = fa2(tc.backend.ones([3, 4]), tc.backend.ones([7, 4]))
    yajit = fa2jit(tc.backend.ones([3, 4]), tc.backend.ones([7, 4]))

    def fb1(*args):
        r = tc.backend.vmap(f, vectorized_argnums=0)(*args)
        return r

    def fb2(*args):
        r = tc.backend.vmap(fb1, vectorized_argnums=1)(*args)
        return r

    fb2jit = tc.backend.jit(fb2)

    yb = fb2(tc.backend.ones([3, 4]), tc.backend.ones([7, 4]))
    ybjit = fb2jit(tc.backend.ones([3, 4]), tc.backend.ones([7, 4]))

    np.testing.assert_allclose(ya, tc.backend.transpose(yb, [1, 0, 2]), atol=1e-5)
    np.testing.assert_allclose(ya, yajit, atol=1e-5)
    np.testing.assert_allclose(yajit, tc.backend.transpose(ybjit, [1, 0, 2]), atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_sort(backend):
    """Test sort method."""
    a = tc.backend.convert_to_tensor([3, 1, 4, 1, 5])
    result = tc.backend.sort(a)
    expected = tc.backend.convert_to_tensor([1, 1, 3, 4, 5])
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_all(backend):
    """Test all method."""
    # Test all True
    a = tc.backend.convert_to_tensor([True, True, True])
    result = tc.backend.all(a)
    assert tc.backend.numpy(result).item() is True

    # Test with False
    b = tc.backend.convert_to_tensor([True, False, True])
    result = tc.backend.all(b)
    assert tc.backend.numpy(result).item() is False


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_meshgrid(backend):
    """Test meshgrid method."""
    x = tc.backend.convert_to_tensor([1, 2])
    y = tc.backend.convert_to_tensor([3, 4])
    xx, yy = tc.backend.meshgrid(x, y, indexing="ij")

    expected_xx = tc.backend.convert_to_tensor([[1, 1], [2, 2]])
    expected_yy = tc.backend.convert_to_tensor([[3, 4], [3, 4]])

    np.testing.assert_allclose(xx, expected_xx)
    np.testing.assert_allclose(yy, expected_yy)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_expand_dims(backend):
    """Test expand_dims method."""
    a = tc.backend.convert_to_tensor([[1, 2], [3, 4]])
    result = tc.backend.expand_dims(a, axis=0)
    assert result.shape == (1, 2, 2)

    result = tc.backend.expand_dims(a, axis=1)
    assert result.shape == (2, 1, 2)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_where(backend):
    """Test where method."""
    condition = tc.backend.convert_to_tensor([True, False, True])
    x = tc.backend.convert_to_tensor([1, 2, 3])
    y = tc.backend.convert_to_tensor([4, 5, 6])
    result = tc.backend.where(condition, x, y)
    expected = tc.backend.convert_to_tensor([1, 5, 3])
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_floor_divide_various_cases(backend):
    r"""
    Single test covering:
      - basic positive integers
      - negative dividends/divisors
      - broadcasting
      - floating inputs (matches floor semantics)
    Ensures both operands are converted to the active backend's native tensor/array
    to avoid type errors in Torch/JAX.
    """

    def to_backend(z):
        return tc.backend.convert_to_tensor(z)

    out = tc.backend.floor_divide(to_backend([7, 8, 9]), to_backend(2))
    np.testing.assert_array_equal(np.array(out), np.array([3, 4, 4]))

    out = tc.backend.floor_divide(to_backend([-3, -4]), to_backend(2))
    np.testing.assert_array_equal(np.array(out), np.array([-2, -2]))

    out = tc.backend.floor_divide(to_backend([3, 4]), to_backend(-2))
    np.testing.assert_array_equal(np.array(out), np.array([-2, -2]))

    out = tc.backend.floor_divide(to_backend([-3, -4]), to_backend(-2))
    np.testing.assert_array_equal(np.array(out), np.array([1, 2]))

    x = to_backend([[10, 20], [30, 40]])
    y = to_backend([3, 5])
    expected = np.array([[10, 20], [30, 40]]) // np.array([3, 5])
    out = tc.backend.floor_divide(x, y)
    np.testing.assert_array_equal(np.array(out), expected)

    xf = to_backend([7.9, 8.1, -3.5])
    yf = to_backend([2.0, 2.0, 2.0])
    expectedf = np.floor_divide(np.array([7.9, 8.1, -3.5]), np.array([2.0, 2.0, 2.0]))
    out = tc.backend.floor_divide(xf, yf)
    np.testing.assert_array_equal(np.array(out), expectedf)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_scatter(backend):
    # 1. Backward compatibility: 2D indices, scalar updates
    operand = tc.backend.zeros([3, 3], dtype="float32")
    indices = tc.backend.convert_to_tensor([[0, 0], [1, 1], [2, 2]], dtype="int32")
    updates = tc.backend.convert_to_tensor([1.0, 2.0, 3.0], dtype="float32")
    res = tc.backend.scatter(operand, indices, updates)
    np.testing.assert_allclose(tc.backend.numpy(res), np.diag([1, 2, 3]))

    # 2. N-D indexing: batch dimensions in indices
    operand = tc.backend.zeros([4, 4], dtype="float32")
    indices = tc.backend.convert_to_tensor(
        [[[0, 0], [1, 1]], [[2, 2], [3, 3]]], dtype="int32"
    )
    updates = tc.backend.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    res = tc.backend.scatter(operand, indices, updates)
    np.testing.assert_allclose(tc.backend.numpy(res), np.diag([1, 2, 3, 4]))

    # 3. Sub-tensor updates: index_depth < rank
    operand = tc.backend.zeros([3, 2, 2], dtype="float32")
    indices = tc.backend.convert_to_tensor([[0], [2]], dtype="int32")
    updates = tc.backend.convert_to_tensor(
        [[[1, 1], [1, 1]], [[2, 2], [2, 2]]], dtype="float32"
    )
    res = tc.backend.scatter(operand, indices, updates)
    expected = np.zeros([3, 2, 2], dtype=np.float32)
    expected[0] = 1.0
    expected[2] = 2.0
    np.testing.assert_allclose(tc.backend.numpy(res), expected)

    # 4. Mode "add"
    operand = tc.backend.ones([3, 3], dtype="float32")
    indices = tc.backend.convert_to_tensor([[0, 0], [1, 1]], dtype="int32")
    updates = tc.backend.convert_to_tensor([2.0, 3.0], dtype="float32")
    res = tc.backend.scatter(operand, indices, updates, mode="add")
    expected = np.ones([3, 3], dtype=np.float32)
    expected[0, 0] += 2.0
    expected[1, 1] += 3.0
    np.testing.assert_allclose(tc.backend.numpy(res), expected)

    # 5. Mode "sub"
    operand = tc.backend.ones([3, 3], dtype="float32")
    indices = tc.backend.convert_to_tensor([[0, 0], [2, 2]], dtype="int32")
    updates = tc.backend.convert_to_tensor([0.5, 1.5], dtype="float32")
    res = tc.backend.scatter(operand, indices, updates, mode="sub")
    expected = np.ones([3, 3], dtype=np.float32)
    expected[0, 0] -= 0.5
    expected[2, 2] -= 1.5
    np.testing.assert_allclose(tc.backend.numpy(res), expected)

    # 6. Duplicated indices in "add" mode
    operand = tc.backend.zeros([3], dtype="float32")
    indices = tc.backend.convert_to_tensor([[0], [0], [1]], dtype="int32")
    updates = tc.backend.convert_to_tensor([1.0, 2.0, 4.0], dtype="float32")
    res = tc.backend.scatter(operand, indices, updates, mode="add")
    np.testing.assert_allclose(tc.backend.numpy(res), np.array([3.0, 4.0, 0.0]))

    # 7. Complex numbers
    operand = tc.backend.zeros([2, 2], dtype="complex64")
    indices = tc.backend.convert_to_tensor([[0, 1]], dtype="int32")
    updates = tc.backend.convert_to_tensor([1.0 + 2.0j], dtype="complex64")
    res = tc.backend.scatter(operand, indices, updates, mode="add")
    expected = np.zeros([2, 2], dtype=np.complex64)
    expected[0, 1] = 1.0 + 2.0j
    np.testing.assert_allclose(tc.backend.numpy(res), expected)


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("mode", ["update", "add", "sub"])
def test_scatter_torch_vmap(torchb, index_dtype, mode):
    K = tc.backend
    operand = K.ones([4], dtype="float32")
    indices = K.convert_to_tensor([[[0], [2]], [[1], [3]]], dtype=index_dtype)
    updates = K.convert_to_tensor([[0.5, 0.7], [-0.3, 0.2]], dtype="float32")
    scatter = K.vmap(
        lambda i, u: K.scatter(operand, i, u, mode=mode), vectorized_argnums=(0, 1)
    )
    result = scatter(indices, updates)
    if mode == "update":
        expected = [[0.5, 1.0, 0.7, 1.0], [1.0, -0.3, 1.0, 0.2]]
    elif mode == "add":
        expected = [[1.5, 1.0, 1.7, 1.0], [1.0, 0.7, 1.0, 1.2]]
    else:
        expected = [[0.5, 1.0, 0.3, 1.0], [1.0, 1.3, 1.0, 0.8]]
    np.testing.assert_allclose(K.numpy(result), expected, atol=1e-7)
    np.testing.assert_array_equal(K.numpy(operand), np.ones(4))
    gradient = K.grad(lambda u: K.sum(scatter(indices, u)))(updates)
    np.testing.assert_allclose(
        K.numpy(gradient), np.full((2, 2), -1.0 if mode == "sub" else 1.0)
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_methods_3(backend):
    # repeat
    a = tc.backend.convert_to_tensor([1, 2, 3])
    res = tc.backend.repeat(a, 2)
    np.testing.assert_allclose(tc.backend.numpy(res), [1, 1, 2, 2, 3, 3])

    # popc
    a = tc.backend.convert_to_tensor([1, 3, 7, 15], dtype="int32")
    res = tc.backend.popc(a)
    np.testing.assert_allclose(tc.backend.numpy(res), [1, 2, 3, 4])

    # top_k
    a = tc.backend.convert_to_tensor([1.0, 5.0, 2.0, 4.0, 3.0])
    val, idx = tc.backend.top_k(a, 3)
    np.testing.assert_allclose(tc.backend.numpy(val), [5.0, 4.0, 3.0])
    np.testing.assert_allclose(tc.backend.numpy(idx), [1, 3, 4])

    # lexsort
    keys = (
        tc.backend.convert_to_tensor([1, 2, 1, 2]),
        tc.backend.convert_to_tensor([2, 2, 1, 1]),
    )
    res = tc.backend.lexsort(keys)
    # lexsort sorts by the last key first, then the second to last...
    # pairs (first key is last arg in np.lexsort): (2,1), (2,2), (1,1), (1,2)
    # sorted order of pairs: (1,1), (1,2), (2,1), (2,2)
    # indices: 2, 3, 0, 1
    np.testing.assert_allclose(tc.backend.numpy(res), [2, 3, 0, 1])


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_random_dtype_highp(backend, highp):
    # default dtype=None behavior
    g = tc.backend.get_random_state(42)
    r1 = tc.backend.stateful_randn(g)
    assert tc.backend.dtype(r1) == "float64"  # complex128 corresponds to float64 real

    r2 = tc.backend.stateful_randu(g)
    assert tc.backend.dtype(r2) == "float64"

    r3 = tc.backend.implicit_randn()
    assert tc.backend.dtype(r3) == "float64"

    r4 = tc.backend.implicit_randu()
    assert tc.backend.dtype(r4) == "float64"

    # explicitly specified behaviour
    r5 = tc.backend.stateful_randn(g, dtype="32")
    assert tc.backend.dtype(r5) == "float32"

    r6 = tc.backend.implicit_randn(dtype="float32")
    assert tc.backend.dtype(r6) == "float32"


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_random_dtype_lowp(backend):
    g = tc.backend.get_random_state(42)
    r7 = tc.backend.stateful_randn(g)
    assert tc.backend.dtype(r7) == "float32"


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_backend_real_imag(backend):
    # real part of a complex tensor
    c = np.array([1.0 + 2.0j, 3.0 - 4.0j], dtype=dtype)
    ct = tc.gates.array_to_tensor(c)
    np.testing.assert_allclose(
        tc.backend.numpy(tc.backend.real(ct)), np.real(c), atol=1e-6
    )
    # imag of a complex tensor is the imaginary part
    np.testing.assert_allclose(
        tc.backend.numpy(tc.backend.imag(ct)), np.imag(c), atol=1e-6
    )

    r = np.array([1.0, -2.0, 3.5], dtype=np.float32)
    rt = tc.backend.cast(tc.gates.array_to_tensor(r), "float32")
    np.testing.assert_allclose(tc.backend.numpy(tc.backend.real(rt)), r, atol=1e-6)
    np.testing.assert_allclose(
        tc.backend.numpy(tc.backend.imag(rt)), np.zeros_like(r), atol=1e-6
    )


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb"), lf("torchb")])
def test_sqrtmh_psd_values(backend, highp):
    rng = np.random.default_rng(12)
    factors = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    unitary, _ = np.linalg.qr(factors)
    spectrum = np.array([0.0, 0.0, 1.0, 4.0])
    adjoint = unitary.conj().swapaxes(-1, -2)
    matrix = (unitary * spectrum) @ adjoint
    reference = (unitary * np.sqrt(spectrum)) @ adjoint
    value = tc.array_to_tensor(matrix, dtype="complex128")
    root = tc.backend.sqrtmh

    for evaluate in (root, tc.backend.jit(root)):
        np.testing.assert_allclose(
            tc.backend.numpy(evaluate(value)), reference, atol=5e-8, rtol=0
        )


@pytest.mark.parametrize("backend", [lf("jaxb"), lf("tfb"), lf("torchb")])
def test_sqrtmh_fixed_rank_gradient(backend, highp):
    K = tc.backend
    observable = tc.array_to_tensor(np.diag([1.0, 0.0, 0.0]))

    def loss(theta):
        amplitudes = K.stack([K.cos(theta), K.sin(theta), theta * 0])
        rho = K.reshape(amplitudes, (3, 1)) @ K.reshape(amplitudes, (1, 3))
        return K.real(K.trace(K.sqrtmh(K.cast(rho, tc.dtypestr)) @ observable))

    theta = K.convert_to_tensor(np.array(0.3))
    derivative = K.grad(loss)
    for evaluate in (derivative, K.jit(derivative)):
        np.testing.assert_allclose(K.numpy(evaluate(theta)), -np.sin(0.6), atol=1e-7)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_gather(backend):
    data = (1 + 1j) * np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    operand = tc.backend.convert_to_tensor(data)
    for axis, index in [(1, [[2, 0], [2, 1]]), (-1, 2), (0, np.empty((2, 0)))]:
        indices = tc.backend.convert_to_tensor(np.asarray(index, dtype=np.int32))

        select = partial(tc.backend.gather, axis=axis)

        expected = np.take(data, np.asarray(index, dtype=np.int32), axis=axis)
        for fn in (select, tc.backend.jit(select)):
            result = fn(operand, indices)
            assert result.shape == expected.shape
            assert result.dtype == operand.dtype
            assert tc.backend.device(result) == tc.backend.device(operand)
            np.testing.assert_allclose(tc.backend.numpy(result), expected)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb"), lf("torchb")])
def test_gather_vmap_grad(backend):
    K = tc.backend
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    operand = K.convert_to_tensor(data)
    for axis in (0, 1):
        last = data.shape[axis] - 1
        indices = K.convert_to_tensor(np.array([last, 0, last], dtype=np.int32))

        def loss(x, i, axis=axis):
            return K.sum(K.gather(x, i, axis=axis))

        weights = np.zeros(data.shape[axis])
        weights[0], weights[-1] = 1, 2
        shape = [1, 1, 1]
        shape[axis] = len(weights)
        expected = np.broadcast_to(weights.reshape(shape), data.shape)
        for differentiate in (K.grad, K.value_and_grad):
            derivative = differentiate(loss)
            for evaluate in (derivative, K.jit(derivative)):
                gradient = evaluate(operand, indices)
                if isinstance(gradient, tuple):
                    gradient = gradient[1]
                np.testing.assert_allclose(K.numpy(gradient), expected)
        vvag = K.vvag(loss, argnums=0, vectorized_argnums=1)
        for evaluate in (vvag, K.jit(vvag)):
            _, gradient = evaluate(operand, K.stack([indices, indices]))
            np.testing.assert_allclose(K.numpy(gradient), 2 * expected)

    def select(x, i):
        return tc.backend.gather(x, i, axis=0)

    paired = tc.backend.vmap(select, vectorized_argnums=(0, 1))
    result = tc.backend.jit(paired)(operand, indices[:2])
    np.testing.assert_allclose(tc.backend.numpy(result), data[[0, 1], [2, 0]])


def test_register_backend(npb):
    class _CustomBackend(tc.backends.backend_factory.NumpyBackend):
        def __init__(self):
            super().__init__()
            self.name = "custom_ext"

    dummy_cls = type("DummyTensor", (), {"__module__": "dummy_ext_pkg.tensor"})
    dummy = dummy_cls()
    tc_factory = tc.backends.backend_factory
    tn_factory = tn.backends.backend_factory
    mod2bk = tc.interfaces.tensortrans.module2backend

    try:
        returned = tc.backends.register_backend(
            "Custom_Ext",
            _CustomBackend,
            tensor_modules=("dummy_ext_pkg", "dummy_ext_core"),
        )
        assert returned is _CustomBackend

        first = tc.get_backend("Custom_Ext")
        first_tn = tn_factory.get_backend("custom_ext")
        assert isinstance(first, _CustomBackend)
        assert isinstance(first_tn, _CustomBackend)
        assert tc.interfaces.which_backend(dummy, return_backend=False) == "custom_ext"
        assert tc.interfaces.which_backend(dummy) is first

        tc.backends.register_backend(
            "custom_ext", _CustomBackend, tensor_modules="dummy_ext_pkg"
        )
        assert tc.get_backend("custom_ext") is first
        assert tn_factory.get_backend("custom_ext") is first_tn

        original_tc = tc.backend
        original_tn = tn.backend_contextmanager.get_default_backend()
        with tc.runtime_backend("Custom_Ext") as K:
            assert K is first
            assert tn.backend_contextmanager.get_default_backend() == "custom_ext"
            c = tc.Circuit(1)
            c.h(0)
            np.testing.assert_allclose(c.state(), np.array([1.0, 1.0]) / np.sqrt(2.0))
        assert tc.backend is original_tc
        assert tn.backend_contextmanager.get_default_backend() == original_tn

        with pytest.raises(RuntimeError, match="failed circuit"):
            with tc.runtime_backend("Custom_Ext"):
                raise RuntimeError("failed circuit")
        assert tc.backend is original_tc
        assert tn.backend_contextmanager.get_default_backend() == original_tn

        with tn.DefaultBackend(original_tn):
            with pytest.raises(AssertionError, match="default backend"):
                with tc.runtime_backend("Custom_Ext"):
                    pytest.fail(
                        "backend was activated inside the TensorNetwork context"
                    )
            assert tc.backend is original_tc
            assert tn.backend_contextmanager.get_default_backend() == original_tn
    finally:
        tc_factory._BACKENDS.pop("custom_ext", None)
        tc_factory._INSTANTIATED_BACKENDS.pop("custom_ext", None)
        tc_factory._REGISTRATIONS.pop("custom_ext", None)
        tn_factory._BACKENDS.pop("custom_ext", None)
        tn_factory._INSTANTIATED_BACKENDS.pop("custom_ext", None)
        mod2bk.pop("dummy_ext_pkg", None)
        mod2bk.pop("dummy_ext_core", None)


def test_register_backend_conflicts_and_overwrite(npb):
    class _BackendA(tc.backends.backend_factory.NumpyBackend):
        def __init__(self):
            super().__init__()
            self.name = "custom_conflict"

    class _BackendB(tc.backends.backend_factory.NumpyBackend):
        def __init__(self):
            super().__init__()
            self.name = "custom_conflict"

    tc_factory = tc.backends.backend_factory
    tn_factory = tn.backends.backend_factory
    mod2bk = tc.interfaces.tensortrans.module2backend

    try:
        with pytest.raises(ValueError):
            tc.backends.register_backend("  ", _BackendA)
        with pytest.raises(TypeError):
            tc.backends.register_backend("custom_conflict", object())
        with pytest.raises(ValueError):
            tc.backends.register_backend(
                "custom_conflict", _BackendA, tensor_modules=""
            )

        with pytest.raises(ValueError, match="Tensor module"):
            tc.backends.register_backend(
                "custom_conflict", _BackendA, tensor_modules="numpy"
            )
        assert "custom_conflict" not in tc_factory._BACKENDS
        assert "custom_conflict" not in tn_factory._BACKENDS
        assert mod2bk["numpy"] == "numpy"

        tc.backends.register_backend(
            "custom_conflict", _BackendA, tensor_modules="dummy_conflict_mod"
        )
        inst_a = tc.get_backend("custom_conflict")
        tn_inst_a = tn_factory.get_backend("custom_conflict")

        with pytest.raises(ValueError, match="already registered"):
            tc.backends.register_backend(
                "custom_conflict",
                _BackendB,
                tensor_modules="dummy_conflict_other",
            )
        assert tc.get_backend("custom_conflict") is inst_a
        assert "dummy_conflict_other" not in mod2bk

        with pytest.raises(TypeError):
            tc.backends.register_backend(
                "custom_conflict",
                _BackendB,
                tensor_modules=("dummy_conflict_other", ["unhashable"]),
                overwrite=True,
            )
        assert tc.get_backend("custom_conflict") is inst_a
        assert tn_factory.get_backend("custom_conflict") is tn_inst_a
        assert "dummy_conflict_other" not in mod2bk

        tc.backends.register_backend(
            "custom_conflict",
            _BackendB,
            tensor_modules="dummy_conflict_mod",
            overwrite=True,
        )
        inst_b = tc.get_backend("custom_conflict")
        tn_inst_b = tn_factory.get_backend("custom_conflict")
        assert isinstance(inst_b, _BackendB)
        assert inst_b is not inst_a
        assert isinstance(tn_inst_b, _BackendB)
        assert tn_inst_b is not tn_inst_a
    finally:
        tc_factory._BACKENDS.pop("custom_conflict", None)
        tc_factory._INSTANTIATED_BACKENDS.pop("custom_conflict", None)
        tc_factory._REGISTRATIONS.pop("custom_conflict", None)
        tn_factory._BACKENDS.pop("custom_conflict", None)
        tn_factory._INSTANTIATED_BACKENDS.pop("custom_conflict", None)
        mod2bk.pop("dummy_conflict_mod", None)
        mod2bk.pop("dummy_conflict_other", None)


@pytest.fixture
def backend_under_test():
    name = "registration_edge"
    yield name
    for factory in (tc.backends.backend_factory, tn.backends.backend_factory):
        factory._BACKENDS.pop(name, None)
        factory._INSTANTIATED_BACKENDS.pop(name, None)
    tc.backends.backend_factory._REGISTRATIONS.pop(name, None)


@pytest.mark.parametrize(
    "backend_cls,error",
    [(tc.backends.backend_factory.NumpyBackend, ValueError), (object, TypeError)],
    ids=["wrong-name", "wrong-type"],
)
def test_register_backend_rejects_invalid_instance(
    npb, backend_under_test, backend_cls, error
):
    name = backend_under_test
    tc_factory = tc.backends.backend_factory
    tn_factory = tn.backends.backend_factory
    tc.backends.register_backend(name, backend_cls)
    original_tc = tc.backend
    original_tn = tn.backend_contextmanager.get_default_backend()

    with pytest.raises(error):
        with tc.runtime_backend(name):
            pytest.fail("mismatched backend was activated")
    with pytest.raises(error):
        tn_factory.get_backend(name)

    assert name not in tc_factory._INSTANTIATED_BACKENDS
    assert name not in tn_factory._INSTANTIATED_BACKENDS
    assert tc.backend is original_tc
    assert tn.backend_contextmanager.get_default_backend() == original_tn


@pytest.mark.parametrize(
    "factory",
    [tc.backends.backend_factory, tn.backends.backend_factory],
    ids=["tensorcircuit", "tensornetwork"],
)
def test_register_backend_overwrite_while_constructing(factory, backend_under_test):
    name = backend_under_test
    constructing = Event()
    finish_construction = Event()

    class _OldBackend(tc.backends.backend_factory.NumpyBackend):
        def __init__(self):
            super().__init__()
            self.name = name
            constructing.set()
            assert finish_construction.wait(timeout=15), "factory was not released"

    class _NewBackend(tc.backends.backend_factory.NumpyBackend):
        def __init__(self):
            super().__init__()
            self.name = name

    tc.backends.register_backend(name, _OldBackend)
    with ThreadPoolExecutor(max_workers=2) as executor:
        lookup = executor.submit(factory.get_backend, name)
        try:
            assert constructing.wait(timeout=10), "lookup never reached the factory"
            executor.submit(
                tc.backends.register_backend, name, _NewBackend, overwrite=True
            ).result(timeout=10)
        finally:
            finish_construction.set()
        lookup.result(timeout=10)

    current = factory.get_backend(name)
    assert isinstance(current, _NewBackend)
    assert factory.get_backend(name) is current
