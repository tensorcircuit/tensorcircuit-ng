"""
Interface wraps quantum function as a torch function
"""

from typing import Any, Callable, Dict, List, Sequence, Tuple
from functools import lru_cache, partial

from ..cons import backend
from ..backends import get_backend
from .tensortrans import general_args_to_backend

Tensor = Any


def _torch_function(fun: Callable[..., Any], jit: bool, enable_dlpack: bool) -> Any:
    """
    Build the ``torch.autograd.Function`` that evaluates ``fun`` on the source backend.

    The derivative and batching rules never hand torch tensors to the source backend.
    They apply another Function of the same kind, built for the vjp, jvp or vmap of
    ``fun``, so that ``torch.func`` has unwrapped all its tensors before any
    ``forward`` runs, and derivatives of any order stay on the source backend.

    :param fun: function on the source backend with positional tensor arguments and a
        pytree output
    :type fun: Callable[..., Any]
    :param jit: whether to jit ``fun`` and the functions derived from it
    :type jit: bool
    :param enable_dlpack: whether transform tensor backend via dlpack
    :type enable_dlpack: bool
    :return: Function subclass whose ``apply(*x)`` returns the output leaves followed by
        the output structure, which is a non-tensor output that torch passes through
    :rtype: Any
    """
    import torch

    # derived functions wrap the bare ``fun``: tensorflow cannot vmap a nested jit
    evaluate = backend.jit(fun) if jit is True else fun

    build = partial(_torch_function, jit=jit, enable_dlpack=enable_dlpack)

    def differentiable(xs: Sequence[Any]) -> Tuple[int, ...]:
        return tuple(
            i
            for i, x in enumerate(xs)
            if isinstance(x, torch.Tensor) and (x.is_floating_point() or x.is_complex())
        )

    def restrict(
        x: Sequence[Tensor], argnums: Tuple[int, ...], outnums: Tuple[int, ...]
    ) -> Callable[..., Tuple[Tensor, ...]]:
        def restricted(*dx: Tensor) -> Tuple[Tensor, ...]:
            args = list(x)
            for i, dxi in zip(argnums, dx):
                args[i] = dxi
            leaves, _ = backend.tree_flatten(fun(*args))
            return tuple(leaves[i] for i in outnums)

        return restricted

    @lru_cache(maxsize=None)
    def vjp_function(n: int, argnums: Tuple[int, ...], outnums: Tuple[int, ...]) -> Any:
        def vjp_fun(*args: Tensor) -> Tuple[Tensor, ...]:
            x, v = args[:n], args[n:]
            # torch cotangents are the complex conjugate of the ones in jax
            if backend.name == "jax":
                v = backend.tree_map(backend.conj, v)
            f = restrict(x, argnums, outnums)
            _, g = backend.vjp(f, tuple(x[i] for i in argnums), v)
            if backend.name == "jax":
                g = backend.tree_map(backend.conj, g)
            return tuple(g)

        return build(vjp_fun)

    @lru_cache(maxsize=None)
    def jvp_function(n: int, argnums: Tuple[int, ...], outnums: Tuple[int, ...]) -> Any:
        def jvp_fun(*args: Tensor) -> Tuple[Tensor, ...]:
            x, v = args[:n], args[n:]
            f = restrict(x, argnums, outnums)
            _, dy = backend.jvp(f, tuple(x[i] for i in argnums), v)
            return tuple(dy)

        return build(jvp_fun)

    @lru_cache(maxsize=None)
    def vmap_function(argnums: Tuple[int, ...]) -> Any:
        def vmap_fun(*args: Tensor) -> Any:
            return backend.vmap(fun, vectorized_argnums=argnums)(*args)

        return build(vmap_fun)

    class Fun(torch.autograd.Function):  # type: ignore
        @staticmethod
        def forward(*x: Any) -> Any:  # type: ignore
            device = next(xi.device for xi in x if xi is not None)
            x = backend.tree_map(lambda xi: xi.detach().resolve_conj().resolve_neg(), x)
            y = evaluate(*general_args_to_backend(x, enable_dlpack=enable_dlpack))
            leaves, treedef = backend.tree_flatten(y)
            leaves = general_args_to_backend(
                leaves, target_backend="pytorch", enable_dlpack=enable_dlpack
            )
            return (*[yi.to(device=device) for yi in leaves], treedef)

        @staticmethod
        def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
            ctx.save_for_backward(*inputs)
            ctx.save_for_forward(*inputs)
            ctx.outnums = differentiable(output)
            ctx.noutputs = len(output)

        @staticmethod
        def backward(ctx: Any, *v: Any) -> Any:
            x = ctx.saved_tensors
            argnums = tuple(i for i, need in enumerate(ctx.needs_input_grad) if need)
            f = vjp_function(len(x), argnums, ctx.outnums)
            g = f.apply(*x, *[v[i] for i in ctx.outnums])
            r = [None] * len(x)
            for i, gi in zip(argnums, g):
                r[i] = gi.to(dtype=x[i].dtype)
            return tuple(r)

        @staticmethod
        def jvp(ctx: Any, *v: Any) -> Any:
            x = ctx.saved_tensors
            argnums = differentiable(v)
            f = jvp_function(len(x), argnums, ctx.outnums)
            dy = f.apply(*x, *[v[i] for i in argnums])
            r = [None] * ctx.noutputs
            for i, dyi in zip(ctx.outnums, dy):
                r[i] = dyi
            return tuple(r)

        @staticmethod
        def vmap(info: Any, in_dims: Any, *x: Any) -> Any:  # type: ignore
            argnums = tuple(i for i, d in enumerate(in_dims) if d is not None)
            x = tuple(
                xi if d is None else xi.movedim(d, 0) for xi, d in zip(x, in_dims)
            )
            return vmap_function(argnums).apply(*x), 0

    return Fun


def torch_interface(
    fun: Callable[..., Any], jit: bool = False, enable_dlpack: bool = False
) -> Callable[..., Any]:
    """
    Wrap a quantum function on different ML backend with a pytorch interface.

    Complex gradients follow PyTorch's conjugate Wirtinger convention,
    including when the wrapped function uses JAX.

    The wrapped function supports higher-order derivatives, in both the classic
    ``torch.autograd`` style (``create_graph=True``) and with ``torch.func`` transforms
    such as ``grad``, ``vmap``, ``jacrev``, ``jacfwd`` and ``hessian``. The derivatives
    and the batched evaluation run on the backend of the quantum function. PyTorch 2.0
    or above is required, and 2.4 or above for forward mode (``jvp``, ``jacfwd`` and
    ``hessian``). Under ``torch.func.vmap`` every output carries the batch axis, so
    ``out_dims=None`` is not supported. Tools that trace torch operations, such as
    ``torch.func.linearize``, cannot see through the other backend: they record its
    results as constants.

    :Example:

    .. code-block:: python

        import torch

        tc.set_backend("tensorflow")


        def f(params):
            c = tc.Circuit(1)
            c.rx(0, theta=params[0])
            c.ry(0, theta=params[1])
            return c.expectation([tc.gates.z(), [0]])


        f_torch = tc.interfaces.torch_interface(f, jit=True)

        a = torch.ones([2], requires_grad=True)
        b = f_torch(a)
        c = b ** 2
        c.backward()

        print(a.grad)

    :param fun: The quantum function with tensor in and tensor out, where the arguments
        and the output can also be pytrees whose leaves are all tensors
    :type fun: Callable[..., Any]
    :param jit: whether to jit ``fun``, defaults to False
    :type jit: bool, optional
    :param enable_dlpack: whether transform tensor backend via dlpack, defaults to False
    :type enable_dlpack: bool, optional
    :return: The same quantum function but now with torch tensor in and torch tensor out
        while AD is also supported
    :rtype: Callable[..., Any]
    """
    import torch

    # matched by equality: a TreeSpec may be unhashable, and different ones can share a repr
    functions: List[Tuple[Any, Any]] = []

    def wrapper(*args: Any) -> Any:
        leaves: Sequence[Any] = args
        structure: Any = len(args)
        f = fun
        if not all(isinstance(a, torch.Tensor) for a in args):
            leaves, structure = get_backend("pytorch").tree_flatten(args)

            def flat_fun(*x: Any) -> Any:
                return fun(*get_backend("pytorch").tree_unflatten(structure, x))

            f = flat_fun

        function = next((g for s, g in functions if s == structure), None)
        if function is None:
            function = _torch_function(f, jit, enable_dlpack)
            functions.append((structure, function))
        *y, treedef = function.apply(*leaves)
        return backend.tree_unflatten(treedef, y)

    # currently, memory transparent dlpack in these ML framework has broken support on complex dtypes
    return wrapper


pytorch_interface = torch_interface


def torch_interface_kws(
    f: Callable[..., Any], jit: bool = True, enable_dlpack: bool = False
) -> Callable[..., Any]:
    """
    similar to py:meth:`tensorcircuit.interfaces.torch.torch_interface`,
    but now the interface support static arguments for function ``f``,
    which is not a tensor and can be used with keyword arguments

    :Example:

    .. code-block:: python

        tc.set_backend("tensorflow")

        def f(tensor, integer):
            r = 0.
            for i in range(integer):
                r += tensor
            return r

        fnew = tc.interfaces.torch_interface_kws(f)

        print(fnew(torch.ones([2]), integer=3))
        print(fnew(torch.ones([2]), integer=4))

    :param f: the function to wrap, which may take static non-tensor
        keyword arguments that are cached per kwarg-tuple key
    :type f: Callable[..., Any]
    :param jit: whether to JIT compile the wrapped function, defaults to True
    :type jit: bool, optional
    :param enable_dlpack: whether to use DLPack for tensor transfer between
        backends, avoiding copies when layouts are compatible; defaults to False
    :type enable_dlpack: bool, optional
    :return: a wrapper that dispatches to a cached ``torch_interface`` instance
        keyed by the keyword-argument tuple
    :rtype: Callable[..., Any]
    """
    cache_dict: Dict[Tuple[Any, ...], Callable[..., Any]] = {}

    def wrapper(*args: Any, **kws: Any) -> Any:
        key = tuple([(k, v) for k, v in kws.items()])
        if key not in cache_dict:
            fnew = torch_interface(
                partial(f, **kws), jit=jit, enable_dlpack=enable_dlpack
            )
            cache_dict[key] = fnew
        return cache_dict[key](*args)

    return wrapper
