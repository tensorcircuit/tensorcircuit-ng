"""
Backend register
"""

from typing import Any, Callable, Dict, Iterable, Optional, Text, Tuple, Union

import tensornetwork as tn

try:  # old version tn compatiblity
    from tensornetwork.backends import base_backend

    tnbackend = base_backend.BaseBackend

except ImportError:
    from tensornetwork.backends import abstract_backend

    tnbackend = abstract_backend.AbstractBackend

from .numpy_backend import NumpyBackend
from .jax_backend import JaxBackend
from .tensorflow_backend import TensorFlowBackend
from .pytorch_backend import PyTorchBackend
from .cupy_backend import CuPyBackend

bk = Any  # tnbackend

_BACKENDS: Dict[str, Callable[[], bk]] = {
    "numpy": NumpyBackend,
    "jax": JaxBackend,
    "tensorflow": TensorFlowBackend,
    "pytorch": PyTorchBackend,  # no intention to fully maintain this one
    "cupy": CuPyBackend,  # no intention to fully maintain this one
}

tn.backends.backend_factory._BACKENDS["cupy"] = CuPyBackend

_INSTANTIATED_BACKENDS: Dict[str, bk] = dict()

_MODULE2BACKEND: Dict[str, str] = {
    "tensorflow": "tensorflow",
    "numpy": "numpy",
    "jaxlib": "jax",
    "torch": "pytorch",
    "jax": "jax",
}


def _normalize_backend_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("Backend name must be a string")
    name = name.strip().lower()
    if not name:
        raise ValueError("Backend name must be a non-empty string")
    return name


def register_backend(
    name: str,
    backend_cls: Callable[[], bk],
    *,
    tensor_modules: Optional[Union[str, Iterable[str]]] = None,
) -> Callable[[], bk]:
    """
    Register an external backend class or factory with TensorCircuit and TensorNetwork.

    After registration, ``name`` can be passed to :py:func:`get_backend` and
    :py:func:`tensorcircuit.set_backend`. Calling ``register_backend`` again with the
    same ``name``, ``backend_cls``, and compatible ``tensor_modules`` is idempotent.

    :param name: Backend name (case-insensitive, stored in lowercase).
    :type name: str
    :param backend_cls: Backend class or zero-argument factory returning a backend
        instance implementing the TensorCircuit/TensorNetwork backend interface.
        The instance's ``.name`` must equal the registration name after stripping
        surrounding whitespace and converting it to lowercase.
    :type backend_cls: Callable[[], bk]
    :param tensor_modules: Optional top-level Python module name or iterable of
        module names (matching ``type(tensor).__module__.split(".")[0]``) mapped to
        ``name`` in :py:data:`tensorcircuit.interfaces.tensortrans.module2backend` so
        :py:func:`tensorcircuit.interfaces.which_backend` recognizes tensors from this
        backend, defaults to None.
    :type tensor_modules: Optional[Union[str, Iterable[str]]], optional
    :raises ValueError: If ``name`` is empty, a tensor module name is invalid, or if a
        conflicting backend or tensor-module registration already exists.
    :raises TypeError: If ``name`` or a tensor module name is not a string, or
        ``backend_cls`` is not callable.
    :return: The registered ``backend_cls``.
    :rtype: Callable[[], bk]
    """
    normalized_name = _normalize_backend_name(name)
    if not callable(backend_cls):
        raise TypeError("backend_cls must be a callable backend class or factory")

    modules: Tuple[str, ...]
    if tensor_modules is None:
        modules = ()
    elif isinstance(tensor_modules, str):
        modules = (tensor_modules,)
    else:
        modules = tuple(tensor_modules)

    for mod in modules:
        if not isinstance(mod, str):
            raise TypeError("Tensor module names must be strings")
        if not mod.isidentifier():
            raise ValueError("Tensor module names must be top-level module names")

    tn_backends = tn.backends.backend_factory._BACKENDS

    if normalized_name in _BACKENDS and _BACKENDS[normalized_name] is not backend_cls:
        raise ValueError(f"Backend '{normalized_name}' is already registered")
    if (
        normalized_name in tn_backends
        and tn_backends[normalized_name] is not backend_cls
    ):
        raise ValueError(
            f"Backend '{normalized_name}' is already registered in tensornetwork"
        )
    for mod in modules:
        existing = _MODULE2BACKEND.get(mod)
        if existing is not None and existing != normalized_name:
            raise ValueError(
                f"Tensor module '{mod}' is already registered for backend '{existing}'"
            )

    _BACKENDS[normalized_name] = backend_cls
    tn_backends[normalized_name] = backend_cls
    for mod in modules:
        _MODULE2BACKEND[mod] = normalized_name

    return backend_cls


def get_backend(backend: Union[Text, bk]) -> bk:
    """
    Get the `tc.backend` object.

    :param backend: "numpy", "tensorflow", "jax", "pytorch"
    :type backend: Union[Text, tnbackend]
    :raises ValueError: Backend doesn't exist for `backend` argument.
    :return: The `tc.backend` object that with all registered universal functions.
    :rtype: backend object
    """
    if isinstance(backend, tnbackend):
        return backend
    backend = _normalize_backend_name(backend)
    if backend not in _BACKENDS:
        raise ValueError("Backend '{}' does not exist".format(backend))
    if backend in _INSTANTIATED_BACKENDS:
        return _INSTANTIATED_BACKENDS[backend]
    _INSTANTIATED_BACKENDS[backend] = _BACKENDS[backend]()

    return _INSTANTIATED_BACKENDS[backend]
