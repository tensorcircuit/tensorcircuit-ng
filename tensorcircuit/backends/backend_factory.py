"""
Backend register
"""

from dataclasses import dataclass
from threading import RLock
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


@dataclass(frozen=True)
class _Registration:
    factory: Callable[[], bk]


_TN_FACTORY = tn.backends.backend_factory
_BACKENDS: Dict[str, Callable[[], bk]] = {
    "numpy": NumpyBackend,
    "jax": JaxBackend,
    "tensorflow": TensorFlowBackend,
    "pytorch": PyTorchBackend,  # no intention to fully maintain this one
    "cupy": CuPyBackend,  # no intention to fully maintain this one
}

_TN_FACTORY._BACKENDS["cupy"] = CuPyBackend

_INSTANTIATED_BACKENDS: Dict[str, bk] = dict()
_REGISTRY_LOCK = RLock()
_REGISTRATIONS: Dict[str, _Registration] = {}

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


def _validate_backend(name: str, instance: bk) -> None:
    if not isinstance(instance, tnbackend):
        raise TypeError(f"Backend '{name}' must be a TensorNetwork backend")
    if instance.name != name:
        raise ValueError(
            f"Backend '{name}' factory returned an instance named '{instance.name}'"
        )


def register_backend(
    name: str,
    backend_cls: Callable[[], bk],
    *,
    tensor_modules: Optional[Union[str, Iterable[str]]] = None,
    overwrite: bool = False,
) -> Callable[[], bk]:
    """
    Register an external backend class or factory with TensorCircuit and TensorNetwork.

    After registration, ``name`` can be passed to :py:func:`get_backend` and
    :py:func:`tensorcircuit.set_backend`. Calling ``register_backend`` again with the
    same ``name``, ``backend_cls``, and compatible ``tensor_modules`` is idempotent
    and preserves any cached backend instance.

    :param name: Backend name (case-insensitive, stored in lowercase).
    :type name: str
    :param backend_cls: Backend class or zero-argument factory returning a
        TensorNetwork backend instance implementing the TensorCircuit backend
        interface. The instance's ``name`` must equal the normalized registration
        name. New instances are checked before they enter either cache.
    :type backend_cls: Callable[[], bk]
    :param tensor_modules: Optional top-level Python module name or iterable of
        module names (matching ``type(tensor).__module__.split(".")[0]``) mapped to
        ``name`` in :py:data:`tensorcircuit.interfaces.tensortrans.module2backend` so
        :py:func:`tensorcircuit.interfaces.which_backend` recognizes tensors from this
        backend, defaults to None.
    :type tensor_modules: Optional[Union[str, Iterable[str]]], optional
    :param overwrite: Whether to replace an existing backend or tensor-module mapping
        registered under a different backend, defaults to False.
    :type overwrite: bool, optional
    :raises ValueError: If ``name`` is empty, a tensor module name is invalid, or if a
        conflicting registration already exists and ``overwrite`` is False.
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

    with _REGISTRY_LOCK:
        tn_backends = _TN_FACTORY._BACKENDS
        tn_instances = _TN_FACTORY._INSTANTIATED_BACKENDS
        tc_changed = _BACKENDS.get(normalized_name) is not backend_cls
        tn_changed = tn_backends.get(normalized_name) is not backend_cls

        if not overwrite:
            if tc_changed and normalized_name in _BACKENDS:
                raise ValueError(f"Backend '{normalized_name}' is already registered")
            if tn_changed and normalized_name in tn_backends:
                raise ValueError(
                    f"Backend '{normalized_name}' is already registered in tensornetwork"
                )
            for mod in modules:
                existing = _MODULE2BACKEND.get(mod)
                if existing is not None and existing != normalized_name:
                    raise ValueError(
                        f"Tensor module '{mod}' is already registered for backend '{existing}'"
                    )

        if not tc_changed and normalized_name in _INSTANTIATED_BACKENDS:
            _validate_backend(normalized_name, _INSTANTIATED_BACKENDS[normalized_name])
        if not tn_changed and normalized_name in tn_instances:
            _validate_backend(normalized_name, tn_instances[normalized_name])

        if tc_changed:
            _BACKENDS[normalized_name] = backend_cls
            _INSTANTIATED_BACKENDS.pop(normalized_name, None)
        if tn_changed:
            tn_backends[normalized_name] = backend_cls
            tn_instances.pop(normalized_name, None)
        previous = _REGISTRATIONS.get(normalized_name)
        if (
            tc_changed
            or tn_changed
            or previous is None
            or previous.factory is not backend_cls
        ):
            _REGISTRATIONS[normalized_name] = _Registration(backend_cls)
        for mod in modules:
            _MODULE2BACKEND[mod] = normalized_name

    return backend_cls


def _resolve_backend(
    name: str, factories: Dict[str, Callable[[], bk]], instances: Dict[str, bk]
) -> bk:
    try:
        return instances[name]
    except KeyError:
        pass

    while True:
        with _REGISTRY_LOCK:
            if name in instances:
                return instances[name]
            factory = factories.get(name)
            if factory is None:
                raise ValueError(f"Backend '{name}' does not exist")
            registration = _REGISTRATIONS.get(name)

        # A plugin can run arbitrary initialization code. Check the
        # registration again before publishing its result under the lock.
        instance = factory()

        with _REGISTRY_LOCK:
            current = _REGISTRATIONS.get(name)
            if registration is not current or factory is not factories.get(name):
                continue
            if registration is not None and registration.factory is factory:
                _validate_backend(name, instance)
            return instances.setdefault(name, instance)


def _get_tensornetwork_backend(backend: Union[Text, bk]) -> bk:
    if isinstance(backend, tnbackend):
        return backend
    instances = _TN_FACTORY._INSTANTIATED_BACKENDS
    try:
        return instances[backend]
    except KeyError:
        pass
    return _resolve_backend(backend, _TN_FACTORY._BACKENDS, instances)


# TensorNetwork constructs nodes through its own factory. Use the same
# cache publication there so an in-flight lookup cannot undo an overwrite.
_TN_FACTORY.get_backend = _get_tensornetwork_backend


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
    return _resolve_backend(
        _normalize_backend_name(backend), _BACKENDS, _INSTANTIATED_BACKENDS
    )
