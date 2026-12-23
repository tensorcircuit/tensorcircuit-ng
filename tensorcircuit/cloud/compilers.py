"""
Registry of external compilers for cloud submissions.

By default circuits are compiled with qiskit. An external package can register a
compiler under a name, which is used once selected by :py:func:`set_compiler`, or
per call by the ``compiler`` argument of :py:func:`tensorcircuit.cloud.apis.submit_task`.
Only LQCloud submissions use it for now, other providers keep their compilers.
Without a selection the behavior is unchanged.

A compiler gives up on a circuit it does not support by raising
:py:class:`Unsupported`, and the circuit is then compiled with qiskit, with the
reason kept in the compilation as ``compiler["fallback"]``.

The ``compiler`` dict returned by a compiler is kept as ``compiler`` of the
compilation, i.e. in ``task.prepared`` and the task store, so a compiler records
any JSON data of its decision there without changes to TensorCircuit.
"""

from typing import Any, Callable, Dict, NamedTuple, Optional

default_compiler = "qiskit"


class Unsupported(Exception):
    """
    Raised by a registered compiler for a circuit it does not compile, which is
    then compiled with qiskit instead
    """


class CompilerEntry(NamedTuple):
    native: Optional[Callable[..., Dict[str, Any]]]
    circuit: Optional[Callable[[Dict[str, Any]], Callable[..., Any]]]


_compilers: Dict[str, CompilerEntry] = {}
_selected: Optional[str] = None


def register_compiler(
    name: str,
    native: Optional[Callable[..., Dict[str, Any]]] = None,
    circuit: Optional[Callable[[Dict[str, Any]], Callable[..., Any]]] = None,
) -> None:
    """
    Register an external compiler, used only once selected, see :py:func:`set_compiler`.
    Registering a name again replaces the previous entry.

    ``native(circuit, properties, shots, compiled_options, noise_aware, compiling)``
    compiles a circuit for LQCloud into the native program on the physical qubits,
    with qubit ``i`` of the circuit on physical qubit ``i`` without routing if not
    ``compiling``, as :py:func:`tensorcircuit.cloud.lqcloud.compile_circuit`; a dict with
    ``instructions`` in the format of the ``compilation`` of
    :py:func:`tensorcircuit.cloud.lqcloud.compile_circuit`, ``n_clbits`` and
    ``compiler``, the record of the compiler with at least its ``name``. Only
    terminal measurements are allowed, each to its own classical bit, after a
    barrier over the qubits in use. The rest of the compilation, e.g. the
    calibration of the qubits used, is filled in by TensorCircuit, and the program
    is checked against the device topology and native gates before it is sent.

    ``circuit(properties)`` returns a ``compile_func`` for
    :py:func:`tensorcircuit.cloud.wrapper.batch_expectation_ps`, which compiles a
    circuit into a circuit on the physical qubits and its info with
    ``logical_physical_mapping`` and ``positional_logical_mapping``, as
    :py:class:`tensorcircuit.compiler.DefaultCompiler` does.

    Either may raise :py:class:`Unsupported` to fall back to qiskit for a circuit.

    :Example:

    >>> tc.cloud.register_compiler("mine", native=my_native)
    >>> tc.cloud.set_compiler("mine")
    >>> tc.cloud.set_compiler(None)  # back to qiskit

    :param name: the compiler name, not ``"qiskit"``
    :type name: str
    :param native: the LQCloud native compiler, defaults to None
    :type native: Optional[Callable[..., Dict[str, Any]]], optional
    :param circuit: the factory of a ``compile_func`` from the device properties,
        defaults to None
    :type circuit: Optional[Callable[[Dict[str, Any]], Callable[..., Any]]], optional
    """
    if not isinstance(name, str) or not name or name == default_compiler:
        raise ValueError("Invalid compiler name %r" % (name,))
    if native is None and circuit is None:
        raise ValueError("A compiler needs `native` or `circuit`")
    _compilers[name] = CompilerEntry(native, circuit)


def set_compiler(name: Optional[str] = None) -> None:
    """
    Select the compiler of the following cloud submissions, a name registered by
    :py:func:`register_compiler`, or None (or ``"qiskit"``) for the default qiskit

    :param name: the compiler name, defaults to None
    :type name: Optional[str], optional
    """
    global _selected
    if name == default_compiler:
        name = None
    if name is not None and name not in _compilers:
        raise ValueError("Compiler %r is not registered" % name)
    _selected = name


def get_compiler(name: Optional[str] = None) -> Optional[CompilerEntry]:
    """
    Get the entry of a compiler, by default the selected one, None for qiskit

    :param name: the compiler name, defaults to None, i.e. the selected one
    :type name: Optional[str], optional
    :return: the registered entry, None for qiskit
    :rtype: Optional[CompilerEntry]
    """
    name = _selected if name is None else name
    if name is None or name == default_compiler:
        return None
    if name not in _compilers:
        raise ValueError("Compiler %r is not registered" % name)
    return _compilers[name]


def selected_compiler() -> str:
    """
    :return: the name of the selected compiler, ``"qiskit"`` by default
    :rtype: str
    """
    return default_compiler if _selected is None else _selected
