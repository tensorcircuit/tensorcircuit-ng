"""
Backend magic inherited from tensornetwork: abstract backend
"""

# pylint: disable=invalid-name

from collections import OrderedDict, defaultdict
from functools import reduce, partial
from operator import mul
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union

import math
import numpy as np
from ..utils import return_partial

Tensor = Any


def normalize_axes(axes: Sequence[int], ndim: int) -> List[int]:
    """
    Normalize axes to non-negative values; out-of-range axes raise ``IndexError``
    and repeated axes raise ``ValueError``.
    """
    normalized = [range(ndim)[axis] for axis in axes]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Repeated axis in {}".format(tuple(axes)))
    return normalized


class _TreeDef:
    """
    A JAX-compatible treedef that records pytree structure for unflattening.
    """

    __slots__ = ("typ", "sorted_keys", "children", "num_leaves", "aux_data")

    def __init__(
        self,
        typ: type,
        sorted_keys: Optional[Tuple[str, ...]],
        children: Tuple["_TreeDef", ...],
        num_leaves: int,
        aux_data: Any = None,
    ) -> None:
        """
        Store the structure of one pytree node.

        :param typ: Python type of this node (a container type, ``NoneType``
            for an empty pytree, or :class:`_LeafSentinel` for a leaf)
        :type typ: type
        :param sorted_keys: keys of a dict-like node in flatten order, else ``None``
        :type sorted_keys: Optional[Tuple[str, ...]]
        :param children: the :class:`_TreeDef` of each child node
        :type children: Tuple["_TreeDef", ...]
        :param num_leaves: total number of leaves contained in this subtree
        :type num_leaves: int
        :param aux_data: per-type payload such as a ``defaultdict`` factory,
            defaults to ``None``
        :type aux_data: Any
        """
        self.typ = typ
        self.sorted_keys = sorted_keys
        self.children = children
        self.num_leaves = num_leaves
        self.aux_data = aux_data


class _LeafSentinel:
    """
    Sentinel type so that :class:`_TreeDef` can represent a leaf node.
    """

    pass


_LEAF = _LeafSentinel
_NONE_TYPE = type(None)


def _is_leaf(obj: Any) -> bool:
    """
    Check whether *obj* is a leaf managed by the pure-pytree machinery.

    Uses **exact** type matching, mirroring JAX ``tree_util``: only the
    built-in container types (``dict``, ``OrderedDict``, ``defaultdict``,
    ``list``, ``tuple``) and ``namedtuple`` classes are traversed.  Arbitrary
    subclasses (e.g. ``class MyDict(dict)``) are **leaves** — in JAX a
    subclass must be explicitly registered as a pytree node to be traversed,
    so without registration the whole instance is a single leaf.

    :param obj: any Python object to classify
    :type obj: Any
    :return: ``False`` for recognised containers and ``None``, ``True`` otherwise
    :rtype: bool
    """
    if obj is None:
        return False
    t = type(obj)
    if t is dict or t is OrderedDict or t is defaultdict:
        return False
    if t is list or t is tuple:
        return False
    # ``namedtuple`` (and its subclasses) are tuple subclasses carrying
    # ``_fields``; keep them as containers while plain tuple subclasses
    # such as ``class MyTuple(tuple)`` remain leaves.
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return False
    return True


def _pure_tree_flatten(pytree: Any) -> Tuple[List[Any], _TreeDef]:
    """
    Pure Python tree flattening with JAX-compatible semantics.

    Key behaviors:

    * ``None`` is an empty pytree (0 leaves), not a leaf.
    * ``dict`` and ``defaultdict`` keys are iterated in **sorted** order
      for deterministic leaf ordering.  ``defaultdict`` preserves the
      ``default_factory`` for round-trip.
    * ``OrderedDict`` keys are iterated in **insertion** order.
    * ``namedtuple`` is tracked as a separate type from plain ``tuple``.

    :param pytree: the Python structure to flatten
    :type pytree: Any
    :return: the flat list of leaves and the :class:`_TreeDef` describing the structure
    :rtype: Tuple[List[Any], _TreeDef]
    """
    if pytree is None:
        return [], _TreeDef(_NONE_TYPE, None, (), 0)
    if _is_leaf(pytree):
        return [pytree], _TreeDef(_LEAF, None, (), 1)
    leaves: List[Any] = []
    if isinstance(pytree, dict):
        actual_type = type(pytree)
        if actual_type is OrderedDict:
            # OrderedDict: preserve insertion order (JAX semantics)
            keys = tuple(pytree.keys())
            aux_data = None
        else:
            # dict and defaultdict: sorted keys for determinism
            keys = tuple(sorted(pytree.keys()))
            aux_data = (
                pytree.default_factory if isinstance(pytree, defaultdict) else None
            )
        children = []
        for k in keys:
            child_leaves, child_td = _pure_tree_flatten(pytree[k])
            leaves.extend(child_leaves)
            children.append(child_td)
        return leaves, _TreeDef(
            actual_type, keys, tuple(children), len(leaves), aux_data
        )
    # list, tuple, namedtuple
    children = []
    for v in pytree:
        child_leaves, child_td = _pure_tree_flatten(v)
        leaves.extend(child_leaves)
        children.append(child_td)
    return leaves, _TreeDef(type(pytree), None, tuple(children), len(leaves))


def _unflatten_from_iter(treedef: _TreeDef, leaf_iter: Iterator[Any]) -> Any:
    """
    Recursively rebuild one node, consuming leaves from *leaf_iter*.

    :param treedef: the structure to rebuild
    :type treedef: _TreeDef
    :param leaf_iter: iterator over leaves, consumed left to right
    :type leaf_iter: Iterator[Any]
    :return: the rebuilt pytree node
    :rtype: Any
    """
    if treedef.typ is _LEAF:
        return next(leaf_iter)
    if issubclass(treedef.typ, dict):
        if treedef.sorted_keys is None:
            raise ValueError("sorted_keys required for dict treedef")
        pairs = [
            (k, _unflatten_from_iter(child, leaf_iter))
            for k, child in zip(treedef.sorted_keys, treedef.children)
        ]
        if treedef.typ is defaultdict:
            return defaultdict(treedef.aux_data, pairs)
        if treedef.typ is OrderedDict:
            return OrderedDict(pairs)
        return dict(pairs)
    if treedef.typ is _NONE_TYPE:
        return None
    if issubclass(treedef.typ, tuple):
        result = tuple(
            _unflatten_from_iter(child, leaf_iter) for child in treedef.children
        )
        if treedef.typ is not tuple:
            return treedef.typ(*result)
        return result
    # list
    return [_unflatten_from_iter(child, leaf_iter) for child in treedef.children]


def _pure_tree_unflatten(treedef: _TreeDef, leaves: List[Any]) -> Any:
    """
    Rebuild a pytree from *treedef* and *leaves*.

    Uses the :class:`_TreeDef` produced by :func:`_pure_tree_flatten`.
    The input *leaves* list is **not** mutated; a :class:`ValueError` is
    raised when the number of leaves does not match the structure
    recorded in *treedef* (either too few or too many).

    :param treedef: the structure describing the target pytree
    :type treedef: _TreeDef
    :param leaves: the flat leaves to repack; not mutated
    :type leaves: List[Any]
    :return: the rebuilt pytree
    :rtype: Any
    :raises ValueError: if the number of leaves does not match *treedef*
    """
    leaf_iter = iter(leaves)
    try:
        result = _unflatten_from_iter(treedef, leaf_iter)
    except StopIteration:
        raise ValueError(
            f"Not enough leaves for treedef: expected {treedef.num_leaves}, "
            f"got fewer."
        ) from None
    # Check for leftover leaves
    rest = list(leaf_iter)
    if rest:
        raise ValueError(
            f"Too many leaves for treedef: expected {treedef.num_leaves}, "
            f"got {treedef.num_leaves + len(rest)}."
        )
    return result


def _treedefs_compatible(treedef_a: _TreeDef, treedef_b: _TreeDef) -> bool:
    """
    Check whether two treedefs have compatible structure for ``tree_map``.

    :param treedef_a: the first treedef to compare
    :type treedef_a: _TreeDef
    :param treedef_b: the second treedef to compare
    :type treedef_b: _TreeDef
    :return: ``True`` if both treedefs share type, key order, and nesting
    :rtype: bool
    """
    if treedef_a.typ is not treedef_b.typ:
        return False
    if treedef_a.typ is _LEAF:
        return True
    if treedef_a.typ is _NONE_TYPE:
        return True
    if issubclass(treedef_a.typ, dict):
        if treedef_a.sorted_keys != treedef_b.sorted_keys:
            return False
        if treedef_a.aux_data != treedef_b.aux_data:
            return False
        return all(
            _treedefs_compatible(ac, bc)
            for ac, bc in zip(treedef_a.children, treedef_b.children)
        )
    if len(treedef_a.children) != len(treedef_b.children):
        return False
    return all(
        _treedefs_compatible(ac, bc)
        for ac, bc in zip(treedef_a.children, treedef_b.children)
    )


def _pure_tree_map(f: Callable[..., Any], *pytrees: Any) -> Any:
    """
    Pure Python ``tree_map`` with JAX-compatible semantics.

    Applies *f* element-wise to corresponding leaves.  All non-leaf
    arguments must share the **same** pytree structure (type, key order,
    and nesting); a :class:`ValueError` is raised on mismatch.

    :param f: function applied to each tuple of corresponding leaves
    :type f: Callable[..., Any]
    :param pytrees: one or more pytrees with matching structure
    :type pytrees: Any
    :return: a pytree shaped like the inputs with ``f`` applied to the leaves
    :rtype: Any
    :raises ValueError: if the non-leaf arguments have mismatched structure
    """
    if not pytrees:
        raise TypeError("_pure_tree_map requires at least one pytree argument")

    # Fast path when all arguments are leaves
    if all(_is_leaf(p) for p in pytrees):
        return f(*pytrees)

    flat_results = []
    first_treedef = None
    all_leaves: List[List[Any]] = []
    for tree in pytrees:
        leaves, td = _pure_tree_flatten(tree)
        all_leaves.append(leaves)
        if first_treedef is None:
            first_treedef = td
        elif not _treedefs_compatible(first_treedef, td):
            raise ValueError(
                "Pytree structure mismatch: all non-leaf arguments to "
                "tree_map must have the same structure."
            )

    assert first_treedef is not None

    for i in range(first_treedef.num_leaves):
        corresponding_leaves = [leaves[i] for leaves in all_leaves]
        flat_results.append(f(*corresponding_leaves))

    return _pure_tree_unflatten(first_treedef, flat_results)


class ExtendedBackend:
    """
    Add tensorcircuit specific backend methods, especially with their docstrings.
    """

    def copy(self: Any, a: Tensor) -> Tensor:
        """
        Return the copy of ``a``.

        :param a: tensor to copy
        :type a: Tensor
        :return: the copy tensor of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `copy`.".format(self.name)
        )

    def expm(self: Any, a: Tensor) -> Tensor:
        """
        Return the expm of tensor ''a''.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: matrix exponential of matrix ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `expm`.".format(self.name)
        )

    def sqrtmh(self: Any, a: Tensor, psd: bool = False) -> Tensor:
        """
        Return the square root of a positive semidefinite Hermitian matrix ``a``.

        The input is assumed positive semidefinite but is not validated. All
        negative eigenvalues are clipped to zero, regardless of ``psd``. Leading
        batch dimensions are supported. First derivatives use the square-root
        response equation, with a zero response within the null space on
        differentiable backends. This supports fixed-rank PSD paths;
        rank-increasing directions at a singular matrix need not have a finite
        derivative.

        :param a: positive semidefinite Hermitian matrix
        :type a: Tensor
        :param psd: ignored; retained for compatibility with existing calls,
            whether True or False
        :type psd: bool
        :return: sqrtm of ``a``
        :rtype: Tensor
        """
        e, v = self.eigh(a)
        e = self.sqrt(self.relu(self.real(e)))
        axes = list(range(len(self.shape_tuple(v))))
        axes[-2:] = axes[-2:][::-1]
        vh = self.conj(self.transpose(v, axes))
        return (v * self.cast(e[..., None, :], self.dtype(v))) @ vh

    def eigvalsh(self: Any, a: Tensor) -> Tensor:
        """
        Get the eigenvalues of matrix ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: eigenvalues of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `eigvalsh`.".format(self.name)
        )

    def fft(self: Any, a: Tensor) -> Tensor:
        """Return the one-dimensional forward discrete Fourier transform."""
        raise NotImplementedError(
            "Backend '{}' has not implemented `fft`.".format(self.name)
        )

    def lobpcg_standard(
        self: Any,
        a: Union[Tensor, Callable[[Tensor], Tensor]],
        x0: Tensor,
        m: int = 100,
        tol: Optional[Union[Tensor, float]] = None,
    ) -> Tuple[Tensor, Tensor, int]:
        """
        Compute top-k eigenpairs via LOBPCG for Hermitian matrices.
        k is determined by the number of columns in x0.
        By default, this method finds the largest algebraic eigenvalues.

        :param a: linear operator or matrix tensor
        :type a: Tensor
        :param x0: initial guess matrix of shape (n, k)
        :type x0: Tensor
        :param m: maximum iterations
        :type m: int
        :param tol: convergence tolerance
        :type tol: Optional[Union[Tensor, float]]
        :return: (eigenvalues, eigenvectors, iterations)
        :rtype: Tuple[Tensor, Tensor, int]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `lobpcg_standard`.".format(self.name)
        )

    def lobpcg(
        self: Any,
        a: Union[Tensor, Callable[[Tensor], Tensor]],
        x0: Tensor,
        m: int = 100,
        tol: Optional[Union[Tensor, float]] = None,
    ) -> Tuple[Tensor, Tensor, int]:
        """
        Compute top-k eigenpairs via LOBPCG for Hermitian matrices.
        k is determined by the number of columns in x0.
        By default, this method finds the largest algebraic eigenvalues.

        :param a: linear operator or matrix tensor
        :type a: Tensor
        :param x0: initial guess matrix of shape (n, k)
        :type x0: Tensor
        :param m: maximum iterations
        :type m: int
        :param tol: convergence tolerance
        :type tol: Optional[Union[Tensor, float]]
        :return: (eigenvalues, eigenvectors, iterations)
        :rtype: Tuple[Tensor, Tensor, int]
        """
        return self.lobpcg_standard(a, x0, m, tol)  # type: ignore

    def sin(self: Any, a: Tensor) -> Tensor:
        """
        Return the  elementwise sine of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: sine of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `sin`.".format(self.name)
        )

    def cos(self: Any, a: Tensor) -> Tensor:
        """
        Return the cosine of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: cosine of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `cos`.".format(self.name)
        )

    def acos(self: Any, a: Tensor) -> Tensor:
        """
        Return the acos of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: acos of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `acos`.".format(self.name)
        )

    def acosh(self: Any, a: Tensor) -> Tensor:
        """
        Return the acosh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: acosh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `acosh`.".format(self.name)
        )

    def asin(self: Any, a: Tensor) -> Tensor:
        """
        Return the arcsine of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: asin of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `asin`.".format(self.name)
        )

    def asinh(self: Any, a: Tensor) -> Tensor:
        """
        Return the asinh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: asinh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `asinh`.".format(self.name)
        )

    def atan(self: Any, a: Tensor) -> Tensor:
        """
        Return the atan of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: atan of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `atan`.".format(self.name)
        )

    def atan2(self: Any, y: Tensor, x: Tensor) -> Tensor:
        """
        Return the arctangent of ``y``/``x``.

        :param y: y-coordinate tensor
        :type y: Tensor
        :param x: x-coordinate tensor
        :type x: Tensor
        :return: atan2 of ``y``/``x``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `atan2`.".format(self.name)
        )

    def atanh(self: Any, a: Tensor) -> Tensor:
        """
        Return the atanh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: atanh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `atanh`.".format(self.name)
        )

    def cosh(self: Any, a: Tensor) -> Tensor:
        """
        Return the cosh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: cosh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `cosh`.".format(self.name)
        )

    def tan(self: Any, a: Tensor) -> Tensor:
        """
        Return the tan of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: tan of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `tan`.".format(self.name)
        )

    def tanh(self: Any, a: Tensor) -> Tensor:
        """
        Return the tanh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: tanh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `tanh`.".format(self.name)
        )

    def sinh(self: Any, a: Tensor) -> Tensor:
        """
        Return the sinh of a tensor ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: sinh of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `sinh`.".format(self.name)
        )

    # acos acosh asin asinh atan atan2 atanh cosh (cos) tan tanh (sin) sinh

    def abs(self: Any, a: Tensor) -> Tensor:
        """
        Return the elementwise abs value of a matrix ``a``.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: abs of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `abs`.".format(self.name)
        )

    def kron(self: Any, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the kronecker product of two matrices ``a`` and ``b``.

        :param a: tensor in matrix form
        :type a: Tensor
        :param b: tensor in matrix form
        :type b: Tensor
        :return: kronecker product of ``a`` and ``b``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `kron`.".format(self.name)
        )

    def size(self: Any, a: Tensor) -> Tensor:
        """
        Return the total number of elements in ``a`` in tensor form.

        :param a: tensor
        :type a: Tensor
        :return: the total number of elements in ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `size`.".format(self.name)
        )

    def sizen(self: Any, a: Tensor) -> int:
        """
        Return the total number of elements in tensor ``a``, but in integer form.

        :param a: tensor
        :type a: Tensor
        :return: the total number of elements in tensor ``a``
        :rtype: int
        """
        return reduce(mul, list(a.shape) + [1])  # type: ignore

    def numpy(self: Any, a: Tensor) -> Tensor:
        """
        Return the numpy array of a tensor ``a``, but may not work in a jitted function.

        :param a: tensor in matrix form
        :type a: Tensor
        :return: numpy array of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `numpy`.".format(self.name)
        )

    def real(self: Any, a: Tensor) -> Tensor:
        """
        Return the elementwise real value of a tensor ``a``.

        :param a: tensor
        :type a: Tensor
        :return: real value of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `real`.".format(self.name)
        )

    def imag(self: Any, a: Tensor) -> Tensor:
        """
        Return the elementwise imaginary value of a tensor ``a``.

        :param a: tensor
        :type a: Tensor
        :return: imaginary value of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `imag`.".format(self.name)
        )

    def adjoint(self: Any, a: Tensor) -> Tensor:
        """
        Return the conjugate and transpose of a tensor ``a``

        :param a: Input tensor
        :type a: Tensor
        :return: adjoint tensor of ``a``
        :rtype: Tensor
        """
        return self.conj(self.transpose(a))

    def zeros_like(self: Any, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        """
        Return a tensor of zeros with the same shape as a.

        :param a: Input tensor
        :type a: Tensor
        :param dtype: Optional dtype of the output tensor
        :type dtype: str, optional
        :return: A tensor of zeros with the same shape as a
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `zeros_like`.".format(self.name)
        )

    def ones_like(self: Any, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        """
        Return a tensor of ones with the same shape as a.

        :param a: Input tensor
        :type a: Tensor
        :param dtype: Optional dtype of the output tensor
        :type dtype: str, optional
        :return: A tensor of ones with the same shape as a
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `ones_like`.".format(self.name)
        )

    def det(self: Any, a: Tensor) -> Tensor:
        """
        Return the determinant scalar of a tensor ``a``

        :param a: Input tensor
        :type a: Tensor
        :return: determinant of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `det`.".format(self.name)
        )

    def schur(self: Any, a: Tensor, output: str = "real") -> Tuple[Tensor, Tensor]:
        """
        Compute Schur decomposition of a matrix.

        :param a: square matrix to decompose
        :type a: Tensor
        :param output: ``"real"`` for real Schur form, ``"complex"`` for complex Schur form,
            defaults to ``"real"``
        :type output: str, optional
        :return: ``(T, Z)`` such that ``A = Z T Z^H``, where ``T`` is (quasi-)upper triangular
            and ``Z`` is unitary/orthogonal
        :rtype: Tuple[Tensor, Tensor]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `schur`.".format(self.name)
        )

    def i(self: Any, dtype: Any = None) -> Tensor:
        """
        Return 1.j in as a tensor compatible with the backend.

        :param dtype: "complex64" or "complex128"; when None the backend's default
            complex dtype is used
        :type dtype: Any, optional
        :return: 1.j tensor
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `i`.".format(self.name)
        )

    def reshape2(self: Any, a: Tensor) -> Tensor:
        """
        Reshape a tensor to the [2, 2, ...] shape.

        :param a: Input tensor
        :type a: Tensor
        :return: the reshaped tensor
        :rtype: Tensor
        """
        nleg = int(np.log2(self.sizen(a)))
        a = self.reshape(a, [2] * nleg)
        return a

    def reshaped(self: Any, a: Tensor, d: int) -> Tensor:
        """
        Reshape a tensor to the [d, d, ...] shape.

        :param a: Input tensor
        :type a: Tensor
        :param d: edge length for each dimension
        :type d: int
        :return: the reshaped tensor
        :rtype: Tensor
        """
        if not isinstance(d, int) or d <= 0:
            raise ValueError("d must be a positive integer.")

        size = self.sizen(a)
        if size == 0:
            return self.reshape(a, (0,))

        nleg_float = math.log(size, d)
        nleg = int(round(nleg_float))
        if d**nleg != size:
            raise ValueError(f"cannot reshape: size {size} is not a power of d={d}")

        return self.reshape(a, (d,) * nleg)

    def reshapem(self: Any, a: Tensor) -> Tensor:
        """
        Reshape a tensor to the [l, l] shape.

        :param a: Input tensor
        :type a: Tensor
        :return: the reshaped tensor
        :rtype: Tensor
        """
        l = int(np.sqrt(self.sizen(a)))
        a = self.reshape(a, [l, l])
        return a

    def dtype(self: Any, a: Tensor) -> str:
        """
        Obtain dtype string for tensor ``a``

        :param a: The tensor
        :type a: Tensor
        :return: dtype str, such as "complex64"
        :rtype: str
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `dtype`.".format(self.name)
        )

    def stack(self: Any, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        """
        Concatenates a sequence of tensors ``a`` along a new dimension ``axis``.

        :param a: List of tensors in the same shape
        :type a: Sequence[Tensor]
        :param axis: the stack axis, defaults to 0
        :type axis: int, optional
        :return: Tensor with the same shape as ``a``, normalized so its elements
            along ``axis`` sum to one. When ``axis`` is ``None``, normalization
            is over all elements.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `stack`.".format(self.name)
        )

    def unstack(self: Any, a: Tensor, axis: int = 0) -> List[Tensor]:
        """
        Split tensor ``a`` along ``axis`` into a list of tensors with that axis
        removed, the inverse of :py:meth:`stack`.

        :param a: tensor with rank at least one
        :type a: Tensor
        :param axis: the unstack axis, defaults to 0
        :type axis: int, optional
        :return: list of ``a.shape[axis]`` tensors
        :rtype: List[Tensor]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `unstack`.".format(self.name)
        )

    def unstack_scalars(self: Any, a: Tensor) -> np.ndarray:  # type: ignore[type-arg]
        """
        Split tensor ``a`` into its scalar elements with a single op.

        Use it at the top of a differentiated and jitted function instead of
        reading ``params[k]`` at every gate: on the JAX backend, each such read
        adds a slice whose gradient XLA assembles slowly, so compile time grows
        roughly quadratically with the number of reads.

        The result is a NumPy object array with the shape of ``a`` whose entries
        are the backend scalars, so full indices, partial indices, slices and
        iteration all read like they do on ``a``. A partial index such as
        ``result[i, j]`` gives a NumPy object array, not a backend tensor; pass
        it to :py:meth:`stack` as ``list(result[i, j])`` if a tensor is needed.

        :Example:

        >>> params = tc.backend.ones([2, 3, 2])
        >>> thetas = tc.backend.unstack_scalars(params)
        >>> c = tc.Circuit(3)
        >>> c.rzz(0, 1, theta=thetas[1, 0, 0])
        >>> for j, theta in enumerate(thetas[0, :, 1]):
        ...     c.rx(j, theta=theta)

        :param a: tensor with rank at least one and a static shape
        :type a: Tensor
        :return: object array of backend scalars with the same shape as ``a``
        :rtype: np.ndarray
        """
        scalars = self.unstack(self.reshape(a, [-1]))
        result = np.empty(len(scalars), dtype=object)
        for k, scalar in enumerate(scalars):
            result[k] = scalar
        return result.reshape(tuple(a.shape))

    def concat(self: Any, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        """
        Join a sequence of arrays along an existing axis.

        :param a: sequence of tensors to join
        :type a: Sequence[Tensor]
        :param axis: axis along which to join, defaults to 0
        :type axis: int, optional
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `concat`.".format(self.name)
        )

    def tile(self: Any, a: Tensor, rep: Tensor) -> Tensor:
        """
        Constructs a tensor by tiling a given tensor.

        :param a: tensor to repeat (tile)
        :type a: Tensor
        :param rep: 1d tensor with length the same as the rank of ``a``
        :type rep: Tensor
        :return: the tiled tensor
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `tile`.".format(self.name)
        )

    def mean(
        self: Any,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        """
        Compute the arithmetic mean for ``a`` along the specified ``axis``.

        :param a: tensor to take average
        :type a: Tensor
        :param axis: the axis to take mean, defaults to None indicating sum over flatten array
        :type axis: Optional[Sequence[int]], optional
        :param keepdims: whether the reduced axes are kept as size-1 dimensions, defaults to False
        :type keepdims: bool, optional
        :return: the mean of ``a`` along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `mean`.".format(self.name)
        )

    def std(
        self: Any,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        """
        Compute the standard deviation along the specified axis.

        :param a: tensor to compute standard deviation on
        :type a: Tensor
        :param axis: Axis or axes along which the standard deviation is computed,
            defaults to None, implying all axis
        :type axis: Optional[Sequence[int]], optional
        :param keepdims: If this is set to True,
            the axes which are reduced are left in the result as dimensions with size one,
            defaults to False
        :type keepdims: bool, optional
        :return: the standard deviation of ``a`` along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `std`.".format(self.name)
        )

    def min(self: Any, a: Tensor, axis: Optional[int] = None) -> Tensor:
        """
        Return the minimum of an array or minimum along an axis.

        :param a: tensor to reduce
        :type a: Tensor
        :param axis: axis along which to take the minimum, defaults to None (over all axes)
        :type axis: Optional[int], optional
        :return: the minimum value(s) of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `min`.".format(self.name)
        )

    def max(self: Any, a: Tensor, axis: Optional[int] = None) -> Tensor:
        """
        Return the maximum of an array or maximum along an axis.

        :param a: tensor to reduce
        :type a: Tensor
        :param axis: axis along which to take the maximum, defaults to None (over all axes)
        :type axis: Optional[int], optional
        :return: the maximum value(s) of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `max`.".format(self.name)
        )

    def argmax(self: Any, a: Tensor, axis: int = 0) -> Tensor:
        """
        Return the index of maximum of an array an axis.

        :param a: tensor to reduce
        :type a: Tensor
        :param axis: axis along which to find the maximum index, defaults to 0, different behavior from numpy defaults!
        :type axis: int
        :return: the indices of the maximum values along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `argmax`.".format(self.name)
        )

    def argmin(self: Any, a: Tensor, axis: int = 0) -> Tensor:
        """
        Return the index of minimum of an array an axis.

        :param a: tensor to reduce
        :type a: Tensor
        :param axis: axis along which to find the minimum index, defaults to 0, different behavior from numpy defaults!
        :type axis: int
        :return: the indices of the minimum values along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `argmin`.".format(self.name)
        )

    def argsort(self: Any, a: Tensor, axis: int = -1) -> Tensor:
        """
        return the indices that would sort an array.

        :param a: the tensor to be sorted
        :type a: Tensor
        :param axis: the sorted axis, defaults to -1
        :type axis: int
        :return: the sorted indices
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `argsort`.".format(self.name)
        )

    def sort(self: Any, a: Tensor, axis: int = -1) -> Tensor:
        """
        Sort a tensor along the given axis.

        :param a: tensor to sort
        :type a: Tensor
        :param axis: axis along which to sort, defaults to -1
        :type axis: int, optional
        :return: the sorted tensor along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `sort`.".format(self.name)
        )

    def top_k(self: Any, a: Tensor, k: int) -> Tuple[Tensor, Tensor]:
        """
        Find values and indices of the k largest elements of the last dimension.

        :param a: Input tensor
        :type a: Tensor
        :param k: Number of top elements to find
        :type k: int
        :return: (top_values, top_indices)
        :rtype: Tuple[Tensor, Tensor]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `top_k`.".format(self.name)
        )

    def lexsort(self: Any, keys: Any, axis: int = -1) -> Any:
        """
        Perform an indirect sort using a sequence of keys.

        :param keys: Sequence of tensors of the same shape
        :type keys: Sequence[Tensor]
        :param axis: Axis to sort along, defaults to -1
        :type axis: int, optional
        :return: Indices that would sort the keys
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `lexsort`.".format(self.name)
        )

    def all(self: Any, a: Tensor, axis: Optional[Sequence[int]] = None) -> Any:
        """
        Test whether all array elements along a given axis evaluate to True.

        :param a: Input tensor
        :type a: Tensor
        :param axis: Axis or axes along which a logical AND reduction is performed,
            defaults to None
        :type axis: Optional[Sequence[int]], optional
        :return: A new boolean or tensor resulting from the AND reduction
        :rtype: Any
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `all`.".format(self.name)
        )

    def meshgrid(self: Any, *args: Any, **kwargs: Any) -> Any:
        """
        Return coordinate matrices from coordinate vectors.

        Backend-agnostic wrapper around the backend's ``meshgrid``
        implementation (NumPy, JAX, TensorFlow, PyTorch, CuPy). Semantics
        follow NumPy: pass ``indexing='ij'`` for matrix indexing or
        ``indexing='xy'`` for Cartesian indexing (default).

        :param args: coordinate vectors
        :type args: Any
        :param kwargs: keyword arguments forwarded to the backend ``meshgrid``,
            typically ``indexing`` ('ij' or 'xy')
        :type kwargs: Any
        :return: list of coordinate matrices
        :rtype: Any

        :Example:

        With ``indexing='xy'`` (Cartesian, the default) the first output
        varies along columns and the second along rows:

        .. code-block:: python

            x, y = backend.meshgrid([0, 1], [0, 2], indexing='xy')
            # x.shape == (2, 2), y.shape == (2, 2)
            # x = [[0, 1],
            #      [0, 1]]
            # y = [[0, 0],
            #      [2, 2]]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `meshgrid`.".format(self.name)
        )

    def expand_dims(self: Any, a: Tensor, axis: int) -> Tensor:
        """
        Expand the shape of a tensor.
        Insert a new axis that will appear at the `axis` position in the expanded
        tensor shape.

        :param a: Input tensor
        :type a: Tensor
        :param axis: Position in the expanded axes where the new axis is placed
        :type axis: int
        :return: Output tensor with the number of dimensions increased by one.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `expand_dims`.".format(self.name)
        )

    def unique_with_counts(self: Any, a: Tensor, **kws: Any) -> Tuple[Tensor, Tensor]:
        """
        Find the unique elements and their corresponding counts of the given tensor ``a``.

        :param a: tensor of values to deduplicate
        :type a: Tensor
        :return: Unique elements, corresponding counts
        :rtype: Tuple[Tensor, Tensor]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `unique_with_counts`.".format(self.name)
        )

    def sigmoid(self: Any, a: Tensor) -> Tensor:
        """
        Compute sigmoid of input ``a``

        :param a: input tensor
        :type a: Tensor
        :return: elementwise sigmoid of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `sigmoid`.".format(self.name)
        )

    def relu(self: Any, a: Tensor) -> Tensor:
        """
        Rectified linear unit activation function.
        Computes the element-wise function:

        .. math ::

            \\mathrm{relu}(x)=\\max(x,0)


        :param a: Input tensor
        :type a: Tensor
        :return: Tensor after relu
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `relu`.".format(self.name)
        )

    def softmax(self: Any, a: Sequence[Tensor], axis: Optional[int] = None) -> Tensor:
        """
        Softmax function.
        Computes the function which rescales elements to the range [0,1] such that the elements along axis sum to 1.

        .. math ::

            \\mathrm{softmax}(x) = \\frac{\\exp(x_i)}{\\sum_j \\exp(x_j)}


        :param a: Tensor
        :type a: Sequence[Tensor]
        :param axis: A dimension along which Softmax will be computed , defaults to None for all axis sum.
        :type axis: int, optional
        :return: concatenated tensor
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `softmax`.".format(self.name)
        )

    def onehot(self: Any, a: Tensor, num: int) -> Tensor:
        """
        One-hot encodes the given ``a``.
        Each index in the input ``a`` is encoded as a vector of zeros of length ``num``
        with the element at index set to one:

        :param a: input tensor
        :type a: Tensor
        :param num: number of features in onehot dimension
        :type num: int
        :return: onehot tensor with the last extra dimension
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `onehot`.".format(self.name)
        )

    # one_hot = onehot doesn't work
    def one_hot(self: Any, a: Tensor, num: int) -> Tensor:
        """
        See doc for :py:meth:`onehot`
        """
        return self.onehot(a, num)

    def cumsum(self: Any, a: Tensor, axis: Optional[int] = None) -> Tensor:
        """
        Return the cumulative sum of the elements along a given axis.

        :param a: tensor to cumulatively sum
        :type a: Tensor
        :param axis: The default behavior is the same as numpy, different from tf/torch
            as cumsum of the flatten 1D array, defaults to None
        :type axis: Optional[int], optional
        :return: the cumulative sum of ``a`` along ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `cumsum`.".format(self.name)
        )

    def is_tensor(self: Any, a: Tensor) -> bool:
        """
        Return a boolean on whether ``a`` is a tensor in backend package.

        :param a: a tensor to be determined
        :type a: Tensor
        :return: whether ``a`` is a tensor
        :rtype: bool
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `is_tensor`.".format(self.name)
        )

    def matvec(self: Any, A: Tensor, x: Tensor) -> Tensor:
        return self.tensordot(A, x, axes=[[1], [0]])

    def cast(self: Any, a: Tensor, dtype: Union[str, Any]) -> Tensor:
        """
        Cast the tensor dtype of a ``a``.

        :param a: tensor
        :type a: Tensor
        :param dtype: "float32", "float64", "complex64", "complex128"
        :type dtype: str
        :return: ``a`` of new dtype
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `cast`.".format(self.name)
        )

    def convert_to_tensor(self: Any, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        """
        Convert input to tensor.

        :param a: input data to be converted
        :type a: Tensor
        :param dtype: target dtype, optional
        :type dtype: Optional[str]
        :return: converted tensor
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `convert_to_tensor`.".format(self.name)
        )

    def mod(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Compute y-mod of x (negative number behavior is not guaranteed to be consistent)

        :param x: input values
        :type x: Tensor
        :param y: mod ``y``
        :type y: Tensor
        :return: results
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `mod`.".format(self.name)
        )

    def floor_divide(self: Any, x: Tensor, y: Tensor) -> Tensor:
        r"""
        Compute the element-wise floor division of two tensors.

        This operation returns a new tensor containing the result of
        dividing `x` by `y` and rounding each element down towards
        negative infinity. The semantics are equivalent to the Python
        `//` operator:

            result[i] = floor(x[i] / y[i])

        Broadcasting is supported according to the backend's rules.

        :param x: Dividend tensor.
        :type x: Tensor
        :param y: Divisor tensor, must be broadcastable with `x`.
        :type y: Tensor
        :return: A tensor with the broadcasted shape of `x` and `y`,
                 where each element is the floored result of the division.
        :rtype: Tensor

        :raises NotImplementedError: If the backend does not provide an
                                     implementation for `floor_divide`.
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `floor_divide`.".format(self.name)
        )

    def floor(self: Any, a: Tensor) -> Tensor:
        """
        Compute the element-wise floor of the input tensor.

        This operation returns a new tensor with the largest integers
        less than or equal to each element of the input tensor,
        i.e. it rounds each value down towards negative infinity.

        :param a: Input tensor containing numeric values.
        :type a: Tensor
        :return: A tensor with the same shape as `a`, where each element
                 is the floored value of the corresponding element in `a`.
        :rtype: Tensor

        :raises NotImplementedError: If the backend does not provide an
                                     implementation for `floor`.
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `floor`.".format(self.name)
        )

    def clip(self: Any, a: Tensor, a_min: Tensor, a_max: Tensor) -> Tensor:
        """
        Clip (limit) the values of a tensor element-wise to the range [a_min, a_max].

        Each element in the input tensor `a` is compared against the corresponding
        bounds `a_min` and `a_max`. If a value in `a` is less than `a_min`, it is set
        to `a_min`; if greater than `a_max`, it is set to `a_max`. Otherwise, the
        value is left unchanged. The result preserves the dtype and device of the input.

        :param a: Input tensor containing values to be clipped.
        :type a: Tensor
        :param a_min: Lower bound (minimum value) for clipping. Can be a scalar tensor
                      or broadcastable to the shape of `a`.
        :type a_min: Tensor
        :param a_max: Upper bound (maximum value) for clipping. Can be a scalar tensor
                      or broadcastable to the shape of `a`.
        :type a_max: Tensor
        :return: A tensor with the same shape as `a`, where all values are clipped
                 to lie within the interval [a_min, a_max].
        :rtype: Tensor

        :raises NotImplementedError: If the backend does not implement `clip`.
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `clip`.".format(self.name)
        )

    def reverse(self: Any, a: Tensor) -> Tensor:
        """
        return ``a[::-1]``, only 1D tensor is guaranteed for consistent behavior

        :param a: 1D tensor
        :type a: Tensor
        :return: 1D tensor in reverse order
        :rtype: Tensor
        """
        return a[::-1]

    def flip(self: Any, a: Tensor, axes: Sequence[int]) -> Tensor:
        """
        Reverse ``a`` along each axis in ``axes``.

        :param a: input tensor
        :type a: Tensor
        :param axes: axes to reverse, each at most once
        :type axes: Sequence[int]
        :return: the flipped tensor
        :rtype: Tensor
        """
        index = [slice(None)] * len(a.shape)
        for axis in normalize_axes(axes, len(a.shape)):
            index[axis] = slice(None, None, -1)
        return a[tuple(index)]

    def right_shift(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Shift the bits of an integer x to the right y bits.

        :param x: input values
        :type x: Tensor
        :param y: Number of bits shift to ``x``
        :type y: Tensor
        :return: result with the same shape as ``x``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `right_shift`.".format(self.name)
        )

    def left_shift(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Shift the bits of an integer x to the left y bits.

        :param x: input values
        :type x: Tensor
        :param y: Number of bits shift to ``x``
        :type y: Tensor
        :return: result with the same shape as ``x``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `left_shift`.".format(self.name)
        )

    def bitwise_and(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Compute the element-wise bitwise AND of two integer tensors.

        :param x: first input tensor
        :type x: Tensor
        :param y: second input tensor
        :type y: Tensor
        :return: element-wise bitwise AND of ``x`` and ``y``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `bitwise_and`.".format(self.name)
        )

    def bitwise_xor(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Compute the element-wise bitwise XOR of two integer tensors.

        :param x: first input tensor
        :type x: Tensor
        :param y: second input tensor
        :type y: Tensor
        :return: element-wise bitwise XOR of ``x`` and ``y``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `bitwise_xor`.".format(self.name)
        )

    def bitwise_or(self: Any, x: Tensor, y: Tensor) -> Tensor:
        """
        Compute the element-wise bitwise OR of two integer tensors.

        :param x: first input tensor
        :type x: Tensor
        :param y: second input tensor
        :type y: Tensor
        :return: element-wise bitwise OR of ``x`` and ``y``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `bitwise_or`.".format(self.name)
        )

    def any(self: Any, a: Tensor) -> Any:
        """
        Check whether any element of the input tensor evaluates to True.

        :param a: Input tensor
        :type a: Tensor
        :return: True if any element is True, False otherwise
        :rtype: Any
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `any`.".format(self.name)
        )

    def arange(
        self: Any, start: int, stop: Optional[int] = None, step: int = 1
    ) -> Tensor:
        """
        Values are generated within the half-open interval [start, stop)

        :param start: start index
        :type start: int
        :param stop: end index, defaults to None
        :type stop: Optional[int], optional
        :param step: steps, defaults to 1
        :type step: Optional[int], optional
        :return: 1D tensor of evenly spaced values in ``[start, stop)``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `arange`.".format(self.name)
        )

    def solve(self: Any, A: Tensor, b: Tensor, **kws: Any) -> Tensor:
        """
        Solve the linear system Ax=b and return the solution x.

        :param A: The multiplied matrix.
        :type A: Tensor
        :param b: The resulted matrix.
        :type b: Tensor
        :return: The solution of the linear system.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `solve`.".format(self.name)
        )

    def special_jv(self: Any, v: int, z: Tensor, M: int) -> Tensor:
        """
        Special function: Bessel function of the first kind.

        :param v: The order of the Bessel function.
        :type v: int
        :param z: The argument of the Bessel function.
        :type z: Tensor
        :return: The value of the Bessel function [J_0, ...J_{v-1}(z)].
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `special_jv`.".format(self.name)
        )

    def special_ive(self: Any, v: int, x: Tensor, M: int) -> Tensor:
        """Return the scaled modified-Bessel sequence for a non-negative argument."""
        raise NotImplementedError(
            "Backend '{}' has not implemented special_ive.".format(self.name)
        )

    def searchsorted(self: Any, a: Tensor, v: Tensor, side: str = "left") -> Tensor:
        """
        Find indices where elements should be inserted to maintain order.

        :param a: input array sorted in ascending order
        :type a: Tensor
        :param v: value to inserted
        :type v: Tensor
        :param side:  If `left`, the index of the first suitable location found is given.
            If `right`, return the last such index.
            If there is no suitable index, return either 0 or N (where N is the length of a),
            defaults to "left"
        :type side: str, optional
        :return: Array of insertion points with the same shape as v, or an integer if v is a scalar.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `searchsorted`.".format(self.name)
        )

    def tree_map(self: Any, f: Callable[..., Any], *pytrees: Any) -> Any:
        """
        Return the new tree map with multiple arg function ``f`` through pytrees.

        Backend pytree utilities.

        For the NumPy/CuPy fallback, TensorCircuit uses a pure Python implementation
        designed to match JAX jax.tree_util semantics for supported containers:
        None is an empty pytree, dict and defaultdict keys are traversed in sorted
        order (OrderedDict preserves insertion order), namedtuple types are
        distinguished from plain tuples, and tree_map requires matching tree
        structure.  OrderedDict and defaultdict round-trip correctly with their
        respective type, key order, and ``default_factory`` preserved.

        Other backends may follow their native tree utility semantics instead. In
        particular, TensorFlow tf.nest treats None as a leaf, and PyTorch
        torch.utils._pytree preserves dict insertion order rather than JAX's sorted
        dict-key order. Therefore corner cases involving None, dict insertion order,
        or mixed namedtuple/tuple structures may differ across backends.

        Example:
            JAX/NumPy-style mapping over ``{"b": 2, "a": 1}`` and ``{"a": 10, "b": 20}``
            pairs leaves by sorted keys, yielding ``{"a": 11, "b": 22}``.

            PyTorch-native flattening may pair leaves by insertion order, which can
            yield backend-specific results for the same inputs.

        :param f: The function
        :type f: Callable[..., Any]
        :param pytrees: inputs as any python structure
        :type pytrees: Any
        :return: The new tree map with the same structure but different values.
        :rtype: Any
        """
        return _pure_tree_map(f, *pytrees)

    def tree_flatten(self: Any, pytree: Any) -> Tuple[Any, Any]:
        """
        Flatten python structure to 1D list

        :param pytree: python structure to be flattened
        :type pytree: Any
        :return: The 1D list of flattened structure and treedef
            which can be used for later unflatten
        :rtype: Tuple[Any, Any]
        """
        return _pure_tree_flatten(pytree)

    def tree_unflatten(self: Any, treedef: Any, leaves: Any) -> Any:
        """
        Pack 1D list to pytree defined via ``treedef``

        :param treedef: Def of pytree structure, the second return from ``tree_flatten``
        :type treedef: Any
        :param leaves: the 1D list of flattened data structure
        :type leaves: Any
        :return: Packed pytree
        :rtype: Any
        """
        return _pure_tree_unflatten(treedef, leaves)

    def to_dlpack(self: Any, a: Tensor) -> Any:
        """
        Transform the tensor ``a`` as a dlpack capsule

        :param a: tensor to export
        :type a: Tensor
        :return: dlpack capsule sharing ``a``'s storage
        :rtype: Any
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `to_dlpack`.".format(self.name)
        )

    def from_dlpack(self: Any, a: Any) -> Tensor:
        """
        Transform a dlpack capsule to a tensor

        :param a: the dlpack capsule
        :type a: Any
        :return: tensor sharing the capsule's storage
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `from_dlpack`.".format(self.name)
        )

    # TODO(@refraction-ray): omit numpy implementation of dlpack for now
    # their convention is not consistent with other ML libs and requires a rather high version
    # https://github.com/numpy/numpy/issues/19013
    # complex dlpack may still have issues across various backends

    def set_random_state(
        self: Any, seed: Optional[int] = None, get_only: bool = False
    ) -> Any:
        """
        Set the random state attached to the backend.

        :param seed: the random seed, defaults to be None
        :type seed: Optional[int], optional
        :param get_only: If set to be true, only get the random state in return
            instead of setting the state on the backend
        :type get_only: bool, defaults to be False
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `set_random_state`.".format(self.name)
        )

    def get_random_state(self: Any, seed: Optional[int] = None) -> Any:
        """
        Get the backend specific random state object.

        :param seed: The random seed for the generator, defaults to None
        :type seed: Optional[int], optional
        :return: the backend specific random state object
        :rtype: Any
        """
        return self.set_random_state(seed, True)

    def random_split(self: Any, key: Any) -> Tuple[Any, Any]:
        """
        A jax like split API, but it doesn't split the key generator for other backends.
        It is just for a consistent interface of random code;
        make sure you know what the function actually does.
        This function is mainly a utility to write backend agnostic code instead of doing magic things.

        :param key: The random state/key to be split
        :type key: Any
        :return: A pair of random states/keys
        :rtype: Tuple[Any, Any]
        """
        return key, key

    # Though try hard, the current random API abstraction may not be perfect when with nested jit or vmap
    # so keep every random function a direct status parameters in case for development.

    def implicit_randn(
        self: Any,
        shape: Union[int, Sequence[int]] = 1,
        mean: float = 0,
        stddev: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        """
        Call the random normal function with the random state management behind the scene.

        :param shape: The shape of the output tensor, defaults to 1
        :type shape: Union[int, Sequence[int]], optional
        :param mean: The mean of the normal distribution, defaults to 0
        :type mean: float, optional
        :param stddev: The standard deviation of the normal distribution, defaults to 1
        :type stddev: float, optional
        :param dtype: The real data type of the output tensor, defaults to None (global rdtypestr)
        :type dtype: Optional[str], optional
        :return: Samples from the normal distribution
        :rtype: Tensor
        """
        g = getattr(self, "g", None)
        if g is None:
            self.set_random_state()
            g = getattr(self, "g", None)
        r = self.stateful_randn(g, shape, mean, stddev, dtype)
        return r

    def stateful_randn(
        self: Any,
        g: Any,
        shape: Union[int, Sequence[int]] = 1,
        mean: float = 0,
        stddev: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        """
        Sample from a normal distribution with the given random state.

        :param self: The backend object
        :type self: Any
        :param g: stateful register for each package
        :type g: Any
        :param shape: shape of output sampling tensor
        :type shape: Union[int, Sequence[int]]
        :param mean: The mean of the normal distribution, defaults to 0
        :type mean: float, optional
        :param stddev: The standard deviation of the normal distribution, defaults to 1
        :type stddev: float, optional
        :param dtype: only real data type is supported, "32" or "64", defaults to None (global rdtypestr)
        :type dtype: Optional[str], optional
        :return: Samples from the normal distribution
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `stateful_randn`.".format(self.name)
        )

    def implicit_randu(
        self: Any,
        shape: Union[int, Sequence[int]] = 1,
        low: float = 0,
        high: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        """
        Call the uniform random function with the random state management behind the scene.

        :param shape: The shape of the output tensor, defaults to 1
        :type shape: Union[int, Sequence[int]], optional
        :param low: The lower bound of the uniform distribution, defaults to 0
        :type low: float, optional
        :param high: The upper bound of the uniform distribution, defaults to 1
        :type high: float, optional
        :param dtype: The real data type of the output tensor, defaults to None (global rdtypestr)
        :type dtype: Optional[str], optional
        :return: Samples from the uniform distribution
        :rtype: Tensor
        """
        g = getattr(self, "g", None)
        if g is None:
            self.set_random_state()
            g = getattr(self, "g", None)
        r = self.stateful_randu(g, shape, low, high, dtype)
        return r

    def stateful_randu(
        self: Any,
        g: Any,
        shape: Union[int, Sequence[int]] = 1,
        low: float = 0,
        high: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        """
        Uniform random sampler from ``low`` to ``high``.

        :param g: stateful register for each package
        :type g: Any
        :param shape: shape of output sampling tensor, defaults to 1
        :type shape: Union[int, Sequence[int]], optional
        :param low: The lower bound of the uniform distribution, defaults to 0
        :type low: float, optional
        :param high: The upper bound of the uniform distribution, defaults to 1
        :type high: float, optional
        :param dtype: only real data type is supported, "32" or "64", defaults to None (global rdtypestr)
        :type dtype: Optional[str], optional
        :return: Samples from the uniform distribution
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `stateful_randu`.".format(self.name)
        )

    def implicit_randc(
        self: Any,
        a: Union[int, Sequence[int], Tensor],
        shape: Union[int, Sequence[int]],
        p: Optional[Union[Sequence[float], Tensor]] = None,
    ) -> Tensor:
        """
        Categorical random sampler with internally managed random state.
        See :py:meth:`stateful_randc` for the precision caveat with long float32 ``p``.

        :param a: The possible options
        :type a: Union[int, Sequence[int], Tensor]
        :param shape: Sampling output shape
        :type shape: Union[int, Sequence[int]]
        :param p: probability for each option in a, defaults to None, as equal probability distribution
        :type p: Optional[Union[Sequence[float], Tensor]], optional
        :return: Samples from the categorical distribution
        :rtype: Tensor
        """
        g = getattr(self, "g", None)
        if g is None:
            self.set_random_state()
            g = getattr(self, "g", None)
        r = self.stateful_randc(g, a, shape, p)
        return r

    def stateful_randc(
        self: Any,
        g: Any,
        a: Union[int, Sequence[int], Tensor],
        shape: Union[int, Sequence[int]],
        p: Optional[Union[Sequence[float], Tensor]] = None,
    ) -> Tensor:
        """
        Categorical random sampler with given random state.

        Except on the NumPy backend, sampling with ``p`` relies on a cumulative distribution
        in the precision of ``p``. For a long float32 ``p`` (beyond about ``2**16`` options),
        outcome frequencies become visibly biased and small-probability options may be
        unreachable. Use :py:meth:`probability_sample` for such distributions and gather
        the options from the returned indices.

        :param g: stateful register for each package
        :type g: Any
        :param a: The possible options
        :type a: Union[int, Sequence[int], Tensor]
        :param shape: Sampling output shape
        :type shape: Union[int, Sequence[int]]
        :param p: probability for each option in a, defaults to None, as equal probability distribution
        :type p: Optional[Union[Sequence[float], Tensor]], optional
        :return: Samples from the categorical distribution
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `stateful_randc`.".format(self.name)
        )

    def probability_sample(
        self: Any, shots: int, p: Tensor, status: Optional[Tensor] = None, g: Any = None
    ) -> Tensor:
        """
        Drawn ``shots`` samples from probability distribution p, given the external randomness
        determined by uniform distributed ``status`` tensor or backend random generator ``g``.
        This method is similar with ``stateful_randc``, but it supports ``status`` beyond ``g``,
        which is convenient when jit or vmap

        :param shots: Number of samples to draw with replacement
        :type shots: int
        :param p: prbability vector
        :type p: Tensor
        :param status: external randomness as a tensor with each element drawn uniformly from [0, 1],
            shape ``[shots]`` or ``[shots, 2]``, defaults to None.
            With shape ``[shots]``, one uniform number per shot resolves outcome probabilities
            only up to the precision of ``p.dtype``, which visibly biases float32 sampling
            beyond about ``2**20`` outcomes.
            With shape ``[shots, 2]`` and more than ``2**12`` outcomes, the two numbers select
            a block and then an outcome within it, which stays accurate in float32.
            When ``status`` is None, the suitable shape is drawn internally.
        :type status: Optional[Tensor], optional
        :param g: backend random genrator, defaults to None
        :type g: Any, optional
        :return: The drawn sample as an int tensor
        :rtype: Tensor
        """
        p = p / self.sum(p)
        n = self.shape_tuple(p)[0]
        dtype = self.dtype(p)
        if status is not None:
            status = self.convert_to_tensor(status)
        else:
            shape = [shots] if dtype == "float64" or n <= 4096 else [shots, 2]
            if g is not None:
                status = self.stateful_randu(g, shape=shape, dtype=dtype)
            else:
                status = self.implicit_randu(shape=shape, dtype=dtype)
        status = self.cast(status, dtype)
        ss = self.shape_tuple(status)
        if len(ss) == 2 and ss[1] == 2 and n > 4096:
            # power-of-two blocks so that each level resolves at most about 2**12
            # outcomes (sqrt(n) per level beyond 2**24) within float32 precision
            bits = (n - 1).bit_length()
            m = 1 << min((bits + 1) // 2, bits - 12)
            nb = -(-n // m)
            if nb * m > n:
                p = self.concat([p, self.zeros([nb * m - n], dtype=dtype)])
            p_cuml = self.cumsum(self.reshape(p, [nb, m]), axis=1)
            b_mass = p_cuml[:, -1]
            b_cuml = self.cumsum(b_mass)
            b = self.searchsorted(b_cuml, b_cuml[-1] * (1 - status[:, 0]))
            r = self.gather1d(b_mass, b) * (1 - status[:, 1])
            p_cuml = self.reshape(p_cuml, [-1])
            ind = b * m
            step = m // 2
            while step >= 1:
                cand = ind + step
                ind = self.where(self.gather1d(p_cuml, cand - 1) < r, cand, ind)
                step //= 2
        else:
            if len(ss) == 2 and ss[1] == 2:
                status = status[:, 0]
            p_cuml = self.cumsum(p)
            r = p_cuml[-1] * (1 - status)
            ind = self.searchsorted(p_cuml, r)
        a = self.arange(n)
        res = self.gather1d(a, ind)
        return res

    def gather1d(self: Any, operand: Tensor, indices: Tensor) -> Tensor:
        """
        Return ``operand[indices]``, both ``operand`` and ``indices`` are rank-1 tensor.

        :param operand: rank-1 tensor
        :type operand: Tensor
        :param indices: rank-1 tensor with int dtype
        :type indices: Tensor
        :return: ``operand[indices]``
        :rtype: Tensor
        """
        return operand[indices]

    def gather(self: Any, operand: Tensor, indices: Tensor, axis: int = 0) -> Tensor:
        """
        Select slices along one axis, preserving their order and duplicates.

        The output shape is ``operand.shape[:axis] + indices.shape +
        operand.shape[axis + 1:]`` after normalizing a negative axis.
        Scalar indices remove the selected axis; empty indices produce an
        empty output. All operand batch dimensions share the same indices;
        use ``vmap`` for paired batches of operands and indices.

        The result retains the operand's dtype and device. Gradients with
        respect to the operand accumulate at repeated indices. The operation
        supports JIT with a static axis on backends that support compilation.

        :param operand: tensor of rank at least one
        :type operand: Tensor
        :param indices: int32 or int64 tensor of any rank on the operand's device;
            entries must lie in ``[0, operand.shape[axis])``
        :type indices: Tensor
        :param axis: axis to select, in ``[-operand.ndim, operand.ndim)``
        :type axis: int
        :return: selected slices with the index dimensions inserted at ``axis``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `gather`.".format(self.name)
        )

    def scatter(
        self: Any,
        operand: Tensor,
        indices: Tensor,
        updates: Tensor,
        mode: str = "update",
    ) -> Tensor:
        """
        Equivalent to ``operand[indices] = updates`` with mode="update".
        Also supports mode="add" and mode="sub".
        Roughly equivalent to ``tf.tensor_scatter_nd_update``.

        :param operand: The tensor to be updated.
        :type operand: Tensor
        :param indices: The indices to update.
            Expected shape: (batch_dims..., index_depth), where index_depth <= rank(operand).
        :type indices: Tensor
        :param updates: The updates to apply.
            Expected shape: (batch_dims...,) + operand.shape[index_depth:].
        :type updates: Tensor
        :param mode: The update mode, "update", "add" or "sub", defaults to "update".
        :type mode: str, optional
        :return: The updated tensor.
        :rtype: Tensor
        """
        # only tested on scalar update for now, as the general XLA scatter syntax is too complicated
        # https://www.tensorflow.org/xla/operation_semantics?hl=en#scatter
        raise NotImplementedError(
            "Backend '{}' has not implemented `scatter`.".format(self.name)
        )

    def coo_sparse_matrix(
        self: Any, indices: Tensor, values: Tensor, shape: Tensor
    ) -> Tensor:
        """
        Generate the coo format sparse matrix from indices and values,
        which is the only sparse format supported in different ML backends.

        :param indices: shape [n, 2] for n non zero values in the returned matrix
        :type indices: Tensor
        :param values: shape [n]
        :type values: Tensor
        :param shape: Tuple[int, ...]
        :type shape: Tensor
        :return: the COO sparse matrix
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `coo`.".format(self.name)
        )

    def coo_sparse_matrix_from_numpy(self: Any, a: Tensor) -> Tensor:
        """
        Generate the coo format sparse matrix from scipy coo sparse matrix.

        :param a: Scipy coo format sparse matrix
        :type a: Tensor
        :return: SparseTensor in backend format
        :rtype: Tensor
        """
        return self.coo_sparse_matrix(
            indices=np.array([a.row, a.col]).T,
            values=a.data,
            shape=a.shape,
        )

    def csr_sparse_matrix(
        self: Any, indptr: Tensor, indices: Tensor, values: Tensor, shape: Tensor
    ) -> Tensor:
        """
        Generate the csr format sparse matrix from row pointers, column indices and values.

        :param indptr: shape [m + 1] row pointers for an [m, k] matrix
        :type indptr: Tensor
        :param indices: shape [n] column indices for n stored values
        :type indices: Tensor
        :param values: shape [n]
        :type values: Tensor
        :param shape: Tuple[int, ...]
        :type shape: Tensor
        :return: the CSR sparse matrix
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `csr_sparse_matrix`.".format(self.name)
        )

    def csr_sparse_matrix_from_numpy(self: Any, a: Tensor) -> Tensor:
        """
        Generate the csr format sparse matrix from scipy csr sparse matrix.

        :param a: Scipy csr format sparse matrix
        :type a: Tensor
        :return: CSR sparse matrix in backend format
        :rtype: Tensor
        """
        return self.csr_sparse_matrix(
            indptr=a.indptr, indices=a.indices, values=a.data, shape=a.shape
        )

    def sparse_dense_matmul(
        self: Any,
        sp_a: Tensor,
        b: Tensor,
    ) -> Tensor:
        """
        A sparse matrix multiplies a dense matrix.

        :param sp_a: a sparse matrix
        :type sp_a: Tensor
        :param b: a dense matrix
        :type b: Tensor
        :return: dense matrix
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `sparse_dense_matmul`.".format(self.name)
        )

    def sparse_csr_from_coo(self: Any, coo: Tensor, strict: bool = False) -> Tensor:
        """
        transform a coo matrix to a csr matrix

        :param coo: a coo matrix
        :type coo: Tensor
        :param strict: whether to enforce the transform, defaults to False,
            corresponding to return the coo matrix if there is no implementation for specific backend.
        :type strict: bool, optional
        :return: a csr matrix
        :rtype: Tensor
        """
        if strict:
            raise NotImplementedError(
                "Backend '{}' has not implemented `sparse_csr_from_coo`.".format(
                    self.name
                )
            )
        return coo

    def to_dense(self: Any, sp_a: Tensor) -> Tensor:
        """
        Convert a sparse matrix to dense tensor.

        :param sp_a: a sparse matrix
        :type sp_a: Tensor
        :return: the resulted dense matrix
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `to_dense`.".format(self.name)
        )

    def is_sparse(self: Any, a: Tensor) -> bool:
        """
        Determine whether the type of input ``a`` is  ``sparse``.

        :param a: input matrix ``a``
        :type a: Tensor
        :return: a bool indicating whether the matrix ``a`` is sparse
        :rtype: bool
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `is_sparse`.".format(self.name)
        )

    def sparse_dense_trace(self: Any, sp: Tensor, dense: Tensor) -> Tensor:
        """
        Return the trace of the product of a sparse and a dense matrix.

        :param sp: Sparse matrix with shape (m, n).
        :param dense: Dense matrix with shape (n, m).
        :return: Scalar trace, without conjugation of either matrix.
        """
        return self.trace(sp @ dense)

    def device(self: Any, a: Tensor) -> str:
        """
        get the universal device str for the tensor, in the format of tf

        :param a: the tensor
        :type a: Tensor
        :return: device str where the tensor lives on
        :rtype: str
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `device`.".format(self.name)
        )

    def device_move(self: Any, a: Tensor, dev: Any) -> Tensor:
        """
        move tensor ``a`` to device ``dev``

        :param a: the tensor
        :type a: Tensor
        :param dev: device str or device obj in corresponding backend
        :type dev: Any
        :return: the tensor on new device
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `device_move`.".format(self.name)
        )

    def repeat(self: Any, a: Any, repeats: Any, axis: Optional[int] = None) -> Any:
        """
        Repeat elements of an array.

        :param a: Input tensor
        :type a: Tensor
        :param repeats: The number of repetitions for each element.
        :type repeats: Tensor or int
        :param axis: The axis along which to repeat values.
        :type axis: Optional[int]
        :return: Output tensor which has the same shape as a, except along the given axis.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `repeat`.".format(self.name)
        )

    def popc(self: Any, a: Any) -> Any:
        """
        Return the number of 1-bits in the binary representation of input ``a``.

        :param a: Input tensor, integer type
        :type a: Tensor
        :return: Element-wise popcount of ``a``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `popc`.".format(self.name)
        )

    def _dev2str(self: Any, dev: Any) -> str:
        """
        device object to universal dev str

        :param dev: device object
        :type dev: Any
        :return: dev str
        :rtype: str
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `_dev2str`.".format(self.name)
        )

    def _str2dev(self: Any, str_: str) -> Any:
        """
        device object to universal dev str

        :param str_: dev str
        :type str_: str
        :return: device object
        :rtype: Any
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `_str2dev`.".format(self.name)
        )

    def cond(
        self: Any,
        pred: bool,
        true_fun: Callable[[], Tensor],
        false_fun: Callable[[], Tensor],
    ) -> Tensor:
        """
        The native cond for XLA compiling, wrapper for ``tf.cond`` and limited functionality of ``jax.lax.cond``.

        :param pred: boolean predicate selecting which branch to run
        :type pred: bool
        :param true_fun: zero-argument callable executed when ``pred`` is True
        :type true_fun: Callable[[], Tensor]
        :param false_fun: zero-argument callable executed when ``pred`` is False
        :type false_fun: Callable[[], Tensor]
        :return: the tensor returned by the selected branch
        :rtype: Tensor
        """
        # possibly the most weird thing introduced in the backend :(
        raise NotImplementedError(
            "Backend '{}' has not implemented `cond`.".format(self.name)
        )

    def where(
        self: Any,
        condition: Tensor,
        x: Optional[Tensor] = None,
        y: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Return a tensor of elements selected from either x or y, depending on condition.

        :param condition: Where True, yield x, otherwise yield y.
        :type condition: Tensor (bool)
        :param x: Values from which to choose when condition is True.
        :type x: Tensor
        :param y: Values from which to choose when condition is False.
        :type y: Tensor
        :return: A tensor with elements from x where condition is True, and y otherwise.
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `where`.".format(self.name)
        )

    def switch(
        self: Any, index: Tensor, branches: Sequence[Callable[[], Tensor]]
    ) -> Tensor:
        """
        ``branches[index]()``

        :param index: scalar integer index selecting the branch
        :type index: Tensor
        :param branches: sequence of zero-argument callables, one of which is invoked
        :type branches: Sequence[Callable[[], Tensor]]
        :return: the tensor returned by ``branches[index]()``
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `switch`.".format(self.name)
        )

    def scan(
        self: Any, f: Callable[[Tensor, Tensor], Tensor], xs: Tensor, init: Tensor
    ) -> Tensor:
        # use restricted f as tensorflow
        """
        This API follows ``tf.scan`` covention,
        i.e. no ys supported as jax

        :param f: scan step function mapping ``(carry, x)`` to the new carry (no ``y`` output, unlike jax)
        :type f: Callable[Tuple[Tensor, Tensor], Tensor]
        :param xs: values scanned over along the leading axis
        :type xs: Tensor
        :param init: initial carry value
        :type init: Tensor
        :return: the final carry after scanning over ``xs``
        :rtype: Tensor
        """
        carry = init
        # Check if `xs` is a PyTree (tuple or list) of arrays.
        if isinstance(xs, (tuple, list)):
            for x_slice_tuple in zip(*xs):
                # x_slice_tuple will be (k_elems[i], j_elems[i]) at each step.
                carry = f(carry, x_slice_tuple)
        else:
            # If xs is a single array, iterate normally.
            for x in xs:
                carry = f(carry, x)

        return carry

    def jaxy_scan(
        self: Any, f: Callable[[Tensor, Tensor], Tensor], init: Tensor, xs: Tensor
    ) -> Tensor:
        """
        This API follows jax scan style. TF use plain for loop

        :param f: step function mapping ``(carry, x)`` to ``(new_carry, y)``
        :type f: Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]
        :param init: initial carry value
        :type init: Tensor
        :param xs: scanned-over values along the leading axis; may be a single array or a
            tuple/list of arrays scanned in lockstep
        :type xs: Tensor
        :raises ValueError: if ``xs`` is None
        :return: ``(final_carry, stacked_outputs)`` where ``stacked_outputs`` stacks the ``y``
            from each step
        :rtype: Tuple[Tensor, Tensor]
        """
        if xs is None:
            raise ValueError("Either xs or length must be provided.")
        if xs is not None:
            length = len(xs)
        carry, outputs_to_stack = init, []
        for i in range(length):
            if isinstance(xs, (tuple, list)):
                x = [ele[i] for ele in xs]
            else:
                x = xs[i]
            new_carry, y = f(carry, x)
            carry = new_carry
            outputs_to_stack.append(y)
        return carry, self.stack(outputs_to_stack)

    def stop_gradient(self: Any, a: Tensor) -> Tensor:
        """
        Stop backpropagation from ``a``.

        :param a: tensor whose gradient flow is to be blocked
        :type a: Tensor
        :return: a tensor equal to ``a`` in value but detached from the autodiff graph
        :rtype: Tensor
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `stop_gradient`.".format(self.name)
        )

    def grad(
        self: Any,
        f: Callable[..., Any],
        argnums: Union[int, Sequence[int]] = 0,
        has_aux: bool = False,
    ) -> Callable[..., Any]:
        """
        Return the function which is the grad function of input ``f``.

        :Example:

        .. code-block:: python

            f = lambda x, y: x**2 + 2*y
            g = tc.backend.grad(f)
            g(tc.num_to_tensor(1), tc.num_to_tensor(2))  # 2
            g = tc.backend.grad(f, argnums=(0, 1))
            g(tc.num_to_tensor(1), tc.num_to_tensor(2))  # (2, 2)

        :param f: the function to be differentiated
        :type f: Callable[..., Any]
        :param argnums: the position of args in ``f`` that are to be differentiated, defaults to be 0
        :type argnums: Union[int, Sequence[int]], optional
        :param has_aux: whether ``f`` returns a ``(value, aux)`` pair with the
            auxiliary data carried through differentiation, defaults to False
        :type has_aux: bool, optional
        :return: the grad function of ``f`` with the same set of arguments as ``f``
        :rtype: Callable[..., Any]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `grad`.".format(self.name)
        )

    def value_and_grad(
        self: Any,
        f: Callable[..., Any],
        argnums: Union[int, Sequence[int]] = 0,
        has_aux: bool = False,
    ) -> Callable[..., Tuple[Any, Any]]:
        """
        Return the function which returns the value and grad of ``f``.

        :Example:

        .. code-block:: python

            f = lambda x, y: x**2 + 2*y
            g = tc.backend.value_and_grad(f)
            g(tc.num_to_tensor(1), tc.num_to_tensor(2))  # (5, 2)
            g = tc.backend.value_and_grad(f, argnums=(0, 1))
            g(tc.num_to_tensor(1), tc.num_to_tensor(2))  # (5, (2, 2))

        :param f: the function to be differentiated
        :type f: Callable[..., Any]
        :param argnums: the position of args in ``f`` that are to be differentiated, defaults to be 0
        :type argnums: Union[int, Sequence[int]], optional
        :param has_aux: whether ``f`` returns a ``(value, aux)`` pair with the
            auxiliary data carried through differentiation, defaults to False
        :type has_aux: bool, optional
        :return: the value and grad function of ``f`` with the same set of arguments as ``f``
        :rtype: Callable[..., Tuple[Any, Any]]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `value_and_grad`.".format(self.name)
        )

    def jvp(
        self: Any,
        f: Callable[..., Any],
        inputs: Union[Tensor, Sequence[Tensor]],
        v: Union[Tensor, Sequence[Tensor]],
    ) -> Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]:
        """
        Function that computes a (forward-mode) Jacobian-vector product of ``f``.
        Strictly speaking, this function is value_and_jvp.

        :param f: The function to compute jvp
        :type f: Callable[..., Any]
        :param inputs: input for ``f``
        :type inputs: Union[Tensor, Sequence[Tensor]]
        :param v: tangents
        :type v: Union[Tensor, Sequence[Tensor]]
        :return: (``f(*inputs)``, jvp_tensor), where jvp_tensor is the same shape as the output of ``f``
        :rtype: Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `jvp`.".format(self.name)
        )

    def vjp(
        self: Any,
        f: Callable[..., Any],
        inputs: Union[Tensor, Sequence[Tensor]],
        v: Union[Tensor, Sequence[Tensor]],
    ) -> Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]:
        """
        Function that computes the dot product between a vector v and the Jacobian
        of the given function at the point given by the inputs. (reverse mode AD relevant)
        Strictly speaking, this function is value_and_vjp.

        :param f: the function to carry out vjp calculation
        :type f: Callable[..., Any]
        :param inputs: input for ``f``
        :type inputs: Union[Tensor, Sequence[Tensor]]
        :param v: value vector or gradient from downstream in reverse mode AD
            the same shape as return of function ``f``
        :type v: Union[Tensor, Sequence[Tensor]]
        :return: (``f(*inputs)``, vjp_tensor), where vjp_tensor is the same shape as inputs
        :rtype: Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `vjp`.".format(self.name)
        )

    def jacfwd(
        self: Any, f: Callable[..., Any], argnums: Union[int, Sequence[int]] = 0
    ) -> Tensor:
        """
        Compute the Jacobian of ``f`` using the forward mode AD.

        :param f: the function whose Jacobian is required
        :type f: Callable[..., Any]
        :param argnums: the position of the arg as Jacobian input, defaults to 0
        :type argnums: Union[int, Sequence[int]], optional
        :return: outer tuple for input args, inner tuple for outputs
        :rtype: Tensor
        """
        # TODO(@refraction-ray): support pytree for input and output
        jvp1 = return_partial(self.jvp, return_argnums=1)
        if isinstance(argnums, int):
            argnums = (argnums,)

        def _transform(t: Tensor, input_shape: List[int]) -> Tensor:
            output_shape = list(self.shape_tuple(t))[1:]
            t = self.reshape(t, [t.shape[0], -1])
            t = self.transpose(t)
            t = self.reshape(t, output_shape + input_shape)
            return t

        def wrapper(*args: Any, **kws: Any) -> Any:
            jjs = []
            for argnum in argnums:  # type: ignore

                def pf(arg: Tensor, position: int = argnum) -> Any:
                    selected_args = list(args)
                    selected_args[position] = arg
                    return f(*selected_args, **kws)

                arg = args[argnum]
                tangents = self.reshape(
                    self.eye(self.sizen(arg), dtype=arg.dtype),
                    [-1] + list(self.shape_tuple(arg)),
                )
                jj = self.vmap(jvp1, vectorized_argnums=2)(pf, (arg,), (tangents,))
                jj = self.tree_map(
                    partial(
                        _transform, input_shape=list(self.shape_tuple(args[argnum]))
                    ),
                    jj,
                )
                jjs.append(jj)
            if len(jjs) == 1:
                return jjs[0]
            return tuple(jjs)

        return wrapper

    def jacrev(
        self: Any, f: Callable[..., Any], argnums: Union[int, Sequence[int]] = 0
    ) -> Tensor:
        """
        Compute the Jacobian of ``f`` using reverse mode AD.

        For complex-valued ``f``, the result follows the backend ``vjp``
        convention: the TensorFlow and PyTorch results are the complex
        conjugate of the JAX result. For holomorphic ``f``, the JAX result
        equals the ``jacfwd`` result.

        :param f: The function whose Jacobian is required
        :type f: Callable[..., Any]
        :param argnums: the position of the arg as Jacobian input, defaults to 0
        :type argnums: Union[int, Sequence[int]], optional
        :return: outer tuple for output, inner tuple for input args
        :rtype: Tensor
        """
        # not that stable API
        vjp1 = return_partial(self.vjp, return_argnums=1)
        if isinstance(argnums, int):
            argnums = (argnums,)

        def wrapper(*args: Any, **kws: Any) -> Any:
            selected = tuple(sorted({range(len(args))[i] for i in argnums}))

            def pf(*differentiated: Any) -> Any:
                selected_args = list(args)
                for i, value in zip(selected, differentiated):
                    selected_args[i] = value
                return f(*selected_args, **kws)

            values = f(*args, **kws)  # TODO(@refraction-ray): any way to save this?
            collect = tuple
            if isinstance(values, list):
                values = tuple(values)
                collect = list  # type: ignore
            elif not isinstance(values, tuple):
                values = tuple([values])

                def _first(x: Sequence[Any]) -> Any:
                    return x[0]

                collect = _first  # type: ignore

            jjs = []
            for k in range(len(values)):
                jj = self.vmap(vjp1, vectorized_argnums=2)(
                    pf,
                    tuple(args[i] for i in selected),
                    collect(
                        [
                            (
                                self.reshape(
                                    self.eye(self.sizen(v), dtype=v.dtype),
                                    [-1] + list(self.shape_tuple(v)),
                                )
                                if i == k
                                else self.reshape(
                                    self.zeros(
                                        [self.sizen(values[k]), self.sizen(v)],
                                        dtype=v.dtype,
                                    ),
                                    [-1] + list(self.shape_tuple(v)),
                                )
                            )
                            for i, v in enumerate(values)
                        ]
                    ),
                )
                jj = self.tree_map(
                    lambda _: self.reshape(
                        _,
                        list(self.shape_tuple(values[k]))
                        + list(self.shape_tuple(_))[1:],
                    ),
                    jj,
                )
                jj = list(jj)
                if len(jj) == 1:
                    jj = jj[0]
                jjs.append(jj)
            if len(jjs) == 1:
                return jjs[0]
            return tuple(jjs)

        return wrapper

    jacbwd = jacrev

    def hessian(
        self: Any, f: Callable[..., Any], argnums: Union[int, Sequence[int]] = 0
    ) -> Tensor:
        # different by conjugate for tf and jax backend
        # tensorflow native hessian use naive for loop
        # idealy fwd over rev is the best choice, but this combination fails on tensorflow backend
        # (solved via commit abe771eff somehow)
        # original error with complains like: AttributeError: 'IndexedSlices' object has no attribute '_id'
        return self.jacfwd(self.jacrev(f, argnums=argnums), argnums=argnums)

    def jit(
        self: Any,
        f: Callable[..., Any],
        static_argnums: Optional[Union[int, Sequence[int]]] = None,
        jit_compile: Optional[bool] = None,
        **kws: Any,
    ) -> Callable[..., Any]:
        """
        Return the jitted version of function ``f``.

        :param f: function to be jitted
        :type f: Callable[..., Any]
        :param static_argnums: index of args that doesn't regarded as tensor,
            only work for jax backend
        :type static_argnums: Optional[Union[int, Sequence[int]]], defaults to None
        :param jit_compile: whether open XLA compilation, only works for tensorflow backend,
            defaults False since several ops has no XLA correspondence
        :type jit_compile: bool
        :return: jitted version of ``f``
        :rtype: Callable[..., Any]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `jit`.".format(self.name)
        )

    def vmap(
        self: Any,
        f: Callable[..., Any],
        vectorized_argnums: Union[int, Sequence[int]] = 0,
    ) -> Any:
        """
        Return the vectorized map or batched version of ``f`` on the first extra axis.
        The general interface supports ``f`` with multiple arguments and broadcast in the fist dimension.

        :param f: function to be broadcasted.
        :type f: Callable[..., Any]
        :param vectorized_argnums: the args to be vectorized,
            these arguments should share the same batch shape in the fist dimension
        :type vectorized_argnums: Union[int, Sequence[int]], defaults to 0
        :return: vmap version of ``f``
        :rtype: Any
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `vmap`.".format(self.name)
        )

    def vectorized_value_and_grad(
        self: Any,
        f: Callable[..., Any],
        argnums: Union[int, Sequence[int]] = 0,
        vectorized_argnums: Union[int, Sequence[int]] = 0,
        has_aux: bool = False,
    ) -> Callable[..., Tuple[Any, Any]]:
        """
        Return the VVAG function of ``f``. The inputs for ``f`` is (args[0], args[1], args[2], ...),
        and the output of ``f`` is a scalar. Suppose VVAG(f) is a function with inputs in the form
        (vargs[0], args[1], args[2], ...), where vagrs[0] has one extra dimension than args[0] in the first axis
        and consistent with args[0] in shape for remaining dimensions, i.e. shape(vargs[0]) = [batch] + shape(args[0]).
        (We only cover cases where ``vectorized_argnums`` defaults to 0 here for demonstration).
        VVAG(f) returns a tuple as a value tensor with shape [batch, 1] and a gradient tuple with shape:
        ([batch]+shape(args[argnum]) for argnum in argnums). The gradient for argnums=k is defined as

        .. math::

            g^k = \\frac{\\partial \\sum_{i\\in batch} f(vargs[0][i], args[1], ...)}{\\partial args[k]}

        Therefore, if argnums=0, the gradient is reduced to

        .. math::

            g^0_i = \\frac{\\partial f(vargs[0][i])}{\\partial vargs[0][i]}

        , which is specifically suitable for batched VQE optimization, where args[0] is the circuit parameters.

        And if argnums=1, the gradient is like

        .. math::
            g^1_i = \\frac{\\partial \\sum_j f(vargs[0][j], args[1])}{\\partial args[1][i]}

        , which is suitable for quantum machine learning scenarios, where ``f`` is the loss function,
        args[0] corresponds to the input data and args[1] corresponds to the weights in the QML model.

        :param f: the scalar function to differentiate
        :type f: Callable[..., Any]
        :param argnums: index/indices of arguments to differentiate with respect to, defaults to 0
        :type argnums: Union[int, Sequence[int]], optional
        :param vectorized_argnums: the args to be vectorized, these arguments should share the same batch shape
            in the fist dimension
        :type vectorized_argnums: Union[int, Sequence[int]], defaults to 0
        :return: a vectorized function returning ``(value, grad)`` tuples over the batch
        :rtype: Callable[..., Tuple[Any, Any]]
        """
        raise NotImplementedError(
            "Backend '{}' has not implemented `vectorized_value_and_grad`.".format(
                self.name
            )
        )

    def __repr__(self: Any) -> str:
        return self.name + "_backend"  # type: ignore

    __str__ = __repr__
