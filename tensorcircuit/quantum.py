"""
Quantum state and operator class backend by tensornetwork
"""

# pylint: disable=invalid-name

import logging
import math
import warnings
from functools import partial, reduce
from operator import mul, or_
from collections import Counter
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import tensornetwork as tn
from scipy.sparse import csr_matrix
from tensornetwork.network_components import AbstractNode, CopyNode, Edge, Node, connect
from tensornetwork.network_operations import (
    copy,
    remove_node,
)

from .cons import (
    backend,
    contractor,
    dtypestr,
    get_backend,
    get_subgraph_dangling,
    idtypestr,
    npdtype,
    rdtypestr,
    _ALPHABET,
)
from .gates import num_to_tensor
from .utils import arg_alias

Tensor = Any
Graph = Any

logger = logging.getLogger(__name__)

# Note the first version of part of this file is adapted from source code of tensornetwork: (Apache2)
# https://github.com/google/TensorNetwork/blob/master/tensornetwork/quantum/quantum.py
# For the reason of adoption instead of direct import: see https://github.com/google/TensorNetwork/issues/950


class LinearOperator:
    """
    Lightweight linear-operator wrapper for matrix-free matrix-vector products.

    :param shape: Operator shape.
    :type shape: Sequence[int]
    :param matvec: Function implementing ``A @ v``.
    :type matvec: Callable[[Tensor], Tensor]
    :param dtype: Optional operator dtype.
    :type dtype: Any, optional
    """

    def __init__(
        self,
        shape: Sequence[int],
        matvec: Callable[[Tensor], Tensor],
        dtype: Any = None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self._matvec = matvec

    def matvec(self, vector: Tensor) -> Tensor:
        """
        Apply the operator to one vector.

        :param vector: Input vector.
        :type vector: Tensor
        :return: Matrix-vector product.
        :rtype: Tensor
        """
        return self._matvec(vector)

    def __matmul__(self, vector: Tensor) -> Tensor:
        return self.matvec(vector)

    def __call__(self, vector: Tensor) -> Tensor:
        return self.matvec(vector)


def _sparse_matvec_format(operator: Tensor) -> Tensor:
    """
    Convert a sparse matrix to the faster matvec format of the current backend.
    """
    if backend.name == "tensorflow":
        # COO is the only sparse format
        return operator
    if backend.name == "jax":
        import jax
        from jax.experimental.sparse import BCOO, BCSR

        if not isinstance(operator, (BCOO, BCSR)):
            return operator
        if isinstance(operator.data, jax.core.Tracer):
            # the placement is unknown while tracing; use the default platform
            platform = jax.default_backend()
        else:
            platform = backend.device(operator.data).split(":")[0]
        if platform == "cpu":
            # jax>=0.10 lowers BCSR matvec to a dedicated CPU kernel, several times
            # faster than the generic BCOO lowering
            if isinstance(operator, BCSR):
                return operator
            return backend.sparse_csr_from_coo(operator)
        # on GPU the cuSPARSE BCSR path is much slower than BCOO
        return operator.to_bcoo() if isinstance(operator, BCSR) else operator
    # scipy, torch: CSR matvec is several times faster than COO
    return backend.sparse_csr_from_coo(operator)


def aslinearoperator(
    operator: Any, shape: Optional[Sequence[int]] = None, dtype: Any = None
) -> LinearOperator:
    """
    Convert a dense matrix, sparse matrix, or MVP callable to a linear operator.

    MVP callables must implement ``matvec(vector) -> A @ vector``. When a bare
    callable is supplied, ``shape`` must be provided because callables do not
    carry matrix metadata.

    :param operator: Dense matrix, sparse matrix, existing ``LinearOperator``, or MVP callable.
    :type operator: Any
    :param shape: Optional operator shape. Required for bare callables.
    :type shape: Sequence[int], optional
    :param dtype: Optional operator dtype.
    :type dtype: Any, optional
    :return: Linear operator.
    :rtype: LinearOperator
    """
    if isinstance(operator, LinearOperator):
        return operator

    if hasattr(operator, "matvec"):
        operator_shape = shape if shape is not None else operator.shape
        operator_dtype = (
            dtype if dtype is not None else getattr(operator, "dtype", None)
        )
        return LinearOperator(operator_shape, operator.matvec, dtype=operator_dtype)

    if callable(operator):
        operator_shape = (
            shape if shape is not None else getattr(operator, "shape", None)
        )
        if operator_shape is None:
            raise ValueError("shape is required when converting an MVP callable.")
        operator_dtype = (
            dtype if dtype is not None else getattr(operator, "dtype", None)
        )
        return LinearOperator(operator_shape, operator, dtype=operator_dtype)

    operator_shape = shape if shape is not None else operator.shape
    operator_dtype = dtype if dtype is not None else getattr(operator, "dtype", None)

    if backend.is_sparse(operator):
        sparse_operator = _sparse_matvec_format(operator)

        def sparse_matvec(vector: Tensor) -> Tensor:
            return backend.sparse_dense_matmul(sparse_operator, vector)

        return LinearOperator(operator_shape, sparse_matvec, dtype=operator_dtype)

    def dense_matvec(vector: Tensor) -> Tensor:
        return backend.matvec(operator, vector)

    return LinearOperator(operator_shape, dense_matvec, dtype=operator_dtype)


def get_all_nodes(edges: Iterable[Edge]) -> List[Node]:
    """Return the set of nodes connected to edges."""
    return list(
        dict.fromkeys(
            node
            for edge in edges
            for node in (edge.node1, edge.node2)
            if node is not None
        )
    )


def onehot_d_tensor(_k: Union[int, Tensor], d: int = 2) -> Tensor:
    """
    Construct a one-hot vector (or matrix) of local dimension ``d``.

    :param _k: index or indices to set as 1. Can be an int or a backend Tensor.
    :type _k: int or Tensor
    :param d: local dimension (number of categories), defaults to 2
    :type d: int, optional
    :return: one-hot encoded vector (shape [d]) or matrix (shape [len(_k), d])
    :rtype: Tensor
    """
    if isinstance(_k, int):
        vec = backend.one_hot(_k, d)
    else:
        _k = backend.convert_to_tensor(_k)
        vec = backend.one_hot(backend.cast(_k, "int32"), d)
    return backend.cast(vec, dtypestr)


_LABEL_CODES = np.array([ord(ch) for ch in _ALPHABET], dtype=np.uint32)
# int8 digit of each code point below 256, -1 for characters out of 0-9A-Za-z
_LABEL_DIGITS = np.full(256, -1, dtype=np.int8)
_LABEL_DIGITS[_LABEL_CODES] = np.arange(len(_ALPHABET))
_LABEL_DIGITS[[ord(ch) for ch in _ALPHABET.lower()]] = np.arange(len(_ALPHABET))
# labels are encoded in chunks to bound the temporary digit and code arrays
_LABEL_CHUNK = 2**14


def _check_label_dim(dim: int) -> None:
    if dim > 36:
        raise NotImplementedError(
            f"String basis label supports d<=36 (0-9A-Z). Got dim={dim}. "
            "Use an integer array/tensor of length n instead."
        )


def _decode_basis_label(label: str, n: int, dim: int) -> List[int]:
    """
    Decode a string basis label into a list of integer digits.

    The label is interpreted in base-``dim`` using characters ``0-9A-Z``.
    Only dimensions up to 36 are supported.

    :param label: basis label string, e.g. "010" or "A9F"
    :type label: str
    :param n: number of sites (expected length of the label)
    :type n: int
    :param dim: local dimension (2 <= dim <= 36)
    :type dim: int
    :return: list of integer digits of length ``n``, each in ``[0, dim-1]``
    :rtype: List[int]

    :raises NotImplementedError: if ``dim > 36``
    :raises ValueError: if the label length mismatches ``n``,
                        or contains invalid/out-of-range characters
    """
    return _decode_basis_labels([label], n, dim)[0].tolist()  # type: ignore


def _decode_basis_labels(labels: Sequence[str], n: int, dim: int) -> Tensor:
    """
    Vectorized :py:func:`_decode_basis_label` for many labels, case-insensitive.

    :param labels: basis label strings, each of length ``n``
    :type labels: Sequence[str]
    :param n: number of sites
    :type n: int
    :param dim: local dimension (2 <= dim <= 36)
    :type dim: int
    :return: digits in shape ``[len(labels), n]``
    :rtype: np.ndarray
    """
    _check_label_dim(dim)
    arr = np.asarray(labels, dtype=str).reshape([-1])
    lengths = np.char.str_len(arr)
    if np.any(lengths != n):
        bad = int(lengths[np.argmax(lengths != n)])
        raise ValueError(f"Basis label length mismatch: expect {n}, got {bad}")
    width = max(n, 1)
    codes = arr.astype(f"U{width}", copy=False).view(np.uint32).reshape([-1, width])
    digits = np.empty([codes.shape[0], n], dtype=np.int8)
    # column-wise lookups keep the intp index temporaries small
    for j in range(n):
        digits[:, j] = np.take(_LABEL_DIGITS, codes[:, j], mode="clip")
    if np.any(digits < 0):
        i, j = np.argwhere(digits < 0)[0]
        raise ValueError(
            f"Invalid character '{arr[i][j]}' in basis label (allowed 0-9A-Z)."
        )
    if np.any(digits >= dim):
        i, j = np.argwhere(digits >= dim)[0]
        raise ValueError(
            f"Digit '{_ALPHABET[digits[i, j]]}' (= {digits[i, j]}) "
            f"out of range for base-d with dim={dim}."
        )
    return digits


def _encode_basis_labels(states: Tensor, n: int, dim: int) -> List[str]:
    """
    Encode basis states as base-``dim`` label strings (0-9A-Z) on the host.

    :param states: linear basis indices in shape ``[m]``
        or per-site digits in shape ``[m, n]``
    :type states: np.ndarray
    :param n: number of sites
    :type n: int
    :param dim: local dimension (2 <= dim <= 36)
    :type dim: int
    :return: ``m`` label strings of length ``n``
    :rtype: List[str]
    """
    _check_label_dim(dim)
    states = np.asarray(states)
    powers = dim ** np.arange(n - 1, -1, -1, dtype=np.int64)
    width = max(n, 1)
    labels: List[str] = []
    for start in range(0, states.shape[0], _LABEL_CHUNK):
        block = states[start : start + _LABEL_CHUNK]
        digits = block if block.ndim == 2 else block[:, None] // powers % dim
        codes = np.zeros([digits.shape[0], width], dtype=np.uint32)
        codes[:, :n] = _LABEL_CODES[digits.astype(np.int64)]
        labels += codes.view(f"U{width}").reshape([-1]).tolist()
    return labels


def _infer_num_sites(D: int, dim: int) -> int:
    """
    Infer the number of sites (n) from a Hilbert space dimension D
    and local dimension d, assuming D = d**n.

    :param D: total Hilbert space dimension (int)
    :param dim: local dimension per site (int)
    :return: n such that D == d**n
    :raises ValueError: if D is not an exact power of d
    """
    if not (isinstance(D, int) and D > 0):
        raise ValueError(f"D must be a positive integer, got {D}")
    if not (isinstance(dim, int) and dim >= 2):
        raise ValueError(f"d must be an integer >= 2, got {dim}")

    tmp, n = D, 0
    while tmp % dim == 0 and tmp > 1:
        tmp //= dim
        n += 1
    if tmp != 1:
        raise ValueError(f"Dimension {D} is not a power of local dim {dim}")
    return n


def _resolve_subsystem(
    n: int,
    subsystem_to_keep: Optional[Sequence[int]] = None,
    subsystems_to_trace_out: Optional[Sequence[int]] = None,
    *,
    name: str = "subsystem",
) -> Tuple[List[int], List[int]]:
    """
    Resolve a subsystem specification into explicit ``(keep, traceout)`` lists.

    Exactly one of ``subsystem_to_keep`` / ``subsystems_to_trace_out`` must be
    provided; the other is inferred as the complement within ``range(n)``.
    Both returned lists cover ``range(n)`` with no overlap and no duplicates.

    :param n: total number of sites
    :param subsystem_to_keep: sites to keep (user-supplied order preserved)
    :param subsystems_to_trace_out: sites to trace out
    :param name: function name for error messages
    :return: ``(keep, traceout)`` as plain ``list[int]``
    """
    if subsystem_to_keep is not None and subsystems_to_trace_out is not None:
        raise ValueError(
            f"{name}: specify only one of `subsystem_to_keep` or "
            f"`subsystems_to_trace_out`, not both"
        )
    if subsystem_to_keep is None and subsystems_to_trace_out is None:
        raise ValueError(
            f"{name}: must specify one of `subsystem_to_keep` or "
            f"`subsystems_to_trace_out`"
        )

    def _validate(indices: Sequence[int], label: str) -> List[int]:
        out = list(indices)
        seen = set()
        for i in out:
            if not isinstance(i, (int, np.integer)) or i < 0 or i >= n:
                raise ValueError(f"{name}: {label} index {i} is out of range [0, {n})")
            if i in seen:
                raise ValueError(f"{name}: {label} index {i} is duplicated")
            seen.add(i)
        return out

    if subsystem_to_keep is not None:
        keep = _validate(subsystem_to_keep, "subsystem_to_keep")
        keep_set = set(keep)
        traceout = [i for i in range(n) if i not in keep_set]
    else:
        traceout = _validate(subsystems_to_trace_out, "subsystems_to_trace_out")  # type: ignore
        traceout_set = set(traceout)
        keep = [i for i in range(n) if i not in traceout_set]
    return keep, traceout


def _resolve_cut_or_subsystem(
    n: int,
    cut: Union[int, List[int], Tuple[int, ...], None] = None,
    subsystem_to_keep: Optional[Sequence[int]] = None,
    subsystems_to_trace_out: Optional[Sequence[int]] = None,
    *,
    name: str = "subsystem",
) -> List[int]:
    """
    Bridge the legacy ``cut`` argument and the dual ``subsystem_to_keep`` /
    ``subsystems_to_trace_out`` arguments, returning the resolved trace-out list.

    ``cut`` is the legacy trace-out specification (``int`` means
    ``list(range(cut))``, i.e. ``[0, cut)``; a sequence is the explicit site
    list). The new ``subsystem_to_keep`` / ``subsystems_to_trace_out`` arguments
    take precedence when given alongside ``cut`` (a ``UserWarning`` is emitted
    and ``cut`` is ignored) so that silent overrides cannot hide a typo.
    """
    has_new = subsystem_to_keep is not None or subsystems_to_trace_out is not None
    if cut is not None and has_new:
        warnings.warn(
            f"{name}: both the legacy `cut` argument and the new "
            f"`subsystem_to_keep`/`subsystems_to_trace_out` were given; "
            f"the new arguments take precedence and `cut` is ignored",
            UserWarning,
            stacklevel=3,
        )
        _, traceout = _resolve_subsystem(
            n, subsystem_to_keep, subsystems_to_trace_out, name=name
        )
        return traceout
    if cut is not None:
        if isinstance(cut, (list, tuple, set)):
            legacy_traceout = list(cut)
        else:
            legacy_traceout = list(range(int(cut)))
        _, traceout = _resolve_subsystem(n, None, legacy_traceout, name=name)
        return traceout
    _, traceout = _resolve_subsystem(
        n, subsystem_to_keep, subsystems_to_trace_out, name=name
    )
    return traceout


def _resolve_keep_or_subsystem(
    n: int,
    legacy_keep: Optional[Sequence[int]] = None,
    subsystem_to_keep: Optional[Sequence[int]] = None,
    subsystems_to_trace_out: Optional[Sequence[int]] = None,
    *,
    name: str = "subsystem",
) -> List[int]:
    """
    Bridge a legacy ``keep``-semantic argument and the dual
    ``subsystem_to_keep`` / ``subsystems_to_trace_out`` arguments, returning the
    resolved keep list.

    ``legacy_keep`` is the legacy specification of the sites to **keep** (e.g. the
    ``cut`` argument of ``StabilizerCircuit.entanglement_entropy`` or the ``sub``
    argument of ``entropy_shadow``, both of which name the kept subsystem). The
    new ``subsystem_to_keep`` / ``subsystems_to_trace_out`` arguments take
    precedence when given alongside ``legacy_keep`` (a ``UserWarning`` is emitted
    and ``legacy_keep`` is ignored) so that silent overrides cannot hide a typo.
    If all of ``legacy_keep``, ``subsystem_to_keep`` and
    ``subsystems_to_trace_out`` are ``None``, the full system is kept (returns
    ``list(range(n))``), matching the legacy ``None`` default of the keep-semantic
    callers.
    """
    has_new = subsystem_to_keep is not None or subsystems_to_trace_out is not None
    if legacy_keep is not None and has_new:
        warnings.warn(
            f"{name}: both the legacy keep argument and the new "
            f"`subsystem_to_keep`/`subsystems_to_trace_out` were given; "
            f"the new arguments take precedence and the legacy argument is ignored",
            UserWarning,
            stacklevel=3,
        )
        keep, _ = _resolve_subsystem(
            n, subsystem_to_keep, subsystems_to_trace_out, name=name
        )
        return keep
    if legacy_keep is not None:
        keep, _ = _resolve_subsystem(n, list(legacy_keep), None, name=name)
        return keep
    if has_new:
        keep, _ = _resolve_subsystem(
            n, subsystem_to_keep, subsystems_to_trace_out, name=name
        )
        return keep
    return list(range(n))


def _reachable(nodes: List[AbstractNode]) -> List[AbstractNode]:
    if not nodes:
        raise ValueError("Reachable requires at least 1 node.")
    node_que = []
    node_que.extend(nodes)
    seen_nodes = []
    seen_set = set()
    discovered = set(nodes)
    i = 0
    while i < len(node_que):
        node = node_que[i]
        if node not in seen_set:
            seen_nodes.append(node)
            seen_set.add(node)
        for e in sorted(node.edges, key=id):  # Sort edges by id for deterministic order
            for n in sorted([n for n in e.get_nodes() if n is not None], key=id):
                if n not in discovered:
                    node_que.append(n)
                    discovered.add(n)
        i += 1
    return sorted(seen_nodes, key=lambda node: getattr(node, "_stable_id_", -1))


def reachable(
    inputs: Union[AbstractNode, Iterable[AbstractNode], Edge, Iterable[Edge]],
) -> List[AbstractNode]:
    """Computes all nodes reachable from `node` or `edge.node1` by connected edges.

    Args:
        inputs: A `AbstractNode`/`Edge` or collection of `AbstractNodes`/`Edges`

    Returns:
        A list of `AbstractNode` objects that can be reached from `node`
        via connected edges.

    Raises:
        TypeError: If inputs contains other then `Edge` or `Node`.
    """
    if isinstance(inputs, AbstractNode):
        inputs = [inputs]
    if isinstance(inputs, Edge):
        inputs = [inputs.node1]

    processed_inputs: Dict[AbstractNode, None] = {}
    for inp in inputs:
        if isinstance(inp, AbstractNode):
            processed_inputs[inp] = None
        elif isinstance(inp, Edge):
            processed_inputs[inp.node1] = None
        else:
            raise TypeError(
                f"input to `reachable` has to be an iterable of "
                f"Nodes or Edges, got {type(inp)} instead."
            )
    return _reachable(list(processed_inputs))


# Edge ordering convention: out_edges first, in_edges second.


def quantum_constructor(
    out_edges: Sequence[Edge],
    in_edges: Sequence[Edge],
    ref_nodes: Optional[Collection[AbstractNode]] = None,
    ignore_edges: Optional[Collection[Edge]] = None,
) -> "QuOperator":
    """
    Constructs an appropriately specialized QuOperator.
    If there are no edges, creates a QuScalar. If the are only output (input)
    edges, creates a QuVector (QuAdjointVector). Otherwise creates a QuOperator.

    :Example:

    .. code-block:: python

        def show_attributes(op):
            print(f"op.is_scalar() \t\t-> {op.is_scalar()}")
            print(f"op.is_vector() \t\t-> {op.is_vector()}")
            print(f"op.is_adjoint_vector() \t-> {op.is_adjoint_vector()}")
            print(f"len(op.out_edges) \t-> {len(op.out_edges)}")
            print(f"len(op.in_edges) \t-> {len(op.in_edges)}")

    >>> psi_node = tn.Node(np.random.rand(2, 2))
    >>>
    >>> op = qu.quantum_constructor([psi_node[0]], [psi_node[1]])
    >>> show_attributes(op)
    op.is_scalar()          -> False
    op.is_vector()          -> False
    op.is_adjoint_vector()  -> False
    len(op.out_edges)       -> 1
    len(op.in_edges)        -> 1
    >>> # psi_node[0] -> op.out_edges[0]
    >>> # psi_node[1] -> op.in_edges[0]

    >>> op = qu.quantum_constructor([psi_node[0], psi_node[1]], [])
    >>> show_attributes(op)
    op.is_scalar()          -> False
    op.is_vector()          -> True
    op.is_adjoint_vector()  -> False
    len(op.out_edges)       -> 2
    len(op.in_edges)        -> 0
    >>> # psi_node[0] -> op.out_edges[0]
    >>> # psi_node[1] -> op.out_edges[1]

    >>> op = qu.quantum_constructor([], [psi_node[0], psi_node[1]])
    >>> show_attributes(op)
    op.is_scalar()          -> False
    op.is_vector()          -> False
    op.is_adjoint_vector()  -> True
    len(op.out_edges)       -> 0
    len(op.in_edges)        -> 2
    >>> # psi_node[0] -> op.in_edges[0]
    >>> # psi_node[1] -> op.in_edges[1]

    :param out_edges: A list of output edges.
    :type out_edges: Sequence[Edge]
    :param in_edges: A list of input edges.
    :type in_edges: Sequence[Edge]
    :param ref_nodes: Reference nodes for the tensor network (needed if there is a.
        scalar component).
    :type ref_nodes: Optional[Collection[AbstractNode]], optional
    :param ignore_edges: Edges to ignore when checking the dimensionality of the
        tensor network.
    :type ignore_edges: Optional[Collection[Edge]], optional
    :return: The new created QuOperator object.
    :rtype: QuOperator
    """
    if len(out_edges) == 0 and len(in_edges) == 0:
        return QuScalar(ref_nodes, ignore_edges)  # type: ignore
    if len(out_edges) == 0:
        return QuAdjointVector(in_edges, ref_nodes, ignore_edges)
    if len(in_edges) == 0:
        return QuVector(out_edges, ref_nodes, ignore_edges)
    return QuOperator(out_edges, in_edges, ref_nodes, ignore_edges)


def identity(
    space: Sequence[int],
    dtype: Any = None,
) -> "QuOperator":
    """
    Construct a 'QuOperator' representing the identity on a given space.
    Internally, this is done by constructing 'CopyNode's for each edge, with
    dimension according to 'space'.

    :Example:

    >>> E = qu.identity((2, 3, 4))
    >>> float(E.trace().eval())
    24.0

    >>> tensor = np.random.rand(2, 2)
    >>> psi = qu.QuVector.from_tensor(tensor)
    >>> E = qu.identity((2, 2))
    >>> psi.eval()
    array([[0.03964233, 0.99298281],
           [0.38564989, 0.00950596]])
    >>> (E @ psi).eval()
    array([[0.03964233, 0.99298281],
           [0.38564989, 0.00950596]])
    >>>
    >>> (psi.adjoint() @ E @ psi).eval()
    array(1.13640257)
    >>> psi.norm().eval()
    array(1.13640257)

    :param space: A sequence of integers for the dimensions of the tensor product
        factors of the space (the edges in the tensor network).
    :type space: Sequence[int]
    :param dtype: The data type by np.* (for conversion to dense). defaults None to tc dtype.
    :type dtype: Any type
    :return: The desired identity operator.
    :rtype: QuOperator
    """
    if dtype is None:
        dtype = npdtype
    nodes = [CopyNode(2, d, dtype=dtype) for d in space]
    out_edges = [n[0] for n in nodes]
    in_edges = [n[1] for n in nodes]
    return quantum_constructor(out_edges, in_edges)


def check_spaces(edges_1: Sequence[Edge], edges_2: Sequence[Edge]) -> None:
    """
    Check the vector spaces represented by two lists of edges are compatible.
    The number of edges must be the same and the dimensions of each pair of edges
    must match. Otherwise, an exception is raised.

    :param edges_1: List of edges representing a many-body Hilbert space.
    :type edges_1: Sequence[Edge]
    :param edges_2: List of edges representing a many-body Hilbert space.
    :type edges_2: Sequence[Edge]

    :raises ValueError: Hilbert-space mismatch: "Cannot connect {} subsystems with {} subsystems", or
        "Input dimension {} != output dimension {}."
    """
    if len(edges_1) != len(edges_2):
        raise ValueError(
            "Hilbert-space mismatch: Cannot connect {} subsystems "
            "with {} subsystems.".format(len(edges_1), len(edges_2))
        )

    for i, (e1, e2) in enumerate(zip(edges_1, edges_2)):
        if e1.dimension != e2.dimension:
            raise ValueError(
                "Hilbert-space mismatch on subsystems {}: Input "
                "dimension {} != output dimension {}.".format(
                    i, e1.dimension, e2.dimension
                )
            )


def eliminate_identities(nodes: Collection[AbstractNode]) -> Tuple[dict, dict]:  # type: ignore
    """
    Eliminates any connected CopyNodes that are identity matrices.
    This will modify the network represented by `nodes`.
    Only identities that are connected to other nodes are eliminated.

    :param nodes: Collection of nodes to search.
    :type nodes: Collection[AbstractNode]
    :return: The Dictionary mapping remaining Nodes to any replacements, Dictionary specifying all dangling-edge
        replacements.
    :rtype: Dict[Union[CopyNode, AbstractNode], Union[Node, AbstractNode]], Dict[Edge, Edge]
    """
    nodes_dict = {}
    dangling_edges_dict = {}
    for n in nodes:
        if (
            isinstance(n, CopyNode)
            and n.get_rank() == 2
            and not (n[0].is_dangling() and n[1].is_dangling())
        ):
            old_edges = [n[0], n[1]]
            _, new_edges = remove_node(n)
            if 0 in new_edges and 1 in new_edges:
                e = connect(new_edges[0], new_edges[1])
            elif 0 in new_edges:  # 1 was dangling
                dangling_edges_dict[old_edges[1]] = new_edges[0]
            elif 1 in new_edges:  # 0 was dangling
                dangling_edges_dict[old_edges[0]] = new_edges[1]
            else:
                # Trace of identity, so replace with a scalar node!
                d = n.get_dimension(0)
                # NOTE: Assume CopyNodes have numpy dtypes.
                nodes_dict[n] = Node(np.array(d, dtype=n.dtype))
        else:
            for e in n.get_all_dangling():
                dangling_edges_dict[e] = e
            nodes_dict[n] = n

    return nodes_dict, dangling_edges_dict


class QuOperator:
    """
    Represents a linear operator via a tensor network.
    To interpret a tensor network as a linear operator, some of the dangling
    edges must be designated as `out_edges` (output edges) and the rest as
    `in_edges` (input edges).
    Considered as a matrix, the `out_edges` represent the row index and the
    `in_edges` represent the column index.
    The (right) action of the operator on another then consists of connecting
    the `in_edges` of the first operator to the `out_edges` of the second.
    Can be used to do simple linear algebra with tensor networks.
    """

    __array_priority__ = 100.0  # for correct __rmul__ with scalar ndarrays

    def __init__(
        self,
        out_edges: Sequence[Edge],
        in_edges: Sequence[Edge],
        ref_nodes: Optional[Collection[AbstractNode]] = None,
        ignore_edges: Optional[Collection[Edge]] = None,
    ) -> None:
        """
        Creates a new `QuOperator` from a tensor network.
        This encapsulates an existing tensor network, interpreting it as a linear
        operator.
        The network is checked for consistency: All dangling edges must either be
        in `out_edges`, `in_edges`, or `ignore_edges`.

        :param out_edges: The edges of the network to be used as the output edges.
        :type out_edges: Sequence[Edge]
        :param in_edges: The edges of the network to be used as the input edges.
        :type in_edges: Sequence[Edge]
        :param ref_nodes: Nodes used to refer to parts of the tensor network that are
            not connected to any input or output edges (for example: a scalar
            factor).
        :type ref_nodes: Optional[Collection[AbstractNode]], optional
        :param ignore_edges: Optional collection of dangling edges to ignore when
            performing consistency checks.
        :type ignore_edges: Optional[Collection[Edge]], optional
        :raises ValueError: At least one reference node is required to specify a scalar. None provided!
        """
        # TODO: Decide whether the user must also supply all nodes involved.
        #       This would enable extra error checking and is probably clearer
        #       than `ref_nodes`.
        if len(in_edges) == 0 and len(out_edges) == 0 and not ref_nodes:
            raise ValueError(
                "At least one reference node is required to specify a "
                "scalar. None provided!"
            )
        self.out_edges = list(out_edges)
        self.in_edges = list(in_edges)
        self.ignore_edges = list(ignore_edges) if ignore_edges else list()
        self.ref_nodes = list(ref_nodes) if ref_nodes else list()
        self.check_network()

    @classmethod
    def from_tensor(
        cls,
        tensor: Tensor,
        out_axes: Optional[Sequence[int]] = None,
        in_axes: Optional[Sequence[int]] = None,
    ) -> "QuOperator":
        r"""
        Construct a `QuOperator` directly from a single tensor.
        This first wraps the tensor in a `Node`, then constructs the `QuOperator`
        from that `Node`.

        :Example:

        .. code-block:: python

            def show_attributes(op):
                print(f"op.is_scalar() \t\t-> {op.is_scalar()}")
                print(f"op.is_vector() \t\t-> {op.is_vector()}")
                print(f"op.is_adjoint_vector() \t-> {op.is_adjoint_vector()}")
                print(f"op.eval() \n{op.eval()}")

        >>> psi_tensor = np.random.rand(2, 2)
        >>> psi_tensor
        array([[0.27260127, 0.91401091],
               [0.06490953, 0.38653646]])
        >>> op = qu.QuOperator.from_tensor(psi_tensor, out_axes=[0], in_axes=[1])
        >>> show_attributes(op)
        op.is_scalar()          -> False
        op.is_vector()          -> False
        op.is_adjoint_vector()  -> False
        op.eval()
        [[0.27260127 0.91401091]
         [0.06490953 0.38653646]]

        :param tensor: The tensor.
        :type tensor: Tensor
        :param out_axes: The axis indices of `tensor` to use as `out_edges`.
        :type out_axes: Optional[Sequence[int]], optional
        :param in_axes: The axis indices of `tensor` to use as `in_edges`.
        :type in_axes: Optional[Sequence[int]], optional
        :return: The new operator.
        :rtype: QuOperator
        """
        nlegs = len(tensor.shape)
        if (out_axes is None) and (in_axes is None):
            out_axes = [i for i in range(int(nlegs / 2))]
            in_axes = [i for i in range(int(nlegs / 2), nlegs)]
        elif out_axes is None:
            out_axes = [i for i in range(nlegs) if i not in in_axes]  # type: ignore
        elif in_axes is None:
            in_axes = [i for i in range(nlegs) if i not in out_axes]
        n = Node(tensor)
        out_edges = [n[i] for i in out_axes]
        in_edges = [n[i] for i in in_axes]  # type: ignore
        return cls(out_edges, in_edges)

    @classmethod
    def from_local_tensor(
        cls,
        tensor: Tensor,
        space: Sequence[int],
        loc: Sequence[int],
        out_axes: Optional[Sequence[int]] = None,
        in_axes: Optional[Sequence[int]] = None,
    ) -> "QuOperator":
        nlegs = len(tensor.shape)
        if (out_axes is None) and (in_axes is None):
            out_axes = [i for i in range(int(nlegs / 2))]
            in_axes = [i for i in range(int(nlegs / 2), nlegs)]
        elif out_axes is None:
            out_axes = [i for i in range(nlegs) if i not in in_axes]  # type: ignore
        elif in_axes is None:
            in_axes = [i for i in range(nlegs) if i not in out_axes]
        localn = Node(tensor)
        out_edges = [localn[i] for i in out_axes]
        in_edges = [localn[i] for i in in_axes]  # type: ignore
        id_nodes = [
            CopyNode(2, d, dtype=npdtype) for i, d in enumerate(space) if i not in loc
        ]
        for n in id_nodes:
            out_edges.append(n[0])
            in_edges.append(n[1])

        return cls(out_edges, in_edges)

    @property
    def nodes(self) -> List[AbstractNode]:
        """All tensor-network nodes involved in the operator."""
        return reachable(get_all_nodes(self.out_edges + self.in_edges) + self.ref_nodes)  # type: ignore

    @property
    def in_space(self) -> List[int]:
        return [e.dimension for e in self.in_edges]

    @property
    def out_space(self) -> List[int]:
        return [e.dimension for e in self.out_edges]

    def is_scalar(self) -> bool:
        """
        Returns a bool indicating if QuOperator is a scalar.
        Examples can be found in the `QuOperator.from_tensor`.
        """
        return len(self.out_edges) == 0 and len(self.in_edges) == 0

    def is_vector(self) -> bool:
        """
        Returns a bool indicating if QuOperator is a vector.
        Examples can be found in the `QuOperator.from_tensor`.
        """
        return len(self.out_edges) > 0 and len(self.in_edges) == 0

    def is_adjoint_vector(self) -> bool:
        """
        Returns a bool indicating if QuOperator is an adjoint vector.
        Examples can be found in the `QuOperator.from_tensor`.
        """
        return len(self.out_edges) == 0 and len(self.in_edges) > 0

    def check_network(self) -> None:
        """
        Check that the network has the expected dimensionality.
        This checks that all input and output edges are dangling and that
        there are no other dangling edges (except any specified in
        `ignore_edges`). If not, an exception is raised.
        """
        for i, e in enumerate(self.out_edges):
            if not e.is_dangling():
                raise ValueError("Output edge {} is not dangling!".format(i))
        for i, e in enumerate(self.in_edges):
            if not e.is_dangling():
                raise ValueError("Input edge {} is not dangling!".format(i))
        for e in self.ignore_edges:
            if not e.is_dangling():
                raise ValueError(
                    "ignore_edges contains non-dangling edge: {}".format(str(e))
                )

        known_edges = set(self.in_edges) | set(self.out_edges) | set(self.ignore_edges)
        all_dangling_edges = get_subgraph_dangling(self.nodes)
        if known_edges != all_dangling_edges:
            raise ValueError(
                "The network includes unexpected dangling edges (that "
                "are not members of ignore_edges)."
            )

    def adjoint(self) -> "QuOperator":
        """
        The adjoint of the operator.
        This creates a new `QuOperator` with complex-conjugate copies of all
        tensors in the network and with the input and output edges switched.

        :return: The adjoint of the operator.
        :rtype: QuOperator
        """
        nodes_dict, edge_dict = copy(self.nodes, True)
        out_edges = [edge_dict[e] for e in self.in_edges]
        in_edges = [edge_dict[e] for e in self.out_edges]
        ref_nodes = [nodes_dict[n] for n in self.ref_nodes]
        ignore_edges = [edge_dict[e] for e in self.ignore_edges]
        return quantum_constructor(out_edges, in_edges, ref_nodes, ignore_edges)

    def copy(self) -> "QuOperator":
        """
        The deep copy of the operator.

        :return: The new copy of the operator.
        :rtype: QuOperator
        """
        nodes_dict, edge_dict = copy(self.nodes, False)
        out_edges = [edge_dict[e] for e in self.out_edges]
        in_edges = [edge_dict[e] for e in self.in_edges]
        ref_nodes = [nodes_dict[n] for n in self.ref_nodes]
        ignore_edges = [edge_dict[e] for e in self.ignore_edges]
        return quantum_constructor(out_edges, in_edges, ref_nodes, ignore_edges)

    def trace(self) -> "QuScalar":
        """
        The trace of the operator as a lazy ``QuScalar``; call ``.eval()``
        for a number.
        """
        return self.partial_trace(range(len(self.in_edges)))  # type: ignore[return-value]

    def norm(self) -> "QuScalar":
        """
        The squared Hilbert-Schmidt norm of the operator as a lazy
        ``QuScalar``; call ``.eval()`` for a number and take ``sqrt`` for the
        actual norm.
        """
        return (self.adjoint() @ self).trace()

    def partial_trace(
        self,
        subsystems_to_trace_out: Optional[Sequence[int]] = None,
        *,
        subsystem_to_keep: Optional[Sequence[int]] = None,
    ) -> "QuOperator":
        """
        The partial trace of the operator.
        Subsystems to trace out are supplied as indices, so that dangling edges
        are connected to each other as:
        `out_edges[i] ^ in_edges[i] for i in subsystems_to_trace_out`
        This does not modify the original network. The original ordering of the
        remaining subsystems is maintained.

        Exactly one of ``subsystems_to_trace_out`` (legacy, positional) or
        ``subsystem_to_keep`` must be given; the other is inferred as the
        complement over ``range(len(self.in_edges))``. Out-of-range and
        duplicate indices raise ``ValueError`` with the offending value.

        :param subsystems_to_trace_out: Indices of subsystems to trace out.
        :type subsystems_to_trace_out: Optional[Sequence[int]]
        :param subsystem_to_keep: Indices of subsystems to keep (complement is traced out).
            Mutually exclusive with ``subsystems_to_trace_out``.
        :type subsystem_to_keep: Optional[Sequence[int]]
        :return: A new QuOperator or QuScalar representing the result.
        :rtype: QuOperator
        """
        _, traceout = _resolve_subsystem(
            len(self.in_edges),
            subsystem_to_keep,
            subsystems_to_trace_out,
            name="partial_trace",
        )
        out_edges_trace = [self.out_edges[i] for i in traceout]
        in_edges_trace = [self.in_edges[i] for i in traceout]

        check_spaces(in_edges_trace, out_edges_trace)

        nodes_dict, edge_dict = copy(self.nodes, False)
        for e1, e2 in zip(out_edges_trace, in_edges_trace):
            edge_dict[e1] = edge_dict[e1] ^ edge_dict[e2]

        # get leftover edges in the original order
        out_edges_trace = set(out_edges_trace)  # type: ignore
        in_edges_trace = set(in_edges_trace)  # type: ignore
        out_edges = [edge_dict[e] for e in self.out_edges if e not in out_edges_trace]
        in_edges = [edge_dict[e] for e in self.in_edges if e not in in_edges_trace]
        ref_nodes = [n for _, n in nodes_dict.items()]
        ignore_edges = [edge_dict[e] for e in self.ignore_edges]

        return quantum_constructor(out_edges, in_edges, ref_nodes, ignore_edges)

    def __matmul__(self, other: Union["QuOperator", Tensor]) -> "QuOperator":
        """
        The action of this operator on another.
        Given `QuOperator`s `A` and `B`, produces a new `QuOperator` for `A @ B`,
        where `A @ B` means: "the action of A, as a linear operator, on B".
        Under the hood, this produces copies of the tensor networks defining `A`
        and `B` and then connects the copies by hooking up the `in_edges` of
        `A.copy()` to the `out_edges` of `B.copy()`.
        """
        if not isinstance(other, QuOperator):
            other = self.from_tensor(other)
        check_spaces(self.in_edges, other.out_edges)

        # Copy all nodes involved in the two operators.
        # We must do this separately for self and other, in case self and other
        # are defined via the same network components (e.g. if self === other).
        nodes_dict1, edges_dict1 = copy(self.nodes, False)
        nodes_dict2, edges_dict2 = copy(other.nodes, False)

        # connect edges to create network for the result
        for e1, e2 in zip(self.in_edges, other.out_edges):
            _ = edges_dict1[e1] ^ edges_dict2[e2]

        in_edges = [edges_dict2[e] for e in other.in_edges]
        out_edges = [edges_dict1[e] for e in self.out_edges]
        ref_nodes = [n for _, n in nodes_dict1.items()] + [
            n for _, n in nodes_dict2.items()
        ]
        ignore_edges = [edges_dict1[e] for e in self.ignore_edges] + [
            edges_dict2[e] for e in other.ignore_edges
        ]

        return quantum_constructor(out_edges, in_edges, ref_nodes, ignore_edges)

    def __rmatmul__(self, other: Union["QuOperator", Tensor]) -> "QuOperator":
        return self.__matmul__(other)

    def __mul__(self, other: Union["QuOperator", AbstractNode, Tensor]) -> "QuOperator":
        """
        Scalar multiplication of operators.
        Given two operators `A` and `B`, one of the which is a scalar (it has no
        input or output edges), `A * B` produces a new operator representing the
        scalar multiplication of `A` and `B`.
        For convenience, one of `A` or `B` may be a number or scalar-valued tensor
        or `Node` (it will automatically be wrapped in a `QuScalar`).
        Note: This is a special case of `tensor_product()`.
        """
        if not isinstance(other, QuOperator):
            if isinstance(other, AbstractNode):
                node = other
            else:
                node = Node(other)
            if node.shape:
                raise ValueError(
                    "Cannot perform elementwise multiplication by a "
                    "non-scalar tensor."
                )
            other = QuScalar([node])

        if self.is_scalar() or other.is_scalar():
            return self.tensor_product(other)

        raise ValueError(
            "Elementwise multiplication is only supported if at "
            "least one of the arguments is a scalar."
        )

    def __rmul__(
        self, other: Union["QuOperator", AbstractNode, Tensor]
    ) -> "QuOperator":
        """
        Scalar multiplication of operators.
        See `.__mul__()`.
        """
        return self.__mul__(other)

    def tensor_product(self, other: "QuOperator") -> "QuOperator":
        r"""
        Tensor product with another operator.
        Given two operators `A` and `B`, produces a new operator `AB` representing
        :math:`A \otimes B`. The `out_edges` (`in_edges`) of `AB` is simply the
        concatenation of the `out_edges` (`in_edges`) of `A.copy()` with that of
        `B.copy()`:
        `new_out_edges = [*out_edges_A_copy, *out_edges_B_copy]`
        `new_in_edges = [*in_edges_A_copy, *in_edges_B_copy]`

        :Example:

        >>> psi = qu.QuVector.from_tensor(np.random.rand(2, 2))
        >>> psi_psi = psi.tensor_product(psi)
        >>> len(psi_psi.subsystem_edges)
        4
        >>> float(psi_psi.norm().eval())
        2.9887872748523585
        >>> psi.norm().eval() ** 2
        2.9887872748523585

        :param other: The other operator (`B`).
        :type other: QuOperator
        :return: The result (`AB`).
        :rtype: QuOperator
        """
        nodes_dict1, edges_dict1 = copy(self.nodes, False)
        nodes_dict2, edges_dict2 = copy(other.nodes, False)

        in_edges = [edges_dict1[e] for e in self.in_edges] + [
            edges_dict2[e] for e in other.in_edges
        ]
        out_edges = [edges_dict1[e] for e in self.out_edges] + [
            edges_dict2[e] for e in other.out_edges
        ]
        ref_nodes = [n for _, n in nodes_dict1.items()] + [
            n for _, n in nodes_dict2.items()
        ]
        ignore_edges = [edges_dict1[e] for e in self.ignore_edges] + [
            edges_dict2[e] for e in other.ignore_edges
        ]

        return quantum_constructor(out_edges, in_edges, ref_nodes, ignore_edges)

    def __or__(self, other: "QuOperator") -> "QuOperator":
        """
        Tensor product of operators.
        Given two operators `A` and `B`, `A | B` produces a new operator representing the
        tensor product of `A` and `B`.
        """
        return self.tensor_product(other)

    def contract(
        self,
        final_edge_order: Optional[Sequence[Edge]] = None,
    ) -> "QuOperator":
        """
        Contract the tensor network in place.
        This modifies the tensor network representation of the operator (or vector,
        or scalar), reducing it to a single tensor, without changing the value.

        :param final_edge_order: Manually specify the axis ordering of the final tensor.
        :type final_edge_order: Optional[Sequence[Edge]], optional
        :return: The present object.
        :rtype: QuOperator
        """
        nodes_dict, dangling_edges_dict = eliminate_identities(self.nodes)
        self.in_edges = [dangling_edges_dict[e] for e in self.in_edges]
        self.out_edges = [dangling_edges_dict[e] for e in self.out_edges]
        self.ignore_edges = list(dangling_edges_dict[e] for e in self.ignore_edges)
        self.ref_nodes = list(nodes_dict[n] for n in self.ref_nodes if n in nodes_dict)
        self.check_network()
        if final_edge_order:
            final_edge_order = [dangling_edges_dict[e] for e in final_edge_order]
            self.ref_nodes = list(
                [contractor(self.nodes, output_edge_order=final_edge_order)]
            )
        else:
            self.ref_nodes = list([contractor(self.nodes, ignore_edge_order=True)])
        return self

    def eval(
        self,
        final_edge_order: Optional[Sequence[Edge]] = None,
    ) -> Tensor:
        """
        Contracts the tensor network in place and returns the final tensor.
        Note that this modifies the tensor network representing the operator.
        The default ordering for the axes of the final tensor is:
        `*out_edges, *in_edges`.
        If there are any "ignored" edges, their axes come first:
        `*ignored_edges, *out_edges, *in_edges`.

        :param final_edge_order: Manually specify the axis ordering of the final tensor.
            The default ordering is determined by `out_edges` and `in_edges` (see above).
        :type final_edge_order: Optional[Sequence[Edge]], optional
        :raises ValueError: Node count '{}' > 1 after contraction!
        :return: The final tensor representing the operator.
        :rtype: Tensor
        """
        if not final_edge_order:
            final_edge_order = list(self.ignore_edges) + self.out_edges + self.in_edges
        self.contract(final_edge_order)
        nodes = self.nodes
        if len(nodes) != 1:
            raise ValueError(
                "Node count '{}' > 1 after contraction!".format(len(nodes))
            )
        return list(nodes)[0].tensor

    def eval_matrix(self, final_edge_order: Optional[Sequence[Edge]] = None) -> Tensor:
        r"""
        Contracts the tensor network in place and returns the final tensor
        in two dimentional matrix.
        The default ordering for the axes of the final tensor is:
        (:math:`\prod` dimension of out_edges, :math:`\prod` dimension of in_edges)

        :param final_edge_order: Manually specify the axis ordering of the final tensor.
            The default ordering is determined by `out_edges` and `in_edges` (see above).
        :type final_edge_order: Optional[Sequence[Edge]], optional
        :raises ValueError: Node count '{}' > 1 after contraction!
        :return: The two-dimentional tensor representing the operator.
        :rtype: Tensor
        """
        t = self.eval(final_edge_order)
        shape1 = reduce(mul, [e.dimension for e in self.out_edges] + [1])
        shape2 = reduce(mul, [e.dimension for e in self.in_edges] + [1])
        return backend.reshape(t, [shape1, shape2])


class QuVector(QuOperator):
    """Represents a (column) vector via a tensor network."""

    def __init__(
        self,
        subsystem_edges: Sequence[Edge],
        ref_nodes: Optional[Collection[AbstractNode]] = None,
        ignore_edges: Optional[Collection[Edge]] = None,
    ) -> None:
        """
        Constructs a new `QuVector` from a tensor network.
        This encapsulates an existing tensor network, interpreting it as a (column) vector.

        :param subsystem_edges: The edges of the network to be used as the output edges.
        :type subsystem_edges: Sequence[Edge]
        :param ref_nodes: Nodes used to refer to parts of the tensor network that are
            not connected to any input or output edges (for example: a scalar factor).
        :type ref_nodes: Optional[Collection[AbstractNode]], optional
        :param ignore_edges: Optional collection of edges to ignore when performing consistency checks.
        :type ignore_edges: Optional[Collection[Edge]], optional
        """
        super().__init__(subsystem_edges, [], ref_nodes, ignore_edges)

    @classmethod
    def from_tensor(  # type: ignore
        cls,
        tensor: Tensor,
        subsystem_axes: Optional[Sequence[int]] = None,
    ) -> "QuVector":
        r"""
        Construct a `QuVector` directly from a single tensor.
        This first wraps the tensor in a `Node`, then constructs the `QuVector`
        from that `Node`.

        :Example:

        .. code-block:: python

            def show_attributes(op):
                print(f"op.is_scalar() \t\t-> {op.is_scalar()}")
                print(f"op.is_vector() \t\t-> {op.is_vector()}")
                print(f"op.is_adjoint_vector() \t-> {op.is_adjoint_vector()}")
                print(f"op.eval() \n{op.eval()}")

        >>> psi_tensor = np.random.rand(2, 2)
        >>> psi_tensor
        array([[0.27260127, 0.91401091],
               [0.06490953, 0.38653646]])
        >>> op = qu.QuVector.from_tensor(psi_tensor, [0, 1])
        >>> show_attributes(op)
        op.is_scalar()          -> False
        op.is_vector()          -> True
        op.is_adjoint_vector()  -> False
        op.eval()
        [[0.27260127 0.91401091]
         [0.06490953 0.38653646]]

        :param tensor: The tensor for constructing a "QuVector".
        :type tensor: Tensor
        :param subsystem_axes: Sequence of integer indices specifying the order in which
            to interpret the axes as subsystems (output edges). If not specified,
            the axes are taken in ascending order.
        :type subsystem_axes: Optional[Sequence[int]], optional
        :return: The new constructed QuVector from the given tensor.
        :rtype: QuVector
        """
        n = Node(tensor)
        if subsystem_axes is not None:
            subsystem_edges = [n[i] for i in subsystem_axes]
        else:
            subsystem_edges = n.get_all_edges()
        return cls(subsystem_edges)

    @property
    def subsystem_edges(self) -> List[Edge]:
        return self.out_edges

    @property
    def space(self) -> List[int]:
        return self.out_space

    def projector(self) -> "QuOperator":
        """
        The projector of the operator.
        The operator, as a linear operator, on the adjoint of the operator.

        Set :math:`A` is the operator in matrix form, then the projector of operator is defined as: :math:`A A^\\dagger`

        :return: The projector of the operator.
        :rtype: QuOperator
        """
        return self @ self.adjoint()

    def reduced_density(
        self,
        subsystems_to_trace_out: Optional[Sequence[int]] = None,
        *,
        subsystem_to_keep: Optional[Sequence[int]] = None,
    ) -> "QuOperator":
        """
        The reduced density of the operator.

        Set :math:`A` is the matrix of the operator, then the reduced density is defined as:

        .. math::

            \\mathrm{Tr}_{subsystems}(A A^\\dagger)

        Firstly, take the projector of the operator, then trace out the subsystems
        to trace out are supplied as indices, so that dangling edges are connected
        to each other as:
        `out_edges[i] ^ in_edges[i] for i in subsystems_to_trace_out`
        This does not modify the original network. The original ordering of the
        remaining subsystems is maintained.

        Exactly one of ``subsystems_to_trace_out`` (legacy, positional) or
        ``subsystem_to_keep`` must be given. See :meth:`QuOperator.partial_trace`
        for the resolution and validation semantics.

        :param subsystems_to_trace_out: Indices of subsystems to trace out.
        :type subsystems_to_trace_out: Optional[Sequence[int]]
        :param subsystem_to_keep: Indices of subsystems to keep (complement is traced out).
            Mutually exclusive with ``subsystems_to_trace_out``.
        :type subsystem_to_keep: Optional[Sequence[int]]
        :return: The QuOperator of the reduced density of the operator with given subsystems.
        :rtype: QuOperator
        """
        rho = self.projector()
        return rho.partial_trace(
            subsystems_to_trace_out,
            subsystem_to_keep=subsystem_to_keep,
        )


class QuAdjointVector(QuOperator):
    """Represents an adjoint (row) vector via a tensor network."""

    def __init__(
        self,
        subsystem_edges: Sequence[Edge],
        ref_nodes: Optional[Collection[AbstractNode]] = None,
        ignore_edges: Optional[Collection[Edge]] = None,
    ) -> None:
        """
        Constructs a new `QuAdjointVector` from a tensor network.
        This encapsulates an existing tensor network, interpreting it as an adjoint
        vector (row vector).

        :param subsystem_edges: The edges of the network to be used as the input edges.
        :type subsystem_edges: Sequence[Edge]
        :param ref_nodes: Nodes used to refer to parts of the tensor network that are
            not connected to any input or output edges (for example: a scalar factor).
        :type ref_nodes: Optional[Collection[AbstractNode]], optional
        :param ignore_edges: Optional collection of edges to ignore when performing consistency checks.
        :type ignore_edges: Optional[Collection[Edge]], optional
        """
        super().__init__([], subsystem_edges, ref_nodes, ignore_edges)

    @classmethod
    def from_tensor(  # type: ignore
        cls,
        tensor: Tensor,
        subsystem_axes: Optional[Sequence[int]] = None,
    ) -> "QuAdjointVector":
        r"""
        Construct a `QuAdjointVector` directly from a single tensor.
        This first wraps the tensor in a `Node`, then constructs the `QuAdjointVector` from that `Node`.

        :Example:

        .. code-block:: python

            def show_attributes(op):
                print(f"op.is_scalar() \t\t-> {op.is_scalar()}")
                print(f"op.is_vector() \t\t-> {op.is_vector()}")
                print(f"op.is_adjoint_vector() \t-> {op.is_adjoint_vector()}")
                print(f"op.eval() \n{op.eval()}")

        >>> psi_tensor = np.random.rand(2, 2)
        >>> psi_tensor
        array([[0.27260127, 0.91401091],
               [0.06490953, 0.38653646]])
        >>> op = qu.QuAdjointVector.from_tensor(psi_tensor, [0, 1])
        >>> show_attributes(op)
        op.is_scalar()          -> False
        op.is_vector()          -> False
        op.is_adjoint_vector()  -> True
        op.eval()
        [[0.27260127 0.91401091]
         [0.06490953 0.38653646]]

        :param tensor: The tensor for constructing an QuAdjointVector.
        :type tensor: Tensor
        :param subsystem_axes: Sequence of integer indices specifying the order in which
            to interpret the axes as subsystems (input edges). If not specified,
            the axes are taken in ascending order.
        :type subsystem_axes: Optional[Sequence[int]], optional
        :return: The new constructed QuAdjointVector give from the given tensor.
        :rtype: QuAdjointVector
        """
        n = Node(tensor)
        if subsystem_axes is not None:
            subsystem_edges = [n[i] for i in subsystem_axes]
        else:
            subsystem_edges = n.get_all_edges()
        return cls(subsystem_edges)

    @property
    def subsystem_edges(self) -> List[Edge]:
        return self.in_edges

    @property
    def space(self) -> List[int]:
        return self.in_space

    def projector(self) -> "QuOperator":
        """
        The projector of the operator.
        The operator, as a linear operator, on the adjoint of the operator.

        Set :math:`A` is the operator in matrix form, then the projector of operator is defined as: :math:`A^\\dagger A`

        :return: The projector of the operator.
        :rtype: QuOperator
        """
        return self.adjoint() @ self

    def reduced_density(
        self,
        subsystems_to_trace_out: Optional[Sequence[int]] = None,
        *,
        subsystem_to_keep: Optional[Sequence[int]] = None,
    ) -> "QuOperator":
        """
        The reduced density of the operator.

        Set :math:`A` is the matrix of the operator, then the reduced density is defined as:

        .. math::

            \\mathrm{Tr}_{subsystems}(A^\\dagger A)

        Firstly, take the projector of the operator, then trace out the subsystems
        to trace out are supplied as indices, so that dangling edges are connected
        to each other as:
        `out_edges[i] ^ in_edges[i] for i in subsystems_to_trace_out`
        This does not modify the original network. The original ordering of the
        remaining subsystems is maintained.

        Exactly one of ``subsystems_to_trace_out`` (legacy, positional) or
        ``subsystem_to_keep`` must be given. See :meth:`QuOperator.partial_trace`
        for the resolution and validation semantics.

        :param subsystems_to_trace_out: Indices of subsystems to trace out.
        :type subsystems_to_trace_out: Optional[Sequence[int]]
        :param subsystem_to_keep: Indices of subsystems to keep (complement is traced out).
            Mutually exclusive with ``subsystems_to_trace_out``.
        :type subsystem_to_keep: Optional[Sequence[int]]
        :return: The QuOperator of the reduced density of the operator with given subsystems.
        :rtype: QuOperator
        """
        rho = self.projector()
        return rho.partial_trace(
            subsystems_to_trace_out,
            subsystem_to_keep=subsystem_to_keep,
        )


class QuScalar(QuOperator):
    """Represents a scalar via a tensor network."""

    def __init__(
        self,
        ref_nodes: Collection[AbstractNode],
        ignore_edges: Optional[Collection[Edge]] = None,
    ) -> None:
        """
        Constructs a new `QuScalar` from a tensor network.
        This encapsulates an existing tensor network, interpreting it as a scalar.

        :param ref_nodes: Nodes used to refer to the tensor network (need not be
            exhaustive - one node from each disconnected subnetwork is sufficient).
        :type ref_nodes: Collection[AbstractNode]
        :param ignore_edges: Optional collection of edges to ignore when performing consistency checks.
        :type ignore_edges: Optional[Collection[Edge]], optional
        """
        super().__init__([], [], ref_nodes, ignore_edges)

    @classmethod
    def from_tensor(cls, tensor: Tensor) -> "QuScalar":  # type: ignore
        r"""
        Construct a `QuScalar` directly from a single tensor.
        This first wraps the tensor in a `Node`, then constructs the `QuScalar` from that `Node`.

        :Example:

        .. code-block:: python

            def show_attributes(op):
                print(f"op.is_scalar() \t\t-> {op.is_scalar()}")
                print(f"op.is_vector() \t\t-> {op.is_vector()}")
                print(f"op.is_adjoint_vector() \t-> {op.is_adjoint_vector()}")
                print(f"op.eval() \n{op.eval()}")

        >>> op = qu.QuScalar.from_tensor(1.0)
        >>> show_attributes(op)
        op.is_scalar()          -> True
        op.is_vector()          -> False
        op.is_adjoint_vector()  -> False
        op.eval()
        1.0

        :param tensor: The tensor for constructing a new QuScalar.
        :type tensor: Tensor
        :return: The new constructed QuScalar from the given tensor.
        :rtype: QuScalar
        """
        n = Node(tensor)
        return cls(list([n]))


def ps2xyz(ps: List[int]) -> Dict[str, List[int]]:
    """
    pauli string list to xyz dict

    # ps2xyz([1, 2, 2, 0]) = {"x": [0], "y": [1, 2], "z": []}

    :param ps: Pauli string as a list of ints (0=I, 1=X, 2=Y, 3=Z) per qubit
    :type ps: List[int]
    :return: dict with keys ``"x"``/``"y"``/``"z"`` listing the qubit indices where each Pauli acts
    :rtype: Dict[str, List[int]]
    """
    xyz: Dict[str, List[int]] = {"x": [], "y": [], "z": []}
    for i, j in enumerate(ps):
        if j == 1:
            xyz["x"].append(i)
        if j == 2:
            xyz["y"].append(i)
        if j == 3:
            xyz["z"].append(i)
    return xyz


def xyz2ps(xyz: Dict[str, List[int]], n: Optional[int] = None) -> List[int]:
    """
    xyz dict to pauli string list

    :param xyz: dict with keys ``"x"``/``"y"``/``"z"`` listing qubit indices for each Pauli
    :type xyz: Dict[str, List[int]]
    :param n: total number of qubits, defaults to None (inferred from the max index + 1)
    :type n: Optional[int], optional
    :return: Pauli string as a list of ints (0=I, 1=X, 2=Y, 3=Z) per qubit
    :rtype: List[int]
    """
    if n is None:
        n = max(xyz.get("x", []) + xyz.get("y", []) + xyz.get("z", [])) + 1
    ps = [0] * n
    for i in xyz.get("x", []):
        ps[i] = 1
    for i in xyz.get("y", []):
        ps[i] = 2
    for i in xyz.get("z", []):
        ps[i] = 3
    return ps


def generate_local_hamiltonian(
    *hlist: Sequence[Tensor], matrix_form: bool = True
) -> Union[QuOperator, Tensor]:
    """
    Generate a local Hamiltonian operator based on the given sequence of Tensor.
    Note: further jit is recommended.
    For large Hilbert space, sparse Hamiltonian is recommended

    :param hlist: A sequence of Tensor.
    :type hlist: Sequence[Tensor]
    :param matrix_form: Return Hamiltonian operator in form of matrix, defaults to True.
    :type matrix_form: bool, optional
    :return: The Hamiltonian operator in form of QuOperator or matrix.
    :rtype: Union[QuOperator, Tensor]
    """
    hlist = [backend.cast(h, dtype=dtypestr) for h in hlist]  # type: ignore
    hop_list = [QuOperator.from_tensor(h) for h in hlist]
    hop = reduce(or_, hop_list)
    if matrix_form:
        tensor = hop.eval_matrix()
        return tensor
    return hop


# TODO(@Charlespkuer): Add more conversion functions for other packages
def extract_tensors_from_qop(qop: QuOperator) -> Tuple[List[Node], bool, int]:
    """
    Extract and sort tensors from QuOperator for conversion to other tensor network formats.

    :param qop: Input QuOperator to extract tensors from
    :type qop: QuOperator
    :return: Tuple containing (sorted_nodes, is_mps, nwires) where:
    - sorted_nodes: List of Node objects sorted in linear chain order
    - is_mps: Boolean flag indicating if the structure is MPS (True) or MPO (False)
    - nwires: Integer number of physical edges/qubits in the system
    :rtype: Tuple[List[Node], bool, int]
    """
    is_mps = len(qop.in_edges) == 0
    nwires = len(qop.out_edges)
    if not is_mps and len(qop.in_edges) != nwires:
        raise ValueError(
            "MPO must have the same number of input and output edges. "
            f"Got {len(qop.in_edges)} and {nwires}."
        )

    # Collect all nodes from edges
    nodes_for_sorting = qop.nodes
    if len(nodes_for_sorting) != nwires:
        raise ValueError(
            f"Number of nodes does not match number of wires: "
            f"got {len(nodes_for_sorting)} nodes for {nwires} wires."
        )

    # Find endpoint nodes
    endpoint_nodes = set()
    physical_edges = set(qop.out_edges) if is_mps else set(qop.in_edges + qop.out_edges)
    if is_mps:
        rank_2_nodes = {node for node in nodes_for_sorting if len(node.edges) == 2}
        if len(rank_2_nodes) == 2:
            endpoint_nodes = rank_2_nodes

    if not endpoint_nodes:
        endpoint_nodes = {edge.node1 for edge in qop.ignore_edges if edge.node1}

    if not endpoint_nodes and len(nodes_for_sorting) > 1:
        virtual_bond_counts = {}
        virtual_bond_dim_sums = {}

        for node in nodes_for_sorting:
            virtual_bonds = 0
            virtual_dim_sum = 0

            for edge in node.edges:
                if edge not in physical_edges and not edge.is_dangling():
                    virtual_bonds += 1
                    virtual_dim_sum += edge.dimension

            virtual_bond_counts[node] = virtual_bonds
            virtual_bond_dim_sums[node] = virtual_dim_sum

        min_dim_sum = min(virtual_bond_dim_sums.values())
        min_dim_nodes = {
            node
            for node, dim_sum in virtual_bond_dim_sums.items()
            if dim_sum == min_dim_sum
        }

        if len(min_dim_nodes) == 2:
            endpoint_nodes = min_dim_nodes

    if not endpoint_nodes:
        if len(nodes_for_sorting) == 1:
            raise ValueError("Cannot determine chain structure: only one node found.")
        elif len(nodes_for_sorting) >= 2:
            raise ValueError(f"Cannot identify endpoint nodes for your nodes.")

    # Sort nodes along the chain
    sorted_nodes: list[Node] = []
    sorted_set = set()
    if endpoint_nodes and len(endpoint_nodes) >= 1:
        current = next(iter(endpoint_nodes))
        while current and len(sorted_nodes) < nwires:
            sorted_nodes.append(current)
            sorted_set.add(current)
            current = next(
                (
                    e.node2 if e.node1 is current else e.node1
                    for e in current.edges
                    if not e.is_dangling()
                    and e not in physical_edges
                    and (e.node2 if e.node1 is current else e.node1) not in sorted_set
                ),
                None,
            )

    if not sorted_nodes:
        raise ValueError("No valid chain structure found in the QuOperator. ")
    if len(sorted_nodes) > 0 and len(qop.ignore_edges) > 0:
        if sorted_nodes[0] is not qop.ignore_edges[0].node1:
            sorted_nodes = sorted_nodes[::-1]

    return sorted_nodes, is_mps, nwires


def tenpy2qop(tenpy_obj: Any) -> QuOperator:
    """
    Converts a TeNPy MPO or MPS to a TensorCircuit QuOperator.
    This definitive version correctly handles axis ordering and boundary
    conditions to be compatible with `eval_matrix`.

    :param tenpy_obj: A MPO or MPS object from the TeNPy package.
    :type tenpy_obj: Union[tenpy.networks.mpo.MPO, tenpy.networks.mps.MPS]
    :return: The corresponding state or operator as a QuOperator.
    :rtype: QuOperator
    """
    # MPO objects have _W attribute containing tensor list (documented in tenpy.networks.mpo.MPO)
    # MPS objects have _B attribute containing tensor list (documented in tenpy.networks.mps.MPS)
    # These are internal attributes that store the actual tensor data for each site
    # Reference: https://tenpy.readthedocs.io/en/latest/reference/tenpy.networks.mpo.html
    #           https://tenpy.readthedocs.io/en/latest/reference/tenpy.networks.mps.html
    is_mpo = hasattr(tenpy_obj, "_W")
    tenpy_tensors = tenpy_obj._W if is_mpo else tenpy_obj._B
    nwires = len(tenpy_tensors)
    if nwires == 0:
        return quantum_constructor([], [], [])

    nodes = []
    if is_mpo:
        original_tensors_obj = tenpy_tensors

        for i, W_obj in enumerate(original_tensors_obj):
            arr = W_obj.to_ndarray()
            labels = W_obj.get_leg_labels()
            wL_idx = labels.index("wL")
            p_idx = labels.index("p")
            p_star_idx = labels.index("p*")
            wR_idx = labels.index("wR")

            arr_reordered = arr.transpose((wL_idx, p_idx, p_star_idx, wR_idx))
            if nwires == 1:
                arr_reordered = arr_reordered[[0], :, :, :]
                arr_reordered = arr_reordered[:, :, :, [-1]]
            else:
                if i == 0:
                    arr_reordered = arr_reordered[[0], :, :, :]
                elif i == nwires - 1:
                    arr_reordered = arr_reordered[:, :, :, [-1]]

            node = Node(
                arr_reordered, name=f"mpo_{i}", axis_names=["wL", "p", "p*", "wR"]
            )
            nodes.append(node)

        if nwires > 1:
            for i in range(nwires - 1):
                nodes[i][3] ^ nodes[i + 1][0]

        out_edges = [n[2] for n in nodes]
        in_edges = [n[1] for n in nodes]
        ignore_edges = [nodes[0][0], nodes[-1][3]]
    else:  # MPS
        for i in range(nwires):
            B_obj = tenpy_obj.get_B(i)
            arr = B_obj.to_ndarray()
            labels = B_obj.get_leg_labels()
            vL_idx = labels.index("vL")
            p_idx = labels.index("p")
            vR_idx = labels.index("vR")
            arr_reordered = arr.transpose((vL_idx, p_idx, vR_idx))
            node = Node(arr_reordered, name=f"mps_{i}", axis_names=["vL", "p", "vR"])
            nodes.append(node)

        if nwires > 1:
            for i in range(nwires - 1):
                nodes[i][2] ^ nodes[i + 1][0]

        out_edges = [n[1] for n in nodes]
        in_edges = []
        ignore_edges = [nodes[0][0], nodes[-1][2]]

    qop = quantum_constructor(out_edges, in_edges, [], ignore_edges)

    return qop


def qop2tenpy(qop: QuOperator) -> Any:
    """
    Convert TensorCircuit QuOperator to MPO or MPS from TeNPy.

    Requirements: QuOperator must represent valid MPS/MPO structure:
    - Linear chain topology with open boundaries only
    - MPS: no input edges, consistent virtual bonds, rank-3 or 4(with empty input edges) tensors
    - MPO: equal input/output edges, rank-4 tensors
    - Cyclic boundary conditions NOT supported

    :param qop: The corresponding state/operator as a QuOperator.
    :type qop: QuOperator
    :return: MPO or MPS object from the TeNPy package.
    :rtype: Union[tenpy.networks.mpo.MPO, tenpy.networks.mps.MPS]
    """
    try:
        from tenpy.networks import MPO, MPS, Site
        from tenpy.linalg import np_conserved as npc
        from tenpy.linalg import LegCharge
    except ImportError:
        raise ImportError("Please install TeNPy package to use this function.")

    sorted_nodes, is_mps, nwires = extract_tensors_from_qop(qop)

    physical_dim = qop.out_edges[0].dimension if is_mps else qop.in_edges[0].dimension
    sites = [Site(LegCharge.from_trivial(physical_dim), "q") for _ in range(nwires)]

    # MPS Conversion
    if is_mps:
        tensors = []
        for i, node in enumerate(sorted_nodes):
            tensor = np.asarray(node.tensor)
            if tensor.ndim == 3:
                if i == 0:
                    if tensor.shape[0] > 1:
                        tensor = tensor[0:1, :, :]
                elif i == len(sorted_nodes) - 1:
                    if tensor.shape[2] > 1:
                        tensor = tensor[:, :, 0:1]
            tensors.append(
                npc.Array.from_ndarray(
                    tensor,
                    legcharges=[LegCharge.from_trivial(s) for s in tensor.shape],
                    labels=["vL", "p", "vR"],
                )
            )

        SVs = (
            [np.ones([1])]
            + [np.ones(tensors[i].get_leg("vR").ind_len) for i in range(nwires - 1)]
            + [np.ones([1])]
        )
        return MPS(sites, tensors, SVs, bc="finite")

    # MPO Conversion
    raw_tensors = [np.asarray(node.tensor) for node in sorted_nodes]

    if nwires == 1:
        chi = 1
        IdL = IdR = 0
        reconstructed_tensors = raw_tensors
    else:
        chi = max(
            raw_tensors[0].shape[3] if raw_tensors[0].ndim > 3 else 1,
            raw_tensors[-1].shape[0] if raw_tensors[-1].ndim > 3 else 1,
        )
        IdL = 0
        IdR = chi - 1 if chi > 1 else 0

        reconstructed_tensors = []
        for i, tensor in enumerate(raw_tensors):
            if i == 0 and tensor.shape[0] < chi:
                new_shape = (chi,) + tensor.shape[1:]
                padded_tensor = np.zeros(new_shape, dtype=tensor.dtype)
                padded_tensor[IdL, ...] = tensor[0, ...]
                reconstructed_tensors.append(padded_tensor)
            elif i == nwires - 1 and len(tensor.shape) > 3 and tensor.shape[3] < chi:
                new_shape = tensor.shape[:3] + (chi,)
                padded_tensor = np.zeros(new_shape, dtype=tensor.dtype)
                padded_tensor[..., IdR] = tensor[..., 0]
                reconstructed_tensors.append(padded_tensor)
            else:
                reconstructed_tensors.append(tensor)

    tenpy_Ws = []
    for tensor in reconstructed_tensors:
        labels = ["wL", "wR", "p", "p*"]
        tensor = np.transpose(tensor, (0, 3, 1, 2))
        tenpy_Ws.append(
            npc.Array.from_ndarray(
                tensor,
                legcharges=[LegCharge.from_trivial(s) for s in tensor.shape],
                labels=labels,
            )
        )

    return MPO(sites, tenpy_Ws, bc="finite", IdL=IdL, IdR=IdR)


def quimb2qop(qb_mpo: Any) -> QuOperator:
    """
    Convert MPO in Quimb package to QuOperator.

    :param tn_mpo: MPO in the form of Quimb package
    :type tn_mpo: ``quimb.tensor.tensor_gen.*``
    :return: MPO in the form of QuOperator
    :rtype: QuOperator
    """
    qb_mpo = qb_mpo.tensors
    nwires = len(qb_mpo)
    if nwires < 3:
        raise ValueError(f"quimb2qop requires at least 3 tensors, got {nwires}")
    mpo = []
    edges = []
    for i in range(nwires):
        mpo.append(Node(qb_mpo[i].data))
        for j, ind in enumerate(qb_mpo[i].inds):
            edges.append((i, j, ind))

    out_edges = []
    in_edges = []
    ignore_edges = []

    # Map edge names to list of (node_index, axis_index)
    edge_map: dict[str, list[tuple[int, int]]] = {}
    for i, e in enumerate(edges):
        name = e[2]
        if name.startswith("k"):
            out_edges.append(mpo[e[0]][e[1]])
        elif name.startswith("b"):
            in_edges.append(mpo[e[0]][e[1]])
        else:
            if name not in edge_map:
                edge_map[name] = []
            edge_map[name].append((e[0], e[1]))

    # Process internal/ignore edges
    for name, connectivity in edge_map.items():
        if len(connectivity) == 2:
            n1_idx, a1_idx = connectivity[0]
            n2_idx, a2_idx = connectivity[1]
            connect(mpo[n1_idx][a1_idx], mpo[n2_idx][a2_idx])
        elif len(connectivity) == 1:
            n_idx, a_idx = connectivity[0]
            ignore_edges.append(mpo[n_idx][a_idx])
        else:
            # For hyperedges or other cases, treating as ignore/dangling or
            # currently not supported for direct connection without CopyNode
            # But for MPS/MPO, usually 1 or 2.
            # If > 2, treating as ignore might be safer than crashing,
            # but strictly might be invalid.
            # We add to ignore_edges to avoid "unexpected dangling" error for now.
            for n_idx, a_idx in connectivity:
                ignore_edges.append(mpo[n_idx][a_idx])

    qop = quantum_constructor(
        out_edges,  # out_edges
        in_edges,  # in_edges
        [],
        ignore_edges,  # ignore_edges
    )
    return qop


def qop2quimb(qop: QuOperator) -> Any:
    """
    Convert QuOperator to MPO or MPS in Quimb package.

    Requirements: QuOperator must represent valid MPS/MPO structure:
    - Linear chain topology with open boundaries only
    - MPS: no input edges, consistent virtual bonds between adjacent tensors
    - MPO: equal input/output edges, rank-4 tensors
    - Edge connectivity: each internal node connected to exactly 2 neighbors
    - Cyclic boundary conditions NOT supported

    :param qop: MPO in the form of QuOperator
    :type qop: QuOperator
    :return: MPO in the form of Quimb package
    :rtype: quimb.tensor.tensor_gen.MatrixProductOperator
    """
    try:
        import quimb.tensor as qtn
    except ImportError:
        raise ImportError("Please install Quimb package to use this function.")

    sorted_nodes, is_mps, _ = extract_tensors_from_qop(qop)

    quimb_tensors = []
    node_map = {node: i for i, node in enumerate(sorted_nodes)}
    out_idx = {e: i for i, e in enumerate(qop.out_edges)}
    in_idx = {e: i for i, e in enumerate(qop.in_edges)}
    ignore_set = set(qop.ignore_edges)

    for i, node in enumerate(sorted_nodes):
        tensor_data = node.tensor
        inds: List[str] = []

        for axis, edge in enumerate(node.edges):
            if edge in out_idx:
                site_index = out_idx[edge]
                inds.append(f"k{site_index}")
            elif not is_mps and edge in in_idx:
                site_index = in_idx[edge]
                inds.append(f"b{site_index}")
            elif edge in ignore_set:
                if i == 0:
                    inds.append("_left_dangling")
                elif i == len(sorted_nodes) - 1:
                    inds.append("_right_dangling")
                else:
                    inds.append(f"_ignore_{i}_{axis}")
            else:
                neighbor = edge.node1 if edge.node2 is node else edge.node2
                if neighbor in node_map:
                    j = node_map[neighbor]
                    left, right = min(i, j), max(i, j)
                    inds.append(f"v{left}_{right}")
                else:
                    inds.append(f"_unconnected_{i}_{axis}")

        quimb_tensors.append(qtn.Tensor(tensor_data, inds=inds, tags=f"I{i}"))

    tn = qtn.TensorNetwork(quimb_tensors)

    if is_mps:
        return tn.as_network(qtn.MatrixProductState)
    else:
        return tn.as_network(qtn.MatrixProductOperator)


def tn2qop(tn_obj: Any) -> QuOperator:
    """
    Convert MPO in TensorNetwork package to QuOperator.

    :param tn_mpo: MPO in the form of TensorNetwork package
    :type tn_mpo: ``tn.matrixproductstates.mpo.*``
    :return: MPO in the form of QuOperator
    :rtype: QuOperator
    """
    tn_tensors = tn_obj.tensors
    nwires = len(tn_tensors)

    if nwires == 0:
        return quantum_constructor([], [], [])

    is_mps = all(len(t.shape) <= 3 for t in tn_tensors)

    nodes = []
    for i in range(nwires):
        nodes.append(Node(tn_tensors[i], name=f"tensor_{i}"))

    if is_mps:
        for i in range(nwires - 1):
            connect(nodes[i][-1], nodes[i + 1][0])

        out_edges = []
        for i, node in enumerate(nodes):
            if len(node.edges) == 2:
                physical_edge = next(e for e in node.edges if e.is_dangling())
                out_edges.append(physical_edge)
            else:
                out_edges.append(node[1])

        in_edges = []

        ignore_edges = []
        left_dangling = next(
            (e for e in nodes[0].edges if e.is_dangling() and e not in out_edges), None
        )
        right_dangling = next(
            (e for e in nodes[-1].edges if e.is_dangling() and e not in out_edges), None
        )

        if left_dangling:
            ignore_edges.append(left_dangling)
        if right_dangling:
            ignore_edges.append(right_dangling)

    else:
        for i in range(nwires - 1):
            connect(nodes[i][1], nodes[i + 1][0])

        out_edges = [nodes[i][-1] for i in range(nwires)]
        in_edges = [nodes[i][-2] for i in range(nwires)]
        ignore_edges = [nodes[0][0], nodes[-1][1]]

    qop = quantum_constructor(
        out_edges,
        in_edges,
        [],
        ignore_edges,
    )
    return qop


def qop2tn(qop: QuOperator) -> Any:
    """
    Convert QuOperator back to MPO or MPS in TensorNetwork package.

    :param qop: MPO or MPS in the form of QuOperator, param in docstring
    :return: MPO or MPS in the form of TensorNetwork
    :rtype: Union[tn.matrixproductstates.MPO, tn.matrixproductstates.MPS]
    """
    sorted_nodes, is_mps, _ = extract_tensors_from_qop(qop)

    tensors = [node.tensor for node in sorted_nodes]

    if is_mps:
        return tn.FiniteMPS(tensors, canonicalize=False)
    else:
        return tn.matrixproductstates.mpo.FiniteMPO(tensors)


# TODO(@refraction-ray): Z2 analogy or more general analogies for the following u1 functions


def u1_inds(n: int, m: int) -> Tensor:
    """
    Generate all the combination index of m down spins in n sites.

    .. code-block:: python

        print(u1_inds(5, 1))
        # [1, 2, 4, 8, 16]


    :param n: number of total sites
    :type n: int
    :param m: number of down spins (1 in 0, 1)
    :type m: int
    :return: index tensor
    :rtype: Tensor
    """
    # m down spins
    num_combinations = math.comb(n, m)
    inds = np.zeros([num_combinations], dtype="int64")
    if m == 0:
        inds[0] = 0
        return inds
    combination = (1 << m) - 1

    for i in range(num_combinations):
        inds[i] = combination

        # Find the next combination using Gosper's Hack
        u = combination & -combination
        v = u + combination
        combination = v + (((v ^ combination) // u) >> 2)
    return backend.convert_to_tensor(inds)


def u1_mask(n: int, m: int) -> Tensor:
    """
    Return the 1d array of size 2**n filled with zero,
    one only in elements corresponding to the m down spins

    :param n: number of total sites
    :type n: int
    :param m: number of down spins (1 in 0, 1)
    :type m: int
    :return: boolean/0-1 mask of length ``2**n`` selecting configurations with ``m`` down spins
    :rtype: Tensor
    """
    inds = u1_inds(n, m)
    mask = backend.scatter(
        backend.zeros([2**n]),
        backend.reshape(inds, [-1, 1]),
        backend.ones([math.comb(n, m)]),
    )
    return mask


def u1_project(s: Tensor, n: int, m: int) -> Tensor:
    """
    Project a state s to the subspace with m down spins in n sites

    :param s: input state of size 2**n
    :type s: Tensor
    :param n: number of total sites
    :type n: int
    :param m: number of down spins (1 in 0, 1)
    :type m: int
    :return: projected state of size C_n^m
    :rtype: Tensor
    """
    return backend.gather1d(s, u1_inds(n, m))


def u1_enlarge(s: Tensor, n: int, m: int) -> Tensor:
    """
    Enlarge a state s in the subspace with m down spins in n sites to
    the full Hilbert space wavefunction of size 2**n

    :param s: input state of size C_n^m
    :type s: Tensor
    :param n: number of total sites
    :type n: int
    :param m: number of down spins (1 in 0, 1)
    :type m: int
    :return: enlarged state of size 2**n
    :rtype: Tensor
    """
    inds = u1_inds(n, m)
    return backend.scatter(backend.zeros([2**n]), backend.reshape(inds, [-1, 1]), s)


def heisenberg_hamiltonian(
    g: Graph,
    hzz: float = 1.0,
    hxx: float = 1.0,
    hyy: float = 1.0,
    hz: float = 0.0,
    hx: float = 0.0,
    hy: float = 0.0,
    sparse: bool = True,
    numpy: bool = False,
) -> Tensor:
    r"""
    Generate Heisenberg Hamiltonian with possible external fields.
    Works with any backend; set ``numpy=True`` to obtain a ``numpy``/``scipy`` matrix.

    .. math::

        H = \sum_{e\in g} w_e (h_{xx} X_{e1}X_{e2} + h_{yy} Y_{e1}Y_{e2} + h_{zz} Z_{e1}Z_{e2})
         + \sum_{v\in g} (h_x X_v + h_y Y_v + h_z Z_v)

    where :math:`w_e` is the ``"weight"`` attribute of edge :math:`e`, defaulting to 1,
    as in :func:`tensorcircuit.templates.measurements.heisenberg_measurements`.

    :Example:

    >>> g = tc.templates.graphs.Line1D(6)
    >>> h = qu.heisenberg_hamiltonian(g, sparse=False)
    >>> tc.backend.eigh(h)[0][:10]
    array([-11.2111025,  -8.4721365,  -8.472136 ,  -8.472136 ,  -6.       ,
            -5.123106 ,  -5.123106 ,  -5.1231055,  -5.1231055,  -5.1231055],
        dtype=float32)

    :param g: input circuit graph
    :type g: Graph
    :param hzz: zz coupling, default is 1.0
    :type hzz: float
    :param hxx: xx coupling, default is 1.0
    :type hxx: float
    :param hyy: yy coupling, default is 1.0
    :type hyy: float
    :param hz: External field on z direction, default is 0.0
    :type hz: float
    :param hx: External field on x direction, default is 0.0
    :type hx: float
    :param hy: External field on y direction, default is 0.0
    :type hy: float
    :param sparse: Whether to return sparse Hamiltonian operator, default is True.
    :type sparse: bool, defalts True
    :param numpy: whether return the matrix in numpy or tensorflow form
    :type numpy: bool, defaults False,

    :return: Hamiltonian measurements
    :rtype: Tensor
    """
    n = len(g.nodes)
    ls = []
    weight = []
    for e in g.edges:
        w = g[e[0]][e[1]].get("weight", 1.0)
        if hzz != 0:
            r = [0] * n
            r[e[0]] = 3
            r[e[1]] = 3
            ls.append(r)
            weight.append(w * hzz)
        if hxx != 0:
            r = [0] * n
            r[e[0]] = 1
            r[e[1]] = 1
            ls.append(r)
            weight.append(w * hxx)
        if hyy != 0:
            r = [0] * n
            r[e[0]] = 2
            r[e[1]] = 2
            ls.append(r)
            weight.append(w * hyy)
    for node in g.nodes:
        if hz != 0:
            r = [0] * n
            r[node] = 3
            ls.append(r)
            weight.append(hz)
        if hx != 0:
            r = [0] * n
            r[node] = 1
            ls.append(r)
            weight.append(hx)
        if hy != 0:
            r = [0] * n
            r[node] = 2
            ls.append(r)
            weight.append(hy)
    ls = num_to_tensor(ls)
    weight = num_to_tensor(weight)
    if sparse:
        return PauliStringSum2COO(ls, weight, numpy=numpy)
    return PauliStringSum2Dense(ls, weight, numpy=numpy)


def Lindblad2PauliStringSum(
    hamiltonian: Tuple[Sequence[Sequence[int]], Sequence[Tensor]],
    jumps: Sequence[Tuple[Sequence[Sequence[int]], Sequence[Tensor]]] = (),
) -> Tuple[List[List[int]], Tensor]:
    """
    Translate a Pauli Hamiltonian and jumps into a vectorized Lindbladian.

    Uses row-major vectorization, ``vec(A rho B) = (A ⊗ Bᵀ) vec(rho)``.
    The returned strings act on 2N qubits: row indices first, then column
    indices. Structures are processed statically on the host; weights use
    backend operations and support JIT and differentiation. Duplicate strings
    are merged.
    No operator is built; pass the result to :func:`PauliStringSum2MVP`.

    :param hamiltonian: A ``(structures, weights)`` pair. Structures are static
        N-qubit Pauli strings using 0: I, 1: X, 2: Y, 3: Z; weights are the
        corresponding Hamiltonian coefficients.
    :type hamiltonian: Tuple[Sequence[Sequence[int]], Sequence[Tensor]]
    :param jumps: Each jump is a ``(structures, weights)`` pair. Include the
        square root of its rate in the weights; for example, amplitude damping
        uses ``[[1], [2]]`` with weights ``[sqrt(rate)/2, 1j*sqrt(rate)/2]``.
    :type jumps: Sequence[Tuple[Sequence[Sequence[int]], Sequence[Tensor]]]
    :raises ValueError: If the Hamiltonian or a jump has a different number of strings and weights.
    :return: Unique 2N-qubit Pauli strings and their backend weight tensor.
    :rtype: Tuple[List[List[int]], Tensor]
    """
    h_structures, h_weights = hamiltonian
    if len(h_structures) != len(h_weights) or any(
        len(structures) != len(weights) for structures, weights in jumps
    ):
        raise ValueError(
            "The Hamiltonian and each jump require one weight per Pauli string."
        )
    strings = list(h_structures) + [s for structures, _ in jumps for s in structures]
    n = len(strings[0]) if strings else 0
    if any(len(s) != n or any(p not in (0, 1, 2, 3) for p in s) for s in strings):
        raise ValueError("Pauli strings must have equal lengths and use codes 0–3.")
    identity = (0,) * n
    terms: Dict[Tuple[int, ...], Tensor] = {}

    def add(left: Sequence[int], right: Sequence[int], weight: Tensor) -> None:
        key = tuple(left) + tuple(right)
        terms[key] = terms.get(key, 0) + weight

    for p, w in zip(h_structures, h_weights):
        w = backend.convert_to_tensor(w, dtype=dtypestr)
        add(p, identity, -1j * w)
        add(identity, p, 1j * (-1) ** tuple(p).count(2) * w)

    # Pauli codes multiply by XOR, with this ordered-product phase table.
    phases = ((1, 1, 1, 1), (1, 1, 1j, -1j), (1, -1j, 1, 1j), (1, 1j, -1j, 1))
    for structures, weights in jumps:
        weights = [backend.convert_to_tensor(w, dtype=dtypestr) for w in weights]
        for p, a in zip(structures, weights):
            for q, b in zip(structures, weights):
                add(p, q, a * backend.conj(b) * (-1) ** tuple(q).count(2))
                product = tuple(x ^ y for x, y in zip(p, q))
                phase = reduce(mul, (phases[x][y] for x, y in zip(p, q)), 1)
                decay = -0.5 * backend.conj(a) * b * phase
                add(product, identity, decay)
                add(identity, product, decay * (-1) ** product.count(2))

    coefficients = (
        backend.stack(list(terms.values()))
        if terms
        else backend.zeros((0,), dtype=dtypestr)
    )
    return [list(s) for s in terms], coefficients


def PauliStringSum2MVP(
    structures: Sequence[Sequence[int]],
    weights: Optional[Sequence[float]] = None,
    *,
    grouped: bool = False,
) -> Callable[..., Tensor]:
    """
    Generate a matrix-vector product function for a given Pauli string sum.
    The returned function ``mvp(psi)`` computes ``sum(w_i * P_i * psi)``.
    By default, pure Z/I terms are merged into one diagonal and the remaining
    terms are applied individually with backend flips and broadcasting.
    With ``grouped=True``, a Walsh-Hadamard transform merges the row weights
    for terms with the same X/Y flip axes. Each group then applies one flip
    and multiply. A group with Z/Y support on k qubits stores ``2**k`` row
    weights, so grouping is best suited to terms sharing a flip and compact
    Z/Y support.

    Omit ``weights`` to prepare the grouped structure once and get a function
    ``mvp(psi, weights)`` that accepts a differentiable coefficient vector.
    In this form, the row weights are computed at each call. Pass fixed weights
    at construction with ``grouped=True`` to reuse the computed row weights,
    for example across Krylov steps. Both forms follow TensorCircuit's
    configured complex dtype.

    :param structures: Static list of Pauli strings, e.g. [[1, 0, 3], [0, 2, 0]] for X0 Z2 and Y1.
        (0: I, 1: X, 2: Y, 3: Z)
    :type structures: Sequence[Sequence[int]]
    :param weights: One coefficient per Pauli string, as a sequence or a
        backend tensor. When omitted, supply the coefficients to the MVP.
    :type weights: Optional[Sequence[float]]
    :param grouped: Use grouped application when passing fixed weights.
    :type grouped: bool
    :return: MVP function taking wavefunction (shape [2**n] or [2]*n) and returning the same shape.
    :rtype: Callable[..., Tensor]

    .. code-block:: python

        mvp = tc.backend.jit(tc.quantum.PauliStringSum2MVP([[1, 0], [2, 3]]))
        result = mvp(psi, coefficients)

    .. note::
        For a Rust-native Pauli matrix-vector product implementation for
        larger or more irregular Pauli workloads, see `TenCirPauli
        <https://github.com/tensorcircuit/TenCirPauli>`_. Its structured-operator
        support extends beyond qubit Pauli strings to fermionic, bosonic,
        qudit, and hybrid operators.
    """
    if grouped or weights is None:
        bind_weights = _pauli_grouped_mvp(structures)
        if weights is not None:
            return bind_weights(weights)

        def dynamic_mvp(psi: Tensor, weights: Tensor) -> Tensor:
            return bind_weights(weights)(psi)

        return dynamic_mvp

    if not structures:

        def mvp_identity(psi: Tensor) -> Tensor:
            return backend.zeros_like(psi)

        return mvp_identity

    n = len(structures[0])

    # Pre-process off-diagonal terms into separate lists for type safety
    term_flip_axes: List[Tuple[int, ...]] = []
    term_mask_indices: List[Tuple[int, ...]] = []
    term_weights: List[Tensor] = []
    diagonal_terms: List[int] = []

    for i, (s, w) in enumerate(zip(structures, weights)):
        s_arr = np.array(s)
        x_indices = np.where(s_arr == 1)[0].tolist()
        y_indices = np.where(s_arr == 2)[0].tolist()
        z_indices = np.where(s_arr == 3)[0].tolist()
        if not x_indices and not y_indices:
            diagonal_terms.append(i)
            continue

        # Apply flips before the Z/Y mask: Y = -i * Z * X.
        term_mask_indices.append(tuple(sorted(z_indices + y_indices)))
        # Flip axes come from X terms AND Y terms
        term_flip_axes.append(tuple(sorted(x_indices + y_indices)))
        # Global phase: each Y contributes -1j; weights follow the global dtype
        term_weights.append(
            backend.convert_to_tensor(w, dtype=dtypestr) * (-1j) ** len(y_indices)
        )

    # Pre-fuse per-axis Z masks into a single broadcastable mask per term.
    # Built once at setup (amortized over many mvp calls) in the global dtype,
    # so the call path is a single broadcast multiply.
    term_fused_masks: List[Optional[Tensor]] = []
    for mask_indices in term_mask_indices:
        if not mask_indices:
            term_fused_masks.append(None)
            continue
        m = np.ones([1] * n, dtype=np.float64)
        for a in mask_indices:
            z_k = np.array([1.0, -1.0]).reshape([1] * a + [2] + [1] * (n - a - 1))
            m = m * z_k
        # cast on the host: a device-side conversion compiles per mask shape
        term_fused_masks.append(backend.convert_to_tensor(m.astype(npdtype)))

    # Pure Z/I terms are merged into a single precomputed diagonal in the global
    # dtype; weights are stacked as backend tensors to keep their autodiff graph.
    diagonal: Optional[Tensor] = None
    if diagonal_terms:
        diag_w = backend.stack(
            [
                backend.convert_to_tensor(weights[i], dtype=dtypestr)
                for i in diagonal_terms
            ]
        )
        _, _, values = _pauli_sum_diagonals(
            [structures[i] for i in diagonal_terms], diag_w, False
        )
        diagonal = backend.reshape(values[0], (2,) * n)

    def mvp(psi: Tensor) -> Tensor:
        psi_shape = backend.shape_tuple(psi)
        is_flat = len(psi_shape) == 1

        if is_flat:
            psi_tensor = backend.reshape(psi, (2,) * n)
        else:
            psi_tensor = psi
        # everything is computed in the global dtype, as the merged diagonal is
        psi_tensor = backend.cast(psi_tensor, dtypestr)

        if diagonal is None:
            total_res = backend.zeros_like(psi_tensor)
        else:
            total_res = psi_tensor * diagonal

        for i in range(len(term_weights)):
            term_psi = backend.flip(psi_tensor, term_flip_axes[i])

            fused = term_fused_masks[i]
            if fused is not None:
                term_psi = term_psi * fused

            total_res = total_res + (term_psi * term_weights[i])

        if is_flat:
            return backend.reshape(total_res, (-1,))
        return total_res

    return mvp


def PauliStringSum2Dense(
    ls: Sequence[Sequence[int]],
    weight: Optional[Sequence[float]] = None,
    numpy: bool = False,
) -> Tensor:
    """
    Generate dense matrix from Pauli string sum.
    Works with any backend; set ``numpy=True`` to obtain a ``numpy`` array.


    :param ls: 2D Tensor, each row is for a Pauli string,
        e.g. [1, 0, 0, 3, 2] is for :math:`X_0Z_3Y_4`
    :type ls: Sequence[Sequence[int]]
    :param weight: 1D Tensor, each element corresponds the weight for each Pauli string
        defaults to None (all Pauli strings weight 1.0)
    :type weight: Optional[Sequence[float]], optional
    :param numpy: default False. If True, return a numpy array
        else return a backend tensor
    :type numpy: bool
    :return: the dense matrix
    :rtype: Tensor
    """
    if not numpy and backend.name == "jax":
        return backend.to_dense(PauliStringSum2COO(ls, weight))
    dense = _pauli_sum_scipy(ls, weight).toarray()
    if numpy:
        return dense
    return backend.convert_to_tensor(dense)


# Pauli string sum to matrix. Grouping terms by their X/Y flip mask f gives
# H = sum_f diag(v_f) X^f, i.e. one stored entry per group per row.
# ``_pauli_sum_diagonals`` computes (f, v_f); ``_pauli_sum_scipy`` (host) and
# ``_pauli_sum_sparse`` (dispatch, device assembly) build the sparse matrix used
# by PauliStringSum2COO / PauliStringSum2CSR / PauliStringSum2Dense.

_PAULI_Y_PHASES = np.array([1, -1j, -1, 1j])


def _pauli_grouped_mvp(
    structures: Sequence[Sequence[int]],
) -> Callable[[Tensor], Callable[[Tensor], Tensor]]:
    """Prepare the static flip groups and their compact Walsh indices."""
    if len(structures) == 0:

        def zero_mvp(_: Tensor) -> Callable[[Tensor], Tensor]:
            return backend.zeros_like

        return zero_mvp

    words = np.asarray(structures)
    n = words.shape[1]
    y = words == 2
    z = y | (words == 3)
    phases = _PAULI_Y_PHASES[y.sum(axis=1) % 4]

    flip_groups: Dict[Tuple[int, ...], List[int]] = {}
    for i, flips in enumerate(y | (words == 1)):
        axes = tuple(np.flatnonzero(flips).tolist())
        flip_groups.setdefault(axes, []).append(i)

    groups = []
    for axes, terms in flip_groups.items():
        masks = z[terms]
        support = masks.any(axis=0)
        k = int(support.sum())
        positions = 1 << np.arange(k - 1, -1, -1, dtype=np.int32)
        frequencies = (masks[:, support] @ positions).reshape(-1, 1)
        groups.append(
            (
                axes,
                tuple(2 if active else 1 for active in support),
                1 << k,
                np.asarray(terms, dtype=np.int32),
                frequencies,
                phases[terms],
            )
        )

    def bind_weights(weights: Tensor) -> Callable[[Tensor], Tensor]:
        if isinstance(weights, Sequence):
            weights = backend.stack(
                [backend.convert_to_tensor(w, dtype=dtypestr) for w in weights]
            )
        else:
            weights = backend.convert_to_tensor(weights, dtype=dtypestr)
        diagonals = []
        for axes, shape, size, terms, frequencies, phase in groups:
            coefficients = backend.gather1d(
                weights, backend.convert_to_tensor(terms)
            ) * backend.convert_to_tensor(phase.astype(npdtype))
            values = backend.scatter(
                backend.zeros([size], dtype=dtypestr),
                backend.convert_to_tensor(frequencies),
                coefficients,
                mode="add",
            )
            diagonals.append((axes, backend.reshape(_fwht(values), shape)))

        def mvp(psi: Tensor) -> Tensor:
            original_shape = backend.shape_tuple(psi)
            state = backend.reshape(backend.cast(psi, dtypestr), (2,) * n)
            result = backend.zeros_like(state)
            for axes, diagonal in diagonals:
                flipped = backend.flip(state, axes) if axes else state
                result = result + diagonal * flipped
            return backend.reshape(result, original_shape)

        return mvp

    return bind_weights


def _pauli_parity_signs(b: Any, rows: Tensor, zmask: Any, n: int) -> Tensor:
    """
    Integer signs ``(-1)^popcount(rows & zmask)`` on backend ``b`` (XOR folding).
    """
    p = b.bitwise_and(rows, zmask)
    shift = 1
    while shift < n:
        p = b.bitwise_xor(p, b.right_shift(p, shift))
        shift *= 2
    return 1 - 2 * b.bitwise_and(p, 1)


def _pauli_sum_diagonals_jax_kernel(
    n: int, ngroups: int, dtype: str, group_index: Tensor, zmask: Tensor, coef: Tensor
) -> Tensor:
    """
    Jitted term accumulation of ``_pauli_sum_diagonals`` on jax. It is kept at
    module level so the jit cache is reused across eager calls.
    """
    rows = backend.cast(backend.arange(1 << n), "int32")

    def step(values: Tensor, x: Tuple[Tensor, Tensor, Tensor]) -> Tensor:
        g, z, c = x
        term = c * backend.cast(_pauli_parity_signs(backend, rows, z, n), dtype)
        return backend.scatter(
            values,
            backend.reshape(g, [1, 1]),
            backend.reshape(term, [1, -1]),
            mode="add",
        )

    init = backend.zeros([ngroups, 1 << n], dtype=dtype)
    return backend.scan(step, (group_index, zmask, coef), init)


def _pauli_sum_diagonals(
    ls: Any, weight: Optional[Sequence[float]], host: bool
) -> Tuple[int, Any, Tensor]:
    """
    Decompose a Pauli string sum as ``H = sum_f diag(values[f]) X^flips[f]``.
    Terms are grouped on the host by flip mask. ``values`` of shape ``[G, 2**n]``
    in the global dtype is accumulated in numpy if ``host``, else on the active
    backend: by a jittable and weight-differentiable scan on jax and by an eager
    loop over terms otherwise.

    :return: ``(n, flips, values)`` with ``flips`` the sorted distinct flip masks
        as a numpy array
    :rtype: Tuple[int, Any, Tensor]
    """
    if backend.is_tensor(ls):
        ls = backend.numpy(ls)
    strings = np.asarray(ls).real.astype(np.int64)
    n = strings.shape[1]
    positions = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
    flips, group_index = np.unique(
        ((strings == 1) | (strings == 2)) @ positions, return_inverse=True
    )
    group_index = group_index.reshape(-1)
    zmask = ((strings == 2) | (strings == 3)) @ positions
    ny = np.sum(strings == 2, axis=1) % 4

    b = get_backend("numpy") if host else backend
    if weight is None:
        weight = [1.0] * len(group_index)
    phases = b.convert_to_tensor(_PAULI_Y_PHASES[ny], dtype=dtypestr)
    coef = b.convert_to_tensor(weight, dtype=dtypestr) * phases
    if b.name == "jax":
        kernel = b.jit(_pauli_sum_diagonals_jax_kernel, static_argnums=(0, 1, 2))
        values = kernel(
            n,
            len(flips),
            dtypestr,
            b.convert_to_tensor(group_index.astype(np.int32)),
            b.convert_to_tensor(zmask.astype(np.int32)),
            coef,
        )
        return n, flips, values
    rows = b.cast(b.arange(1 << n), "int32" if n < 31 else "int64")
    acc: List[Any] = [None] * len(flips)
    for t, g in enumerate(group_index):
        term = coef[t] * b.cast(
            _pauli_parity_signs(b, rows, int(zmask[t]), n), dtypestr
        )
        acc[g] = term if acc[g] is None else acc[g] + term
    return n, flips, b.stack(acc)


def _pauli_sum_scipy(ls: Any, weight: Optional[Sequence[float]]) -> Any:
    """
    Canonical scipy CSR matrix of a Pauli string sum, built on the host with exact
    zeros removed. A separate function so the dense diagonals are freed before
    the caller converts the result to a backend format.
    """
    if backend.is_tensor(weight):
        weight = backend.numpy(weight)
    n, flips, values = _pauli_sum_diagonals(ls, weight, True)
    dim, ngroups = 1 << n, len(flips)
    index_dtype = "int32" if dim * ngroups < 2**31 else "int64"
    rows = np.arange(dim, dtype=index_dtype)
    m = csr_matrix(
        (
            values.T.ravel(),
            (rows[:, None] ^ flips.astype(index_dtype)[None, :]).ravel(),
            np.arange(dim + 1, dtype=index_dtype) * ngroups,
        ),
        shape=(dim, dim),
    )
    # in-place row sort, lighter than the argsort used on device
    m.sort_indices()
    m.eliminate_zeros()
    return m


def _pauli_sum_sparse(
    ls: Sequence[Sequence[int]],
    weight: Optional[Sequence[float]],
    numpy: bool,
    csr: bool,
) -> Tensor:
    """
    Shared implementation of ``PauliStringSum2COO`` and ``PauliStringSum2CSR``.

    - traced ``ls`` (jax): sum of per-term ``PauliString2COO`` matrices, since
      grouping needs concrete strings;
    - ``numpy=True``, numpy, tensorflow, cupy: ``_pauli_sum_scipy``, converted
      to the backend format;
    - jax, pytorch: assembled on device, keeping exact zeros.
    """
    if backend.name == "jax" and not numpy:
        from jax.core import Tracer

        if any(isinstance(x, Tracer) for x in backend.tree_flatten(ls)[0]):
            strings = num_to_tensor(ls)
            weight = [1.0] * strings.shape[0] if weight is None else weight
            batch_f = backend.vmap(PauliString2COO, vectorized_argnums=(0, 1))
            rsparse = batch_f(strings, num_to_tensor(weight)).sum(axis=0)
            return backend.sparse_csr_from_coo(rsparse) if csr else rsparse

    if numpy or backend.name not in ("jax", "pytorch"):
        m = _pauli_sum_scipy(ls, weight)
        if not csr:
            m = m.tocoo()
        if numpy or backend.name == "numpy":
            return m
        if csr:
            return backend.csr_sparse_matrix_from_numpy(m)
        return backend.coo_sparse_matrix_from_numpy(m)

    n, flips, values = _pauli_sum_diagonals(ls, weight, False)
    dim, ngroups = 1 << n, len(flips)
    index_dtype = "int32" if dim * ngroups < 2**31 else "int64"
    rows = backend.cast(backend.arange(dim), index_dtype)
    flips_t = backend.cast(backend.convert_to_tensor(flips), index_dtype)
    if csr or backend.name == "pytorch":
        # row-major CSR with sorted columns; for torch, a COO converted from it
        # is flagged coalesced, which torch sparse matmul needs for its fast path
        cols = backend.bitwise_xor(
            backend.reshape(rows, [-1, 1]), backend.reshape(flips_t, [1, -1])
        )
        order = backend.cast(backend.argsort(cols, axis=1), index_dtype)
        flat = backend.reshape(order + backend.reshape(rows, [-1, 1]) * ngroups, [-1])
        m = backend.csr_sparse_matrix(
            backend.cast(backend.arange(dim + 1), index_dtype) * ngroups,
            backend.gather1d(backend.reshape(cols, [-1]), flat),
            backend.gather1d(backend.reshape(backend.transpose(values), [-1]), flat),
            (dim, dim),
        )
        return m if csr else m.to_sparse_coo()
    # jax COO stays group-major: row-sorted BCOO matvec is much slower on GPU
    cols = backend.bitwise_xor(
        backend.reshape(rows, [1, -1]), backend.reshape(flips_t, [-1, 1])
    )
    rows = backend.tile(backend.reshape(rows, [1, -1]), [ngroups, 1])
    indices = backend.stack(
        [backend.reshape(rows, [-1]), backend.reshape(cols, [-1])], axis=1
    )
    return backend.coo_sparse_matrix(indices, backend.reshape(values, [-1]), (dim, dim))


def PauliStringSum2COO(
    ls: Sequence[Sequence[int]],
    weight: Optional[Sequence[float]] = None,
    numpy: bool = False,
) -> Tensor:
    """
    Generate sparse tensor from Pauli string sum.
    Works with any backend; set ``numpy=True`` to obtain a ``scipy`` sparse matrix.

    :param ls: 2D Tensor, each row is for a Pauli string,
        e.g. [1, 0, 0, 3, 2] is for :math:`X_0Z_3Y_4`
    :type ls: Sequence[Sequence[int]]
    :param weight: 1D Tensor, each element corresponds the weight for each Pauli string
        defaults to None (all Pauli strings weight 1.0)
    :type weight: Optional[Sequence[float]], optional
    :param numpy: default False. If True, return scipy coo
        else return backend compatible sparse tensor
    :type numpy: bool
    :return: the COO sparse matrix
    :rtype: Tensor

    .. note::
        Host-built matrices (``numpy=True`` and the numpy, tensorflow and cupy
        backends) are in canonical row-major order with explicit zeros removed.
        The jax and pytorch backends assemble the matrix on device: it stores
        one entry per distinct X/Y flip pattern per row, keeping exact
        cancellations as explicit zeros. With jax, both construction paths are
        jittable and differentiable with respect to ``weight``: concrete ``ls``
        is grouped on the host as above, while a traced ``ls`` sums one matrix
        per term, which is faster to rebuild inside ``jit`` but stores one entry
        per term per row and is slower for matvec. With pytorch, the matrix is
        built on the default device and is not differentiable with respect to
        ``weight``.

    .. note::
        For structured operators beyond qubit Pauli strings, see `TenCirPauli
        <https://github.com/tensorcircuit/TenCirPauli>`_. Its operator layer
        includes fermionic, bosonic, qudit, and hybrid operators, with sparse
        and matrix-free targets.
    """
    return _pauli_sum_sparse(ls, weight, numpy, csr=False)


PauliStringSum2COO_numpy = partial(PauliStringSum2COO, numpy=True)


def PauliStringSum2CSR(
    ls: Sequence[Sequence[int]],
    weight: Optional[Sequence[float]] = None,
    numpy: bool = False,
) -> Tensor:
    """
    Generate CSR sparse matrix from Pauli string sum.
    Works with any backend; set ``numpy=True`` to obtain a ``scipy`` CSR matrix.
    TensorFlow has no CSR format, so a COO ``tf.SparseTensor`` is returned with a warning.

    :param ls: 2D Tensor, each row is for a Pauli string,
        e.g. [1, 0, 0, 3, 2] is for :math:`X_0Z_3Y_4`
    :type ls: Sequence[Sequence[int]]
    :param weight: 1D Tensor, each element corresponds the weight for each Pauli string
        defaults to None (all Pauli strings weight 1.0)
    :type weight: Optional[Sequence[float]], optional
    :param numpy: default False. If True, return scipy csr
        else return backend compatible sparse tensor
    :type numpy: bool
    :return: the CSR sparse matrix
    :rtype: Tensor
    """
    if backend.name == "tensorflow" and not numpy:
        warnings.warn(
            "TensorFlow has no CSR sparse format; returning a COO SparseTensor."
        )
        return _pauli_sum_sparse(ls, weight, numpy, csr=False)
    return _pauli_sum_sparse(ls, weight, numpy, csr=True)


PauliStringSum2CSR_numpy = partial(PauliStringSum2CSR, numpy=True)


def PauliStringSum2COO_tf(
    ls: Sequence[Sequence[int]], weight: Optional[Sequence[float]] = None
) -> Tensor:
    """
    Generate tensorflow sparse matrix from Pauli string sum
    [deprecated]

    :param ls: 2D Tensor, each row is for a Pauli string,
        e.g. [1, 0, 0, 3, 2] is for :math:`X_0Z_3Y_4`
    :type ls: Sequence[Sequence[int]]
    :param weight: 1D Tensor, each element corresponds the weight for each Pauli string
        defaults to None (all Pauli strings weight 1.0)
    :type weight: Optional[Sequence[float]], optional
    :return: the tensorflow coo sparse matrix
    :rtype: Tensor
    """
    import tensorflow as tf

    nterms = len(ls)
    n = len(ls[0])
    s = 0b1 << n
    if weight is None:
        weight = [1.0] * nterms
    if not (isinstance(weight, tf.Tensor) or isinstance(weight, tf.Variable)):
        weight = tf.constant(weight, dtype=getattr(tf, dtypestr))
    rsparse = tf.SparseTensor(
        indices=tf.constant([[0, 0]], dtype=tf.int64),
        values=tf.constant([0.0], dtype=weight.dtype),  # type: ignore
        dense_shape=(s, s),
    )
    for i in range(nterms):
        rsparse = tf.sparse.add(rsparse, PauliString2COO(ls[i], weight[i]))  # type: ignore
        # very slow sparse.add?
    return rsparse


def PauliString2COO(l: Sequence[int], weight: Optional[float] = None) -> Tensor:
    """
    Generate sparse matrix from Pauli string sum

    :param l: 1D Tensor representing for a Pauli string,
        e.g. [1, 0, 0, 3, 2] is for :math:`X_0Z_3Y_4`
    :type l: Sequence[int]
    :param weight: the weight for the Pauli string
        defaults to None (all Pauli strings weight 1.0)
    :type weight: Optional[float], optional
    :return: the tensorflow sparse matrix
    :rtype: Tensor
    """
    n = len(l)
    l = num_to_tensor(l, dtype=idtypestr)
    one = num_to_tensor(0b1, dtype=idtypestr)
    idx_x = num_to_tensor(0b0, dtype=idtypestr)
    idx_y = num_to_tensor(0b0, dtype=idtypestr)
    idx_z = num_to_tensor(0b0, dtype=idtypestr)
    for j in range(n):
        oh = backend.onehot(l[j], 4)
        s = backend.left_shift(one, n - j - 1)
        oh = backend.cast(oh, dtype=idtypestr)
        idx_x += oh[1] * s
        idx_y += oh[2] * s
        idx_z += oh[3] * s

    if weight is None:
        weight = num_to_tensor(1.0, dtype=dtypestr)
    return ps2coo_core(idx_x, idx_y, idx_z, weight, n)


def ps2coo_core(
    idx_x: Tensor, idx_y: Tensor, idx_z: Tensor, weight: Tensor, nqubits: int
) -> Tuple[Tensor, Tensor]:
    s = 0b1 << nqubits
    idx1 = num_to_tensor(backend.arange(s), dtype=idtypestr)
    idx2 = (idx1 ^ idx_x) ^ (idx_y)
    indices = backend.transpose(backend.stack([idx1, idx2]))
    signs = _pauli_parity_signs(backend, idx1, idx_y | idx_z, nqubits)
    ny = 0
    for i in range(nqubits):
        # how many 1 contained in idx_y
        ny += backend.right_shift(idx_y, i) & 0b1
    ny = backend.mod(ny, 4)
    values = (
        num_to_tensor(signs) * ((num_to_tensor(-1.0j) ** num_to_tensor(ny))) * weight
    )
    return backend.coo_sparse_matrix(indices=indices, values=values, shape=(s, s))  # type: ignore


# measurement results and transformations and correlations below


def count_s2d(
    srepr: Tuple[Tensor, Tensor], n: int, dim: Optional[int] = None
) -> Tensor:
    """
    measurement shots results, sparse tuple representation to dense representation
    count_vector to count_tuple

    :param srepr: (indices, values) tuple of nonzero shot-count entries
    :type srepr: Tuple[Tensor, Tensor]
    :param n: number of qubits
    :type n: int
    :param dim: local Hilbert-space dimension, defaults to None (treated as 2)
    :type dim: int, optional
    :return: dense count vector of shape [dim**n]
    :rtype: Tensor
    """
    dim = 2 if dim is None else dim
    # ``mode="add"``: jittable ``sample2count`` pads with index -1 and count 0,
    # which must not overwrite the last entry
    return backend.scatter(
        backend.cast(backend.zeros([dim**n]), srepr[1].dtype),
        backend.reshape(srepr[0], [-1, 1]),
        srepr[1],
        mode="add",
    )


counts_v2t = count_s2d


def count_d2s(drepr: Tensor, eps: float = 1e-7) -> Tuple[Tensor, Tensor]:
    """
    measurement shots results, dense representation to sparse tuple representation
    The output length depends on input values, so this function is not JIT-compatible.
    count_tuple to count_vector

    :Example:

    >>> tc.quantum.counts_d2s(np.array([0.1, 0, -0.3, 0.2]))
    (array([0, 2, 3]), array([ 0.1, -0.3,  0.2]))

    :param drepr: dense count vector of shape [dim**n]
    :type drepr: Tensor
    :param eps: cutoff to determine nonzero elements, defaults to 1e-7
    :type eps: float, optional
    :return: (indices, values) of entries with absolute value greater than eps
    :rtype: Tuple[Tensor, Tensor]
    """
    drepr = backend.convert_to_tensor(drepr)
    mask = backend.abs(drepr) > eps
    indices = backend.where(mask)[0]
    if backend.name == "tensorflow":
        indices = backend.cast(indices, "int32")
    return indices, drepr[mask]


count_t2v = count_d2s


def sample_int2bin(sample: Tensor, n: int, dim: Optional[int] = None) -> Tensor:
    """
    Convert linear-index samples to per-site digits (base-d).

    :param sample: shape [trials], integers in [0, d**n)
    :type sample: Tensor
    :param n: number of sites
    :type n: int
    :param dim: local dimension, defaults to 2
    :type dim: int, optional
    :return: shape [trials, n], entries in [0, d-1]
    :rtype: Tensor
    """
    dim = 2 if dim is None else dim
    if dim == 2:
        return backend.mod(
            backend.right_shift(sample[..., None], backend.reverse(backend.arange(n))),
            2,
        )
    else:
        pos = backend.reverse(backend.arange(n))
        base = backend.power(dim, pos)
        digits = backend.mod(
            backend.floor_divide(sample[..., None], base),  # ⌊sample / d**pos⌋
            dim,
        )
        return backend.cast(digits, "int32")


def sample_bin2int(sample: Tensor, n: int, dim: Optional[int] = None) -> Tensor:
    """
    bin sample to int sample

    :param sample: in shape [trials, n] of elements (0, 1)
    :type sample: Tensor
    :param n: number of sites
    :type n: int
    :param dim: local dimension, defaults to 2
    :type dim: int, optional
    :return: in shape [trials]
    :rtype: Tensor
    """
    dim = 2 if dim is None else dim
    power = backend.convert_to_tensor([dim**j for j in reversed(range(n))])
    return backend.sum(sample * power, axis=-1)


def sample2count(
    sample: Tensor,
    n: int,
    jittable: bool = True,
    dim: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """
    sample_int to count_tuple (indices, counts), size = d**n

    :param sample: linear-index samples, shape [shots]
    :type sample: Tensor
    :param n: number of sites
    :type n: int
    :param jittable: whether to return fixed-size outputs (backend dependent)
    :type jittable: bool
    :param dim: local dimension per site, default 2 (qubit)
    :type dim: int, optional
    :return: (unique_indices, counts)
    :rtype: Tuple[Tensor, Tensor]
    """
    dim = 2 if dim is None else dim
    size = dim**n
    if not jittable:
        results = backend.unique_with_counts(sample)  # non-jittable
    else:  # jax specified / fixed-size
        results = backend.unique_with_counts(sample, size=size, fill_value=-1)
    return results


def count_vector2dict(
    count: Tensor, n: int, key: str = "bin", dim: Optional[int] = None
) -> Dict[Any, int]:
    """
    Convert count_vector to count_dict_bin or count_dict_int.
    For d>10 cases, a base-d string (0-9A-Z) is used.

    :param count: tensor in shape [d**n]
    :type count: Tensor
    :param n: number of sites
    :type n: int
    :param key: can be "int" or "bin", defaults to "bin"
    :type key: str, optional
    :param dim: local dimension (default 2)
    :type dim: int, optional
    :return: mapping from configuration to count
    :rtype: Dict[Any, int]
    """
    from .interfaces import which_backend

    dim = 2 if dim is None else dim
    b = which_backend(count)
    values = b.numpy(count).tolist()
    if key == "int":
        return dict(enumerate(values))
    labels = _encode_basis_labels(np.arange(dim**n), n, dim)
    return dict(zip(labels, values))


def count_tuple2dict(
    count: Tuple[Tensor, Tensor], n: int, key: str = "bin", dim: Optional[int] = None
) -> Dict[Any, int]:
    """
    count_tuple to count_dict_bin or count_dict_int

    :param count: count_tuple format (indices, counts)
    :type count: Tuple[Tensor, Tensor]
    :param n: number of sites (qubits or qudits)
    :type n: int
    :param key: can be "int" or "bin", defaults to "bin"
    :type key: str, optional
    :param dim: local dimension, defaults to 2
    :type dim: int, optional
    :return: count_dict
    :rtype: Dict[Any, int]
    """
    dim = 2 if dim is None else dim
    indices = backend.numpy(count[0]).tolist()
    values = backend.numpy(count[1]).tolist()
    out_int = {i: j for i, j in zip(indices, values) if i >= 0}
    if key == "int":
        return out_int
    index = np.array(list(out_int), dtype=np.int64)
    labels = _encode_basis_labels(index, n, dim)
    return dict(zip(labels, out_int.values()))


@partial(arg_alias, alias_dict={"counts": ["shots"], "format": ["format_"]})
def measurement_counts(
    state: Tensor,
    counts: Optional[int] = 8192,
    format: str = "count_vector",
    is_prob: bool = False,
    random_generator: Optional[Any] = None,
    status: Optional[Tensor] = None,
    jittable: bool = False,
    dim: Optional[int] = None,
) -> Any:
    r"""
    Simulate the measuring of each qubit of ``p`` in the computational basis,
    thus producing output like that of ``qiskit``.

    Six formats of measurement counts results:

    "sample_int": # np.array([0, 0])

    "sample_bin": # [np.array([1, 0]), np.array([1, 0])]

    "count_vector": # np.array([2, 0, 0, 0])

    "count_tuple": # (np.array([0]), np.array([2]))

    "count_dict_bin": # {"00": 2, "01": 0, "10": 0, "11": 0}
    / for cases d\in [10, 36], "10" -> "A", ..., "35" -> "Z"

    "count_dict_int": # {0: 2, 1: 0, 2: 0, 3: 0}

    :Example:

    >>> n = 4
    >>> w = tc.backend.ones([2**n])
    >>> tc.quantum.measurement_results(w, counts=3, format="sample_bin", jittable=True)
    array([[0, 0, 1, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 1]])
    >>> tc.quantum.measurement_results(w, counts=3, format="sample_int", jittable=True)
    array([ 7, 15, 11])
    >>> tc.quantum.measurement_results(w, counts=3, format="count_vector", jittable=True)
    array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1])
    >>> tc.quantum.measurement_results(w, counts=3, format="count_tuple")
    (array([1, 2, 8]), array([1, 1, 1]))
    >>> tc.quantum.measurement_results(w, counts=3, format="count_dict_bin")
    {'0001': 1, '0011': 1, '1101': 1}
    >>> tc.quantum.measurement_results(w, counts=3, format="count_dict_int")
    {3: 1, 6: 2}

    :param state: The quantum state, assumed to be normalized, as either a ket or density operator.
    :type state: Tensor
    :param counts: The number of counts to perform.
    :type counts: int
    :param format: defaults to be "direct", see supported format above
    :type format: str
    :param is_prob: if True, the `state` is directly regarded as a probability list,
        defaults to be False
    :type is_prob: bool
    :param random_generator: random_generator, defaults to None
    :type random_generator: Optional[Any]
    :param status: external randomness given by tensor uniformly from [0, 1],
        if set, can overwrite random_generator
    :type status: Optional[Tensor]
    :param jittable: if True, jax backend try using a jittable count, defaults to False
    :type jittable: bool
    :return: The counts for each bit string measured.
    :rtype: Tuple[]
    """
    if is_prob:
        pi = state / backend.sum(state)
    else:
        shape = backend.shape_tuple(state)
        if len(shape) == 2 and shape[0] == shape[1]:
            state = state / backend.trace(state)
            pi = backend.abs(backend.diagonal(state))
        else:
            state = state / backend.norm(state)
            pi = backend.real(backend.conj(state) * state)
        pi = backend.reshape(pi, [-1])

    local_d = 2 if dim is None else dim
    total_dim = int(backend.shape_tuple(pi)[0])
    n = _infer_num_sites(total_dim, local_d)

    if (counts is None) or counts <= 0:
        if format == "count_vector":
            return pi
        elif format == "count_tuple":
            return count_d2s(pi)
        elif format == "count_dict_bin":
            return count_vector2dict(pi, n, key="bin", dim=local_d)
        elif format == "count_dict_int":
            return count_vector2dict(pi, n, key="int", dim=local_d)
        else:
            raise ValueError(f"unsupported format {format} for analytical measurement")
    else:
        raw_counts = backend.probability_sample(
            counts, pi, status=status, g=random_generator
        )
        # if random_generator is None:
        # raw_counts = backend.implicit_randc(drange, shape=counts, p=pi)
        # else:
        # raw_counts = backend.stateful_randc(
        # random_generator, a=drange, shape=counts, p=pi
        # )
        return sample2all(raw_counts, n, format=format, jittable=jittable, dim=local_d)


measurement_results = measurement_counts


@partial(arg_alias, alias_dict={"format": ["format_"]})
def sample2all(
    sample: Tensor,
    n: int,
    format: str = "count_vector",
    jittable: bool = False,
    dim: Optional[int] = None,
) -> Any:
    """
    transform ``sample_int`` or ``sample_bin`` results to other forms specified by ``format``

    :param sample: measurement shots results in ``sample_int`` (shape [shots]) or ``sample_bin`` (shape [shots, n])
    :type sample: Tensor
    :param n: number of sites
    :type n: int
    :param format: see :py:func:`tensorcircuit.quantum.measurement_results`, defaults to "count_vector"
    :type format: str, optional
    :param jittable: if True, jax backend returns ``count_tuple`` padded to the fixed size ``d**n``
        so that it can be jitted, defaults to False; ``count_vector`` is always jittable
    :type jittable: bool, optional
    :param dim: local dimension (2 for qubit; >2 for qudit), defaults to 2
    :type dim: Optional[int]
    :return: measurement results specified as ``format``
    :rtype: Any
    """
    dim = 2 if dim is None else int(dim)
    n_max_d = int(32 / np.log2(dim))
    if n > n_max_d:
        assert (
            len(backend.shape_tuple(sample)) == 2
        ), f"n>{n_max_d} is only supported for ``sample_bin``"
        if format == "sample_bin":
            return sample
        if format == "count_dict_bin":
            labels = _encode_basis_labels(backend.numpy(sample), n, dim)
            return dict(Counter(labels))
        raise ValueError(f"n={n} is too large for measurement representaion: {format}")

    if len(backend.shape_tuple(sample)) == 1:
        if format == "sample_bin":
            return sample_int2bin(sample, n, dim=dim)
        sample_int = sample
    elif len(backend.shape_tuple(sample)) == 2:
        if format == "sample_bin":
            return sample
        sample_int = sample_bin2int(sample, n, dim=dim)
    else:
        raise ValueError("unrecognized tensor shape for sample")

    if format == "sample_int":
        return sample_int
    elif format == "count_vector":
        # the backend default integer dtype, as the counts of ``sample2count``
        count_dtype = backend.dtype(backend.arange(1))
        return backend.scatter(
            backend.zeros([dim**n], dtype=count_dtype),
            backend.reshape(sample_int, [-1, 1]),
            backend.ones_like(sample_int, dtype=count_dtype),
            mode="add",
        )
    else:
        count_tuple = sample2count(sample_int, n, jittable=jittable, dim=dim)
        if format == "count_tuple":
            return count_tuple
        elif format == "count_dict_bin":
            return count_tuple2dict(count_tuple, n, key="bin", dim=dim)
        elif format == "count_dict_int":
            return count_tuple2dict(count_tuple, n, key="int", dim=dim)
        else:
            raise ValueError(
                "unsupported format %s for finite shots measurement" % format
            )


def spin_by_basis(n: int, m: int, elements: Tuple[int, int] = (1, -1)) -> Tensor:
    """
    Generate all n-bitstrings as an array, each row is a bitstring basis.
    Return m-th col.

    :Example:

    >>> qu.spin_by_basis(2, 1)
    array([ 1, -1,  1, -1])

    :param n: length of a bitstring
    :type n: int
    :param m: m<n,
    :type m: int
    :param elements: the binary elements to generate, default is (1, -1).
    :type elements: Tuple[int, int], optional
    :return: The value for the m-th position in bitstring when going through
        all bitstring basis.
    :rtype: Tensor
    """
    s = backend.tile(
        backend.cast(
            backend.convert_to_tensor(np.array([[elements[0]], [elements[1]]])), "int32"
        ),
        [2**m, int(2 ** (n - m - 1))],
    )
    return backend.reshape(s, [-1])


def correlation_from_samples(index: Sequence[int], results: Tensor, n: int) -> Tensor:
    r"""
    Compute :math:`\prod_{i\in \\text{index}} s_i (s=\pm 1)`,
    Results is in the format of "sample_int" or "sample_bin"

    :param index: list of int, indicating the position in the bitstring
    :type index: Sequence[int]
    :param results: sample tensor
    :type results: Tensor
    :param n: number of qubits
    :type n: int
    :return: Correlation expectation from measurement shots
    :rtype: Tensor
    """
    if len(backend.shape_tuple(results)) == 1:
        if isinstance(index, (list, tuple, range, np.ndarray)) and all(
            isinstance(i, (int, np.integer)) for i in index
        ):
            positions = range(n - 1, -1, -1)
            shifts = [positions[i] for i in index]
            r = backend.right_shift(results, shifts[0])
            for shift in shifts[1:]:
                r = backend.bitwise_xor(r, backend.right_shift(results, shift))
            r = 1 - 2 * backend.cast(backend.bitwise_and(r, 1), rdtypestr)
            return backend.mean(r)
        results = sample_int2bin(results, n)
    r = 1 - 2 * backend.cast(results[:, index[0]], rdtypestr)
    for i in index[1:]:
        r = r * (1 - 2 * backend.cast(results[:, i], rdtypestr))
    return backend.mean(r)


def correlation_from_counts(index: Sequence[int], results: Tensor) -> Tensor:
    r"""
    Compute :math:`\prod_{i\in \\text{index}} s_i`,
    where the (unnormalized) counts for each bitstring are given as a vector ``results``.
    ``results`` is in the format of "count_vector" and is normalized internally.

    :Example:

    >>> prob = tc.array_to_tensor(np.array([0.6, 0.4, 0, 0]))
    >>> qu.correlation_from_counts([0, 1], prob)
    (0.20000002+0j)
    >>> qu.correlation_from_counts([1], prob)
    (0.20000002+0j)

    :param index: list of int, indicating the position in the bitstring
    :type index: Sequence[int]
    :param results: count vector of shape 2^n (normalized internally to a probability vector)
    :type results: Tensor
    :return: Correlation expectation from measurement shots.
    :rtype: Tensor
    """
    results = backend.reshape(results, [-1])
    results = backend.cast(results, rdtypestr)
    results /= backend.sum(results)
    n = int(np.log(results.shape[0]) / np.log(2))
    for i in index:
        results = results * backend.cast(spin_by_basis(n, i), results.dtype)
    return backend.sum(results)


# @op2tensor
# def purify(rho):
#     """
#     Take state rho and purify it into a wavefunction of squared dimension.
#     """
#     d = rho.shape[0]
#     evals, vs = backend.eigh(rho)
#     evals = backend.relu(evals)
#     psi = np.zeros(shape=(d ** 2, 1), dtype=complex)
#     for i, lbd in enumerate(lbd):
#         psi += lbd * kron(vs[:, [i]], basis_vec(i, d))
#     return psi

# Re-export after QuOperator and the subsystem helpers are defined.
from .quantities import (  # pylint: disable=unused-import
    op2tensor,
    entropy,
    anti_flatness,
    trace_product,
    entanglement_entropy,
    entanglement_anti_flatness,
    reduced_wavefunction,
    reduced_density_matrix,
    free_energy,
    renyi_entropy,
    _fwht,
    stabilizer_renyi_entropy,
    renyi_free_energy,
    taylorlnm,
    truncated_free_energy,
    partial_transpose,
    entanglement_negativity,
    log_negativity,
    trace_distance,
    fidelity,
    gibbs_state,
    double_state,
    mutual_information,
)
