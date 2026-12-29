"""
Constants and setups
"""

# pylint: disable=invalid-name

import logging
import sys
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from functools import partial, reduce, wraps, lru_cache
from operator import mul
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import opt_einsum
import tensornetwork as tn
from tensornetwork.backend_contextmanager import get_default_backend
from networkx.utils import UnionFind

from .backends.numpy_backend import NumpyBackend
from .backends import get_backend
from .backends.backend_factory import _normalize_backend_name

logger = logging.getLogger(__name__)

## monkey patch
_NODE_CREATION_COUNTER = 0
_original_node_init = tn.Node.__init__
_original_copynode_init = tn.CopyNode.__init__


@wraps(_original_node_init)
def _patched_node_init(self: Any, *args: Any, **kwargs: Any) -> None:
    """Patched Node.__init__ to add a stable creation ID."""
    global _NODE_CREATION_COUNTER
    _original_node_init(self, *args, **kwargs)
    self._stable_id_ = _NODE_CREATION_COUNTER
    _NODE_CREATION_COUNTER += 1


@wraps(_original_copynode_init)
def _patched_copynode_init(self: Any, *args: Any, **kwargs: Any) -> None:
    """Patched CopyNode.__init__ to add a stable creation ID."""
    global _NODE_CREATION_COUNTER
    _original_copynode_init(self, *args, **kwargs)
    self._stable_id_ = _NODE_CREATION_COUNTER
    _NODE_CREATION_COUNTER += 1


tn.Node.__init__ = _patched_node_init
tn.CopyNode.__init__ = _patched_copynode_init


def _get_edge_stable_key(edge: tn.Edge) -> Tuple[int, int, int, int]:
    n1, n2 = edge.node1, edge.node2
    id1 = getattr(n1, "_stable_id_", -1)
    id2 = getattr(n2, "_stable_id_", -1) if n2 is not None else -2  # -2 for dangling

    if id1 > id2 or (id1 == id2 and edge.axis1 > edge.axis2):
        id1, id2, ax1, ax2 = id2, id1, edge.axis2, edge.axis1
    else:
        ax1, ax2 = edge.axis1, edge.axis2
    return (id1, ax1, id2, ax2)


def sorted_edges(edges: Iterable[tn.Edge]) -> List[tn.Edge]:
    return sorted(edges, key=_get_edge_stable_key)


def get_subgraph_dangling(nodes: Iterable[tn.AbstractNode]) -> Set[tn.Edge]:
    """
    Linear-time replacement of ``tn.get_subgraph_dangling``: return edges that
    are dangling or connect ``nodes`` to nodes outside of the collection.
    """
    nodes_set = set(nodes)
    output = set()
    for node in nodes_set:
        for edge in node.edges:
            if (
                edge.is_dangling()
                or edge.node1 not in nodes_set
                or edge.node2 not in nodes_set
            ):
                output.add(edge)
    return output


package_name = "tensorcircuit"
thismodule = sys.modules[__name__]
dtypestr = "complex64"
rdtypestr = "float32"
idtypestr = "int32"
npdtype = np.complex64
backend: NumpyBackend = get_backend("numpy")
contractor = tn.contractors.auto
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# these above lines are just for mypy, it is not very good at evaluating runtime object


def _set_global_contractor(contractor_fn: Callable[..., Any]) -> None:
    for module in sys.modules:
        if module.startswith(package_name):
            setattr(sys.modules[module], "contractor", contractor_fn)


def set_tensornetwork_backend(
    backend: Optional[str] = None, set_global: bool = True
) -> Any:
    r"""To set the runtime backend of tensorcircuit.

    Note: ``tc.set_backend`` and ``tc.cons.set_tensornetwork_backend`` are the same.

    :Example:

    >>> tc.set_backend("numpy")
    numpy_backend
    >>> tc.gates.num_to_tensor(0.1)
    array(0.1+0.j, dtype=complex64)
    >>>
    >>> tc.set_backend("tensorflow")
    tensorflow_backend
    >>> tc.gates.num_to_tensor(0.1)
    <tf.Tensor: shape=(), dtype=complex64, numpy=(0.1+0j)>
    >>>
    >>> tc.set_backend("pytorch")
    pytorch_backend
    >>> tc.gates.num_to_tensor(0.1)
    tensor(0.1000+0.j)
    >>>
    >>> tc.set_backend("jax")
    jax_backend
    >>> tc.gates.num_to_tensor(0.1)
    DeviceArray(0.1+0.j, dtype=complex64)

    :param backend: "numpy", "tensorflow", "jax", "pytorch". defaults to None,
        which gives the same behavior as ``tensornetwork.backend_contextmanager.get_default_backend()``.
    :type backend: Optional[str], optional
    :param set_global: Whether the object should be set as global.
    :type set_global: bool
    :return: The `tc.backend` object that with all registered universal functions.
    :rtype: backend object
    """
    if not backend:
        backend = get_default_backend()
    if isinstance(backend, str):
        backend = _normalize_backend_name(backend)
    backend_obj = get_backend(backend)
    if set_global:
        tn.set_default_backend(backend)
        for name, module in sys.modules.copy().items():
            if name.startswith(package_name) and module is not None:
                setattr(module, "backend", backend_obj)
    return backend_obj


set_backend = set_tensornetwork_backend

set_tensornetwork_backend()


def set_function_backend(backend: Optional[str] = None) -> Callable[..., Any]:
    """
    Function decorator to set function-level runtime backend

    :param backend: "numpy", "tensorflow", "jax", "pytorch", defaults to None
    :type backend: Optional[str], optional
    :return: Decorated function
    :rtype: Callable[..., Any]
    """

    def wrapper(f: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(f)
        def newf(*args: Any, **kws: Any) -> Any:
            old_backend = getattr(thismodule, "backend").name
            set_backend(backend)
            try:
                r = f(*args, **kws)
            finally:
                set_backend(old_backend)
            return r

        return newf

    return wrapper


@contextmanager
def runtime_backend(backend: Optional[str] = None) -> Iterator[Any]:
    """
    Context manager to set with-level runtime backend

    :param backend: "numpy", "tensorflow", "jax", "pytorch", defaults to None
    :type backend: Optional[str], optional
    :yield: the backend object
    :rtype: Iterator[Any]
    """
    old_backend = getattr(thismodule, "backend").name
    K = set_backend(backend)
    try:
        yield K
    finally:
        set_backend(old_backend)


def set_dtype(dtype: Optional[str] = None, set_global: bool = True) -> Tuple[str, str]:
    """
    Set the global runtime numerical dtype of tensors.

    :param dtype: "complex64"/"float32" or "complex128"/"float64",
        defaults to None, which is equivalent to "complex64".
    :type dtype: Optional[str], optional
    :return: complex dtype str and the corresponding real dtype str
    :rtype: Tuple[str, str]
    """
    if not dtype:
        dtype = "complex64"

    if dtype == "complex64":
        rdtype = "float32"
    elif dtype == "complex128":
        rdtype = "float64"
    elif dtype == "float32":
        dtype = "complex64"
        rdtype = "float32"
    elif dtype == "float64":
        dtype = "complex128"
        rdtype = "float64"
    else:
        raise ValueError(f"Unsupported data type: {dtype}")

    if dtype == "complex128":
        idtype = "int64"
    else:
        idtype = "int32"

    try:
        from jax import config
    except ImportError:
        config = None  # type: ignore

    if config is not None:
        if dtype == "complex128":
            config.update("jax_enable_x64", True)
        elif dtype == "complex64":
            config.update("jax_enable_x64", False)

    if set_global:
        npdtype = getattr(np, dtype)
        for module in sys.modules:
            if module.startswith(package_name):
                setattr(sys.modules[module], "dtypestr", dtype)
                setattr(sys.modules[module], "rdtypestr", rdtype)
                setattr(sys.modules[module], "idtypestr", idtype)
                setattr(sys.modules[module], "npdtype", npdtype)

        from .gates import meta_gate

        meta_gate()
    return dtype, rdtype


get_dtype = partial(set_dtype, set_global=False)

set_dtype()


def set_function_dtype(dtype: Optional[str] = None) -> Callable[..., Any]:
    """
    Function decorator to set function-level numerical dtype

    :param dtype: "complex64" or "complex128", defaults to None
    :type dtype: Optional[str], optional
    :return: The decorated function
    :rtype: Callable[..., Any]
    """

    def wrapper(f: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(f)
        def newf(*args: Any, **kws: Any) -> Any:
            old_dtype = getattr(thismodule, "dtypestr")
            set_dtype(dtype)
            r = f(*args, **kws)
            set_dtype(old_dtype)
            return r

        return newf

    return wrapper


@contextmanager
def runtime_dtype(dtype: Optional[str] = None) -> Iterator[Tuple[str, str]]:
    """
    Context manager to set with-level runtime dtype

    :param dtype: "complex64" or "complex128", defaults to None ("complex64")
    :type dtype: Optional[str], optional
    :yield: complex dtype str and real dtype str
    :rtype: Iterator[Tuple[str, str]]
    """
    old_dtype = getattr(thismodule, "dtypestr")
    dtuple = set_dtype(dtype)
    yield dtuple
    set_dtype(old_dtype)


# here below comes other contractors (just works,
# but correctness has not been extensively tested for some of them)


def _sizen(node: tn.Node, is_log: bool = False) -> int:
    s = reduce(mul, node.tensor.shape + (1,))
    if is_log:
        return int(np.log2(s))
    return s  # type: ignore


def _merge_single_gates(
    nodes: List[Any], total_size: Optional[int] = None
) -> Tuple[List[Any], int]:
    # O(n) rewrite of the original (O(n^2)) implementation:
    #   * ``nodes`` is mutated in place via tombstones; ``node_pos`` maps
    #     ``id(node) -> slot index`` so endpoint lookup is O(1) instead of an
    #     ``enumerate`` scan, and removal is a tombstone instead of an O(n)
    #     ``_multi_remove`` rebuild. Slot indices never shift, which preserves
    #     the exact relative order of the original compacted list (a single
    #     tombstone-compaction pass runs at the end).
    #   * ``queue`` is a deque with lazy deletion (``in_queue`` alive set):
    #     push-front / pop-front are O(1), and endpoint removal just marks the
    #     id dead, skipping it when it next reaches the front. Each id is added
    #     at most once, so total deque churn is O(n).
    nodes = list(nodes)
    if total_size is None:
        total_size = sum(_sizen(t) for t in nodes)
    node_pos: Dict[int, int] = {id(n): i for i, n in enumerate(nodes)}
    queue = deque(n for n in nodes if len(n.tensor.shape) <= 2)
    in_queue: Set[int] = {id(n) for n in queue}
    while queue:
        # pop stale front entries left behind by lazy endpoint removal
        while queue and id(queue[0]) not in in_queue:
            queue.popleft()
        if not queue:
            break
        n0 = queue[0]
        # n0 is consumed this iteration regardless of the branch taken below
        in_queue.discard(id(n0))
        try:
            n0[0]
        except IndexError:
            continue
        if n0[0].is_dangling():
            try:
                e0 = n0[1]
            except IndexError:
                continue
            if e0.is_dangling():
                continue
        else:
            e0 = n0[0]
        # capture endpoint ids / positions before ``contract_parallel``,
        # which disables ``e0`` and makes ``e0.node1``/``e0.node2`` inaccessible
        ep1, ep2 = e0.node1, e0.node2
        id1, id2 = id(ep1), id(ep2)
        i1 = node_pos[id1]
        i2 = node_pos[id2]
        new_node = tn.contract_parallel(e0)
        total_size += _sizen(new_node)

        logger.debug(
            _sizen(new_node, is_log=True),
        )
        # drop both endpoints from the queue (n0 already discarded above)
        in_queue.discard(id1)
        in_queue.discard(id2)
        if i1 != i2:
            # two distinct endpoints: tombstone the earlier slot, place
            # new_node at the later slot (matches the original which removed
            # njs[0] and reused njs[1] for new_node)
            early, late = (i1, i2) if i1 < i2 else (i2, i1)
            del node_pos[id1]
            del node_pos[id2]
            nodes[early] = None  # tombstone
            nodes[late] = new_node
            node_pos[id(new_node)] = late
        else:  # trace edge: ep1 is ep2
            del node_pos[id1]
            nodes[i1] = new_node
            node_pos[id(new_node)] = i1
        if len(new_node.tensor.shape) <= 2:
            queue.appendleft(new_node)
            in_queue.add(id(new_node))
    # single compaction pass: drop tombstones, preserving relative order
    nodes = [n for n in nodes if n is not None]
    return nodes, total_size


def experimental_contractor(
    nodes: List[Any],
    output_edge_order: Optional[List[Any]] = None,
    ignore_edge_order: bool = False,
    local_steps: int = 2,
) -> Any:
    total_size = sum(_sizen(t) for t in nodes)
    nodes = list(nodes)
    # merge single qubit gate
    if len(nodes) > 5:
        nodes, total_size = _merge_single_gates(nodes, total_size)

    # further dq fusion
    if len(nodes) > 15:
        for r in range(local_steps):
            if len(nodes) < 10:
                break
            i = 0
            while len(nodes) > i + 1:
                new_node = tn.contract_between(
                    nodes[i], nodes[i + 1], allow_outer_product=True
                )
                total_size += _sizen(new_node)

                logger.debug(
                    r,
                    _sizen(new_node, is_log=True),
                )
                nodes[i] = new_node
                del nodes[i + 1]
                i += 1

    logger.info("length of remaining nodes after dq fusion: %s" % len(nodes))
    nodes = list(reversed(nodes))

    while len(nodes) > 1:
        new_node = tn.contract_between(nodes[-1], nodes[-2], allow_outer_product=True)
        del nodes[-2:]
        nodes.append(new_node)
        logger.debug(_sizen(new_node, is_log=True))
        total_size += _sizen(new_node)

    logger.info("----- WRITE: %s --------\n" % np.log2(total_size))

    # if the final node has more than one edge,
    # output_edge_order has to be specified
    final_node = nodes[0]
    if output_edge_order is not None:
        final_node.reorder_edges(output_edge_order)
    return final_node


def plain_contractor(
    nodes: List[Any],
    output_edge_order: Optional[List[Any]] = None,
    ignore_edge_order: bool = False,
) -> Any:
    """
    The naive state-vector simulator contraction path.

    :param nodes: The list of ``tn.Node``.
    :type nodes: List[Any]
    :param output_edge_order: The list of dangling node edges, defaults to be None.
    :type output_edge_order: Optional[List[Any]], optional
    :return: The ``tn.Node`` after contraction
    :rtype: tn.Node
    """
    total_size = sum(_sizen(t) for t in nodes)
    nodes = list(reversed(list(nodes)))

    width = 0

    while len(nodes) > 1:
        new_node = tn.contract_between(nodes[-1], nodes[-2], allow_outer_product=True)
        del nodes[-2:]
        nodes.append(new_node)
        im_size = _sizen(new_node, is_log=True)
        logger.debug(im_size)
        width = max(width, im_size)
        total_size += _sizen(new_node)
    logger.info("----- SIZE: %s --------\n" % width)
    logger.info("----- WRITE: %s --------\n" % np.log2(total_size))

    final_node = nodes[0]
    if output_edge_order is not None:
        final_node.reorder_edges(output_edge_order)
    return final_node


# TODO(@refraction-ray): consistent logger system for different contractors.


_einsum_symbols_base = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


@lru_cache(2**14)
def get_symbol(i: int) -> str:
    """Get the symbol corresponding to int ``i`` - runs through the usual 52
    letters before resorting to unicode characters, starting at ``chr(192)``
    and skipping surrogates. From cotengra codebase
    """
    if i < 52:
        # use a-z, A-Z first
        return _einsum_symbols_base[i]

    # then proceed from 'À'
    i += 140

    if i >= 55296:
        # Skip chr(57343) - chr(55296) as surrogates
        i += 2048

    return chr(i)


def _extract_topology(
    nodes: List[tn.Node],
) -> Tuple[List[Any], List[str], str, Dict[str, int]]:
    """
    Convert a physical tensor network graph (with possible CopyNodes) into
    algebraic components for einsum/cotengra.
    """
    # split nodes into regular nodes and CopyNodes
    nodes = sorted(nodes, key=lambda node: getattr(node, "_stable_id_", -1))
    regular_nodes = [n for n in nodes if not isinstance(n, tn.CopyNode)]
    copy_nodes = [n for n in nodes if isinstance(n, tn.CopyNode)]

    uf = UnionFind()
    all_edges = tn.get_all_edges(nodes)
    for edge in all_edges:
        uf[edge]  # init

    for cn in copy_nodes:
        edges = cn.edges
        if edges:
            root_edge = edges[0]
            for i in range(1, len(edges)):
                uf.union(root_edge, edges[i])

    mapping_dict = {}
    symbol_counter = 0

    input_sets = []
    raw_tensors = []
    for node in regular_nodes:
        node_symbols = []
        for edge in node.edges:
            root = uf[edge]
            if root not in mapping_dict:
                mapping_dict[root] = get_symbol(symbol_counter)
                symbol_counter += 1
            node_symbols.append(mapping_dict[root])
        input_sets.append("".join(node_symbols))
        raw_tensors.append(node.tensor)

    dangling_edges = sorted_edges(get_subgraph_dangling(nodes))
    # rank-2 deltas below keep the network dtype; a network of CopyNodes only
    # takes the dtype declared by its CopyNodes
    dtype = None
    if raw_tensors:
        dtype = raw_tensors[0].dtype
    elif copy_nodes:
        dtype = np.result_type(*[n.copy_node_dtype for n in copy_nodes]).name
    input_symbols = set("".join(input_sets))
    open_sizes = {}
    output_set: List[str] = []
    for edge in dangling_edges:
        root = uf[edge]
        if root not in mapping_dict:
            mapping_dict[root] = get_symbol(symbol_counter)
            symbol_counter += 1
        symbol = mapping_dict[root]
        if symbol in output_set or symbol not in input_symbols:
            # einsum cannot write a diagonal (``i->ii``) or create an index
            # (``->i``), so tie this open leg to its hyperedge by a rank-2 delta
            open_symbol = get_symbol(symbol_counter)
            symbol_counter += 1
            input_sets.append(symbol + open_symbol)
            raw_tensors.append(backend.eye(edge.dimension, dtype=dtype))
            input_symbols.add(symbol)
            open_sizes[open_symbol] = edge.dimension
            symbol = open_symbol
        output_set.append(symbol)

    size_dict = {symbol: root.dimension for root, symbol in mapping_dict.items()}
    size_dict.update(open_sizes)
    return (
        raw_tensors,
        input_sets,
        "".join(output_set),
        size_dict,
    )


def _normalize_omeco_topology(
    input_sets: Sequence[Sequence[Any]],
    output_set: Sequence[Any],
    size_dict: Dict[Any, int],
) -> Tuple[List[List[int]], List[int], Dict[int, int]]:
    mapping: Dict[Any, int] = {}

    def relabel(symbol: Any) -> int:
        if symbol not in mapping:
            mapping[symbol] = len(mapping)
        return mapping[symbol]

    new_inputs = [[relabel(symbol) for symbol in term] for term in input_sets]
    new_output = [relabel(symbol) for symbol in output_set]
    new_sizes = {relabel(symbol): int(size) for symbol, size in size_dict.items()}
    return new_inputs, new_output, new_sizes


def _omeco_tree_to_path(tree: Dict[str, Any], ntensors: int) -> List[Tuple[int, int]]:
    if ntensors < 1:
        raise ValueError("OMECO contraction trees require at least one tensor")

    leaf_indices: List[int] = []
    postorder: List[Dict[str, Any]] = []
    stack = [(tree, False)]
    while stack:
        node, expanded = stack.pop()
        if "tensor_index" in node:
            leaf_indices.append(int(node["tensor_index"]))
            postorder.append(node)
            continue
        if "tensorindex" in node:
            leaf_indices.append(int(node["tensorindex"]))
            postorder.append(node)
            continue

        children = node["args"]
        if len(children) != 2:
            raise ValueError("omeco returned a non-binary contraction tree")
        if expanded:
            postorder.append(node)
        else:
            stack.append((node, True))
            stack.append((children[1], False))
            stack.append((children[0], False))

    sorted_leaf_indices = sorted(leaf_indices)
    if sorted_leaf_indices == list(range(ntensors)):
        offset = 0
    elif sorted_leaf_indices == list(range(1, ntensors + 1)):
        offset = 1
    else:
        raise ValueError("omeco returned invalid tensor indices")
    fenwick = [0] * (2 * ntensors)

    def update(index: int, delta: int) -> None:
        index += 1
        while index < len(fenwick):
            fenwick[index] += delta
            index += index & -index

    def rank(index: int) -> int:
        total = 0
        index += 1
        while index:
            total += fenwick[index]
            index -= index & -index
        return total - 1

    for tensor_index in range(ntensors):
        update(tensor_index, 1)

    path: List[Tuple[int, int]] = []
    next_index = ntensors
    results: Dict[int, int] = {}
    for node in postorder:
        if "tensor_index" in node:
            result = int(node["tensor_index"]) - offset
            results[id(node)] = result
            continue
        if "tensorindex" in node:
            result = int(node["tensorindex"]) - offset
            results[id(node)] = result
            continue

        left = results[id(node["args"][0])]
        right = results[id(node["args"][1])]
        left_index = rank(left)
        right_index = rank(right)
        if left_index > right_index:
            pair = (left_index, right_index)
        else:
            pair = (right_index, left_index)
        update(left, -1)
        update(right, -1)
        update(next_index, 1)
        path.append(pair)
        results[id(node)] = next_index
        next_index += 1

    return path


class OMEOptimizer:
    """
    Adapt an ``omeco`` optimizer for ``tc.set_contractor("custom", ...)``.

    ``omeco`` stays an optional dependency and is imported lazily only when this
    adapter is actually used.

    Retain up to ``cache_size`` paths in least-recently-used order; zero disables
    caching. The optimizer is fixed for this adapter's lifetime; create a new
    adapter or call ``set_contractor`` again to change it.

    Example:

    >>> import omeco
    >>> opt = omeco.TreeSA(ntrials=4, niters=8, betas=[0.1, 1.0, 10.0])
    >>> tc.set_contractor("custom", optimizer=opt, preprocessing=True)
    """

    def __init__(self, optimizer: Optional[Any] = None, cache_size: int = 128):
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative.")
        self._optimizer = optimizer
        self._cache_size = cache_size
        self._path_cache: OrderedDict[Tuple[Any, ...], Tuple[Tuple[int, int], ...]] = (
            OrderedDict()
        )

    @property
    def optimizer(self) -> Optional[Any]:
        """The optimizer fixed for this adapter's lifetime."""
        return self._optimizer

    def clear_cache(self) -> None:
        """Release all retained contraction paths."""
        self._path_cache.clear()

    def __call__(
        self,
        input_sets: Sequence[Sequence[Any]],
        output_set: Sequence[Any],
        size_dict: Dict[Any, int],
        _memory_limit: Optional[int] = None,
        **_kws: Any,
    ) -> List[Tuple[int, int]]:
        try:
            import omeco
        except ImportError as e:
            raise ImportError(
                "OMEOptimizer requires the optional dependency 'omeco'."
            ) from e
        inputs, output, sizes = _normalize_omeco_topology(
            input_sets, output_set, size_dict
        )
        key = (
            tuple(tuple(term) for term in inputs),
            tuple(output),
            tuple(sizes[i] for i in range(len(sizes))),
        )
        cached = self._path_cache.get(key)
        if cached is not None:
            self._path_cache.move_to_end(key)
            return list(cached)
        if self.optimizer is None:
            tree = omeco.optimize_code(inputs, output, sizes)
        else:
            tree = omeco.optimize_code(inputs, output, sizes, self.optimizer)
        path = _omeco_tree_to_path(tree.to_dict(), len(inputs))
        if self._cache_size:
            self._path_cache[key] = tuple(path)
            if len(self._path_cache) > self._cache_size:
                self._path_cache.popitem(last=False)
        return path


def _wrap_omeco_optimizer(optimizer: Any) -> Any:
    if optimizer is None or isinstance(optimizer, list) or callable(optimizer):
        return optimizer
    try:
        import omeco
    except ImportError:
        return optimizer
    if isinstance(optimizer, (omeco.GreedyMethod, omeco.TreeSA)):
        return OMEOptimizer(optimizer)
    return optimizer


def _algebraic_base_contraction(
    nodes: List[tn.Node],
    algorithm: Any,
    output_edge_order: Optional[Sequence[tn.Edge]] = None,
    ignore_edge_order: bool = False,
    **kws: Any,
) -> Any:
    """
    Execute contraction using cotengra and autoray for bare tensors.
    """
    import cotengra as ctg

    raw_tensors, input_sets, output_set, size_dict = _extract_topology(nodes)
    # Use the backend of the first node
    be = nodes[0].backend

    if len(raw_tensors) == 1:
        # Avoid cotengra bug for empty contraction paths
        final_raw_tensor = be.einsum(input_sets[0] + "->" + output_set, *raw_tensors)
        exponent = 0.0
    else:
        path = algorithm(input_sets, output_set, size_dict)
        logger.info("the contraction path is given as %s" % str(path))

        tree = ctg.ContractionTree.from_path(
            input_sets, output_set, size_dict, path=path
        )

        # Use autoray to keep AD and JIT support across backends
        # Note: cotengra's make_contractor handles the orchestration
        if not kws.get("strip_exponent", False):
            implementation: Any = "autoray"
            if be.name == "tensorflow":
                implementation = (be.einsum, be.tensordot)
            contractor = ctg.core.make_contractor(tree, implementation=implementation)
            final_raw_tensor = contractor(*raw_tensors)
        else:
            final_raw_tensor, exponent = tree.contract(raw_tensors, strip_exponent=True)

    final_node = tn.Node(final_raw_tensor, backend=be)

    # Resolve dangling edges in the same order as in _extract_topology
    dangling_edges = sorted_edges(get_subgraph_dangling(nodes))

    # Update the edges to point to the new final_node
    nodes_set = set(nodes)
    for i, edge in enumerate(dangling_edges):
        if edge.node1 in nodes_set:
            edge.node1 = final_node
            edge.axis1 = i
        else:
            edge.node2 = final_node
            edge.axis2 = i
    final_node.edges = list(dangling_edges)

    if not ignore_edge_order:
        if output_edge_order is None:
            output_edge_order = dangling_edges
        final_node.reorder_edges(list(output_edge_order))

    if kws.get("strip_exponent", False):
        return final_node, exponent

    return final_node


def _identity(*args: Any, **kws: Any) -> Any:
    return args


def _get_path_cache_friendly(
    nodes: List[tn.Node], algorithm: Any
) -> Tuple[List[Tuple[int, int]], List[tn.Node]]:
    nodes = list(nodes)

    nodes_new = sorted(nodes, key=lambda node: getattr(node, "_stable_id_", -1))
    # if isinstance(algorithm, list):
    #     return algorithm, [nodes_new]

    all_edges = tn.get_all_edges(nodes_new)
    all_edges_sorted = sorted_edges(all_edges)
    mapping_dict = {}
    i = 0
    for edge in all_edges_sorted:
        if id(edge) not in mapping_dict:
            mapping_dict[id(edge)] = get_symbol(i)
            i += 1

    input_sets = [list([mapping_dict[id(e)] for e in node.edges]) for node in nodes_new]
    output_set = list(
        [mapping_dict[id(e)] for e in sorted_edges(get_subgraph_dangling(nodes_new))]
    )
    size_dict = {mapping_dict[id(edge)]: edge.dimension for edge in all_edges_sorted}
    logger.debug("input_sets: %s" % input_sets)
    logger.debug("output_set: %s" % output_set)
    logger.debug("size_dict: %s" % size_dict)
    logger.debug("path finder algorithm: %s" % algorithm)
    return algorithm(input_sets, output_set, size_dict), nodes_new
    # directly get input_sets, output_set and size_dict by using identity function as algorithm


get_tn_info = partial(_get_path_cache_friendly, algorithm=_identity)


# some contractor setup usages
"""
import cotengra as ctg
import opt_einsum as oem

sys.setrecursionlimit(10000) # for successfullt ctg parallel

opt = ctg.ReusableHyperOptimizer(
    methods=["greedy", "kahypar"],
    parallel=True,
    minimize="write",
    max_time=30,
    max_repeats=4096,
    progbar=True,
)
tc.set_contractor("custom", optimizer=opt, preprocessing=True)
tc.set_contractor("custom_stateful", optimizer=oem.RandomGreedy, max_time=60, max_repeats=128, minimize="size")
tc.set_contractor("plain-experimental", local_steps=3)

# hyper efficient contractor: though long computation time required, suitable for extra large circuit simulation
opt = ctg.ReusableHyperOptimizer(
    minimize='combo',
    max_repeats=1024,
    max_time='equil:128',
    optlib='nevergrad',
    progbar=True,
)

def opt_reconf(inputs, output, size, **kws):
    tree = opt.search(inputs, output, size)
    tree_r = tree.subtree_reconfigure_forest(progbar=True, num_trees=10,
                        num_restarts=20, subtree_weight_what=("size", ))
    return tree_r.get_path()

tc.set_contractor("custom", optimizer=opt_reconf)
"""


def _base(
    nodes: List[tn.Node],
    algorithm: Any,
    output_edge_order: Optional[Sequence[tn.Edge]] = None,
    ignore_edge_order: bool = False,
    total_size: Optional[int] = None,
    debug_level: int = 0,
    use_primitives: Optional[bool] = None,
    **kws: Any,
) -> Any:
    """
    The base method for all `opt_einsum` contractors.

    :param nodes: A collection of connected nodes.
    :type nodes: List[tn.Node]
    :param algorithm: `opt_einsum` contraction method to use.
    :type algorithm: Any
    :param output_edge_order: An optional list of edges. Edges of the
        final node in `nodes_set` are reordered into `output_edge_order`;
        if final node has more than one edge, `output_edge_order` must be provided.
    :type output_edge_order: Optional[Sequence[tn.Edge]], optional
    :param ignore_edge_order: An option to ignore the output edge order.
    :type ignore_edge_order: bool
    :param total_size: The total size of the tensor network.
    :type total_size: Optional[int], optional
    :raises ValueError:"The final node after contraction has more than
        one remaining edge. In this case `output_edge_order` has to be provided," or
        "Output edges are not equal to the remaining non-contracted edges of the final node."
    :return: The final node after full contraction.
    :rtype: tn.Node
    """
    # rewrite tensornetwork default to add logging infras
    nodes_set = set(nodes)
    edges = tn.get_all_edges(nodes_set)
    # output edge order has to be determinded before any contraction
    # (edges are refreshed after contractions)

    if not ignore_edge_order:
        if output_edge_order is None:
            output_edge_order = list(get_subgraph_dangling(nodes))
            if len(output_edge_order) > 1:
                raise ValueError(
                    "The final node after contraction has more than "
                    "one remaining edge. In this case `output_edge_order` "
                    "has to be provided."
                )

        if set(output_edge_order) != get_subgraph_dangling(nodes):
            raise ValueError(
                "output edges are not equal to the remaining "
                "non-contracted edges of the final node."
            )

    # 1. Resolve topology and check for hyperedges
    has_hyperedges = any(isinstance(n, tn.CopyNode) for n in nodes)

    if use_primitives is True or (use_primitives is None and has_hyperedges):
        # ==========================================
        # NEW ALGEBRAIC EXECUTION PATH (Opt-in)
        # ==========================================
        return _algebraic_base_contraction(
            nodes, algorithm, output_edge_order, ignore_edge_order, **kws
        )

    # ==========================================
    # ORIGINAL EXECUTION PATH (100% Backward Compatible)
    # ==========================================

    nodes = list(nodes)
    for edge in edges:
        if not edge.is_disabled:  # if its disabled we already contracted it
            if edge.is_trace():
                idx = [i for i, n in enumerate(nodes) if id(n) == id(edge.node1)]
                for i in reversed(idx):
                    del nodes[i]
                nodes.append(tn.contract_parallel(edge))

    if len(nodes) == 1:
        # There's nothing to contract.
        if ignore_edge_order:
            return list(nodes)[0]
        return list(nodes)[0].reorder_edges(output_edge_order)

    # Then apply `opt_einsum`'s algorithm
    path, nodes = _get_path_cache_friendly(nodes, algorithm)
    if debug_level == 2:  # do nothing
        if output_edge_order:
            shape = [e.dimension for e in output_edge_order]
        else:
            shape = []
        return tn.Node(backend.zeros(shape))
    logger.info("the contraction path is given as %s" % str(path))
    if total_size is None:
        total_size = sum(_sizen(t) for t in nodes)
    for ab in path:
        if len(ab) < 2:
            logger.warning("single element tuple in contraction path!")
            continue
        a, b = ab

        if debug_level == 1:
            from .simplify import pseudo_contract_between

            new_node = pseudo_contract_between(nodes[a], nodes[b])
        else:
            new_node = tn.contract_between(nodes[a], nodes[b], allow_outer_product=True)
        del nodes[max(a, b)]
        del nodes[min(a, b)]
        nodes.append(new_node)

        logger.debug(_sizen(new_node, is_log=True))
        total_size += _sizen(new_node)
    logger.info("----- WRITE: %s --------\n" % np.log2(total_size))

    # if the final node has more than one edge,
    # output_edge_order has to be specified
    final_node = nodes[0]  # nodes were connected, we checked this
    if not ignore_edge_order:
        final_node.reorder_edges(output_edge_order)
    return final_node


class NodesReturn(Exception):
    """
    Intentionally stop execution to return a value.
    """

    def __init__(self, value_to_return: Any):
        self.value = value_to_return
        super().__init__(
            f"Intentionally stopping execution to return: {value_to_return}"
        )


def _get_sorted_nodes(nodes: List[Any], *args: Any, **kws: Any) -> Any:
    nodes_new = sorted(nodes, key=lambda node: getattr(node, "_stable_id_", -1))
    raise NodesReturn(nodes_new)


def function_nodes_capture(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with runtime_contractor(method="before"):
            try:
                result = func(*args, **kwargs)
                return result
            except NodesReturn as e:
                return e.value

    return wrapper


@contextmanager
def runtime_nodes_capture(key: str = "nodes") -> Iterator[Any]:
    old_contractor = getattr(thismodule, "contractor")
    set_contractor(method="before")
    captured_value: Dict[str, List[tn.Node]] = {}
    try:
        yield captured_value
    except NodesReturn as e:
        captured_value[key] = e.value
    finally:
        _set_global_contractor(old_contractor)


def custom(
    nodes: List[Any],
    optimizer: Any,
    memory_limit: Optional[int] = None,
    output_edge_order: Optional[List[Any]] = None,
    ignore_edge_order: bool = False,
    debug_level: int = 0,
    use_primitives: Optional[bool] = None,
    **kws: Any,
) -> Any:
    local_kws = dict(kws)
    debug_level = local_kws.pop("debug_level", debug_level)
    if len(nodes) < 5:
        alg = opt_einsum.paths.optimal
        # not good at minimize WRITE actually...
        return _base(
            nodes,
            alg,
            output_edge_order,
            ignore_edge_order,
            debug_level=debug_level,
            use_primitives=use_primitives,
            **local_kws,
        )

    total_size = None
    has_hyperedges = any(isinstance(n, tn.CopyNode) for n in nodes)
    if local_kws.get("preprocessing", None) and not has_hyperedges:
        # nodes = _full_light_cone_cancel(nodes)
        nodes, total_size = _merge_single_gates(nodes)
    if not isinstance(optimizer, list):
        alg = partial(optimizer, memory_limit=memory_limit)
    else:
        alg = optimizer
    return _base(
        nodes,
        alg,
        output_edge_order,
        ignore_edge_order,
        total_size,
        debug_level=debug_level,
        use_primitives=use_primitives,
        **local_kws,
    )


def custom_stateful(
    nodes: List[Any],
    optimizer: Any,
    memory_limit: Optional[int] = None,
    opt_conf: Optional[Dict[str, Any]] = None,
    output_edge_order: Optional[List[Any]] = None,
    ignore_edge_order: bool = False,
    use_primitives: Optional[bool] = None,
    **kws: Any,
) -> Any:
    if opt_conf is None:
        opt_conf = {}
    opt = optimizer(**opt_conf)  # reinitiate the optimizer each time
    if kws.get("contraction_info", None):
        opt = contraction_info_decorator(opt)
    local_kws = dict(kws)
    debug_level = local_kws.pop("debug_level", 0)
    local_kws.pop("contraction_info", None)
    return custom(
        nodes,
        opt,
        memory_limit=memory_limit,
        output_edge_order=output_edge_order,
        ignore_edge_order=ignore_edge_order,
        debug_level=debug_level,
        use_primitives=use_primitives,
        **local_kws,
    )


# used by custom contractor variants
def contraction_info_decorator(algorithm: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to add contraction information logging to an optimizer.

    This decorator wraps an optimization algorithm and prints detailed information
    about the contraction cost (FLOPs, size, write) and path finding time.

    :param algorithm: The optimization algorithm to decorate.
    :type algorithm: Callable[..., Any]
    :return: The decorated optimization algorithm.
    :rtype: Callable[..., Any]
    """
    from cotengra import ContractionTree

    def new_algorithm(
        input_sets: Dict[Any, int],
        output_set: Dict[Any, int],
        size_dict: Dict[Any, int],
        **kws: Any,
    ) -> Any:
        t0 = time.time()
        path = algorithm(input_sets, output_set, size_dict, **kws)
        path_finding_time = time.time() - t0
        tree = ContractionTree.from_path(input_sets, output_set, size_dict, path=path)
        print("------ contraction cost summary ------")
        print(
            "log10[FLOPs]: ",
            "%.3f" % np.log10(float(tree.total_flops())),
            " log2[SIZE]: ",
            "%.0f" % tree.contraction_width(),
            " log2[WRITE]: ",
            "%.3f" % np.log2(float(tree.total_write())),
            " PathFindingTime: ",
            "%.3f" % path_finding_time,
        )
        return path

    return new_algorithm


def set_contractor(
    method: Optional[str] = None,
    optimizer: Optional[Any] = None,
    memory_limit: Optional[int] = None,
    opt_conf: Optional[Dict[str, Any]] = None,
    set_global: bool = True,
    contraction_info: bool = False,
    debug_level: int = 0,
    use_primitives: Optional[bool] = None,
    **kws: Any,
) -> Callable[..., Any]:
    """
    To set runtime contractor of the tensornetwork for a better contraction path.
    For more information on the usage of contractor, please refer to independent tutorial.

    For large tensor networks, the default ``greedy`` contractor may yield
    expensive or even intractable contraction orders. In that case it is
    strongly recommended to switch to a dedicated contraction pathfinder such
    as ``cotengra`` (``method="cotengra"``) or ``omeco``
    (``method="omeco"``). ``omeco`` is preferred when available, as it is
    generally faster at finding high-quality paths.

    :param method: "auto", "greedy", "branch", "plain", "custom",
        "custom_stateful". Also supports shortcuts like "cotengra",
        "cotengra-30-64", "omeco", and "omeco-16-32". defaults to None ("auto")
    :type method: Optional[str], optional
    :param optimizer: Valid for "custom" or "custom_stateful" as method, defaults to None
    :type optimizer: Optional[Any], optional
    :param memory_limit: It is not very useful, as ``memory_limit`` leads to ``branch`` contraction
        instead of ``greedy`` which is rather slow, defaults to None
    :type memory_limit: Optional[int], optional
    :raises Exception: Tensornetwork version is too low to support some of the contractors.
    :raises ValueError: Unknown method options.
    :return: The new tensornetwork with its contractor set.
    :rtype: tn.Node
    """
    if not method:
        method = "greedy"
        # auto for small size fallbacks to dp, which has bug for now
        # see: https://github.com/dgasmith/opt_einsum/issues/172
    if kws.get("strip_exponent", False):
        if use_primitives is None:
            use_primitives = True
    if method.startswith("cotengra"):
        # cotengra shortcut
        import cotengra

        if method == "cotengra":
            method = "custom"
            optimizer = cotengra.ReusableHyperOptimizer(
                methods=["greedy", "kahypar"],
                parallel=True,
                minimize="combo",
                max_time=30,
                max_repeats=64,
                progbar=True,
            )
        else:  # "cotengra-30-64"
            _, mt, mr = method.split("-")
            method = "custom"
            optimizer = cotengra.ReusableHyperOptimizer(
                methods=["greedy", "kahypar"],
                parallel=True,
                minimize="combo",
                max_time=int(mt),
                max_repeats=int(mr),
                progbar=True,
            )
    if method.startswith("omeco"):
        # OMECO TreeSA shortcut, analogous to "cotengra-30-64".
        import omeco

        ntrials = 16
        niters = 32
        if method != "omeco":
            try:
                _, ntrials_str, niters_str = method.split("-")
                ntrials = int(ntrials_str)
                niters = int(niters_str)
            except ValueError as err:
                raise ValueError(
                    "OMECO contractor shortcut must be 'omeco' or "
                    "'omeco-<ntrials>-<niters>'."
                ) from err
        method = "custom"
        score = omeco.ScoreFunction(
            tc_weight=1.0,
            sc_weight=0.0,
            rw_weight=64.0,
            sc_target=20.0,
        )
        optimizer = omeco.TreeSA(
            ntrials=ntrials,
            niters=niters,
            score=score,
        )
        kws.setdefault("preprocessing", True)

    if method == "plain":
        cf = plain_contractor
    elif method == "plain-experimental":
        cf = partial(experimental_contractor, local_steps=kws.get("local_steps", 2))
    elif method == "custom_stateful":
        cf = custom_stateful  # type: ignore
        cf = partial(  # type: ignore
            cf,
            optimizer=optimizer,
            opt_conf=opt_conf,
            contraction_info=contraction_info,
            debug_level=debug_level,
            use_primitives=use_primitives,
            **kws,
        )

    elif method == "before":  # a hack way to get the nodes
        cf = _get_sorted_nodes

    else:
        # cf = getattr(tn.contractors, method, None)
        # if not cf:
        # raise ValueError("Unknown contractor type: %s" % method)

        if method != "custom":
            optimizer = getattr(opt_einsum.paths, method)
        else:
            optimizer = _wrap_omeco_optimizer(optimizer)
        if contraction_info is True:
            optimizer = contraction_info_decorator(optimizer)  # type: ignore
        cf = partial(
            custom,
            optimizer=optimizer,
            memory_limit=memory_limit,
            debug_level=debug_level,
            use_primitives=use_primitives,
            **kws,
        )
    if set_global:
        _set_global_contractor(cf)
    return cf


set_contractor("greedy", preprocessing=True)

get_contractor = partial(set_contractor, set_global=False)


def set_function_contractor(*confargs: Any, **confkws: Any) -> Callable[..., Any]:
    """
    Function decorator to set function-level contractor.

    :param confargs: Positional arguments forwarded to ``set_contractor``.
    :type confargs: Any
    :param confkws: Keyword arguments forwarded to ``set_contractor``.
    :type confkws: Any
    :return: A decorator that wraps ``f`` so it runs under the configured
        contractor and restores the previous contractor on exit.
    :rtype: Callable[..., Any]
    """

    def wrapper(f: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(f)
        def newf(*args: Any, **kws: Any) -> Any:
            old_contractor = getattr(thismodule, "contractor")
            set_contractor(*confargs, **confkws)
            try:
                return f(*args, **kws)
            finally:
                _set_global_contractor(old_contractor)

        return newf

    return wrapper


@contextmanager
def runtime_contractor(*confargs: Any, **confkws: Any) -> Iterator[Any]:
    """
    Context manager to set a with-level contractor.

    :param confargs: Positional arguments forwarded to ``set_contractor``.
    :type confargs: Any
    :param confkws: Keyword arguments forwarded to ``set_contractor``.
    :type confkws: Any
    :yield: The new contractor callable.
    :rtype: Iterator[Any]
    """
    old_contractor = getattr(thismodule, "contractor")
    nc = set_contractor(*confargs, **confkws)
    try:
        yield nc
    finally:
        _set_global_contractor(old_contractor)


def split_rules(
    max_singular_values: Optional[int] = None,
    max_truncation_err: Optional[float] = None,
    relative: bool = False,
) -> Any:
    """
    Obtain the dictionary of truncation rules

    :param max_singular_values: The maximum number of singular values to keep.
    :type max_singular_values: int, optional
    :param max_truncation_err: The maximum allowed truncation error.
    :type max_truncation_err: float, optional
    :param relative: Multiply `max_truncation_err` with the largest singular value.
    :type relative: bool, optional
    """
    rules: Any = {}
    if max_singular_values is not None:
        rules["max_singular_values"] = max_singular_values
    if max_truncation_err is not None:
        rules["max_truncation_err"] = max_truncation_err
    if relative is not None:
        rules["relative"] = relative
    return rules
