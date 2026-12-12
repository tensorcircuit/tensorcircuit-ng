"""
Pauli Propagation Engine
========================

This module implements a Pauli Propagation Engine (PPE) that tracks the evolution
of Pauli observables through a quantum circuit using a global k-local representation.

Key Features:
    - Tracks all k-local Pauli strings globally, avoiding subset boundary issues.
    - Uses precomputed Neighbor Maps for O(1) fiber lookups.
    - JAX JIT and AD compatible.
    - Naturally handles truncation of terms exceeding locality k.

For a Rust-native Pauli propagation implementation, including native
value-and-gradient paths for Pauli-heavy workloads, see `TenCirPauli
<https://github.com/tensorcircuit/TenCirPauli>`_. It is designed as a
Python-first companion to TensorCircuit-NG.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Sequence
import itertools
import logging
from math import comb
import numpy as np

from . import gates
from .cons import backend
from .circuit import Circuit

logger = logging.getLogger(__name__)

Tensor = Any
SPARSE_WORD_QUBITS = 31
_CLIFFORD_1Q_GATES = ("i", "x", "y", "z", "h", "s", "sd")
_CLIFFORD_2Q_GATES = ("cnot", "cz", "cy", "swap", "ox", "oy", "oz")
_CLIFFORD_GATES = _CLIFFORD_1Q_GATES + _CLIFFORD_2Q_GATES
_PAULI_ROTATION_GATES: Dict[str, int] = {
    "rx": 1,
    "ry": 2,
    "rz": 3,
    "rxx": 5,
    "ryy": 10,
    "rzz": 15,
}
_SPARSE_GATE_FACTORIES = {
    name: getattr(gates, name) for name in (*_CLIFFORD_GATES, *_PAULI_ROTATION_GATES)
}


def _gate_unitary(gate_name: str, n_wires: int, params: Any) -> Any:
    gate_func = getattr(gates, gate_name)
    if params is None:
        params = {}
    if isinstance(params, dict):
        u = gate_func(**params).tensor
    else:
        try:
            u = gate_func(params).tensor
        except TypeError:
            u = gate_func(theta=params).tensor
    u = backend.convert_to_tensor(u)
    return backend.reshape(u, [2**n_wires, 2**n_wires])


def _qir_gate_args(op: Dict[str, Any]) -> Tuple[str, Any, Any]:
    # Gate names only select the Clifford path; other gates use the recorded matrix.
    gate_name = getattr(op.get("gatef"), "n", None)
    if gate_name in _CLIFFORD_GATES:
        return gate_name, op["index"], None
    return "any", op["index"], {"unitary": op["gate"].tensor}


class PauliPropagationEngine:
    r"""
    A Pauli Propagation Engine that tracks observables in the global k-local space.

    The state is represented as a flat vector of size $|P_k| = \sum_{i=0}^k \binom{N}{i} 3^i$.

    .. note::
        The engine internally uses single precision (``complex64``) for state coefficients.
        Since Pauli propagation is an approximate algorithm, the systematic errors
        introduced by truncation are typically much larger than the numerical errors
        from single-precision floating point.
    """

    def __init__(self, N: int, k: int) -> None:
        """
        Initialize the Pauli Propagation Engine.

        :param N: Total number of qubits.
        :type N: int
        :param k: Maximum locality of the Pauli strings to track.
        :type k: int
        """
        self.N = N
        self.k = k
        self._build_basis()
        self._build_neighbor_map()
        self._cache_z_indices()

        # Pauli matrices for PTM construction
        self.pauli_mats = backend.cast(
            backend.convert_to_tensor(
                np.array(
                    [
                        [[1, 0], [0, 1]],  # I
                        [[0, 1], [1, 0]],  # X
                        [[0, -1j], [1j, 0]],  # Y
                        [[1, 0], [0, -1]],  # Z
                    ],
                    dtype=np.complex64,
                )
            ),
            "complex64",
        )

    def _build_basis(self) -> None:
        """
        Build the canonical list of all k-local Pauli strings.
        A string is represented as a tuple of ( (q_idx, ...), (pauli_code, ...) )
        where codes are 1:X, 2:Y, 3:Z. Identity is implicitly handled.
        """
        # index 0 is always the identity string (empty tuple)
        self.basis: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = [((), ())]
        self.string_to_idx: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {
            ((), ()): 0
        }

        for loc in range(1, self.k + 1):
            for qubits in itertools.combinations(range(self.N), loc):
                for codes in itertools.product([1, 2, 3], repeat=loc):
                    s = (qubits, codes)
                    self.string_to_idx[s] = len(self.basis)
                    self.basis.append(s)

        self.dim = len(self.basis)
        logger.info(
            f"Initialized Pauli basis with size {self.dim} for N={self.N}, k={self.k}"
        )

    def _build_neighbor_map(self) -> None:
        """
        Precompute the neighbor map.
        neighbor_map[idx, q, code] = new_idx
        where code in {0:I, 1:X, 2:Y, 3:Z}.
        Indices that exceed locality k point to self.dim (a SINK index).
        """
        # We use uint32 for indices to save memory, or int32 if backend preferred
        # SINK index is self.dim, we add one extra row for it in the map
        self.neighbor_map_np = np.full(
            (self.dim + 1, self.N, 4), self.dim, dtype=np.int32
        )

        self.neighbor_map_np[: self.dim, :, 0] = np.arange(self.dim)[:, None]
        max_loc = min(self.N, self.k)
        binomial = np.array(
            [[comb(n, r) for r in range(max_loc + 1)] for n in range(self.N + 1)]
        )
        offset, previous_offset = 1, 0
        for loc in range(1, max_loc + 1):
            qubits = np.array(list(itertools.combinations(range(self.N), loc)))
            code_count = 3**loc
            codes = np.arange(code_count)
            indices = offset + np.arange(len(qubits))[:, None] * code_count + codes
            for position in range(loc):
                rank = np.full(len(qubits), comb(self.N, loc - 1) - 1)
                for j, column in enumerate(c for c in range(loc) if c != position):
                    rank -= binomial[self.N - 1 - qubits[:, column], loc - 1 - j]
                stride = 3 ** (loc - 1 - position)
                digit = (codes // stride) % 3
                lower_codes = (codes // (3 * stride)) * stride + codes % stride
                lower = (
                    previous_offset + rank[:, None] * (code_count // 3) + lower_codes
                )
                wire = qubits[:, position, None]
                self.neighbor_map_np[indices, wire, 0] = lower
                for target in range(3):
                    self.neighbor_map_np[indices, wire, target + 1] = (
                        indices + (target - digit) * stride
                    )
                self.neighbor_map_np[lower, wire, digit + 1] = indices
            previous_offset, offset = offset, offset + len(qubits) * code_count

        # SINK row already initialized to point to SINK for all operations
        # Convert to backend tensor
        self.neighbor_map = backend.convert_to_tensor(
            self.neighbor_map_np, dtype="int32"
        )

    def _cache_z_indices(self) -> None:
        """
        Precompute indices of Pauli strings that consist only of I and Z.
        """
        z_indices = []
        for i, (_, codes) in enumerate(self.basis):
            if all(c == 3 for c in codes):
                z_indices.append(i)
        self.z_indices_np = np.array(z_indices, dtype=np.int32)
        self.z_indices = backend.convert_to_tensor(self.z_indices_np, dtype="int32")

    def string_to_code(self, s: Tuple[Tuple[int, ...], Tuple[int, ...]]) -> int:
        """
        Convert a Pauli string representation ((qidx, ...), (opcode, ...))
        to its index in the basis.

        :param s: Pauli string as ((qidx, ...), (opcode, ...)).
        :type s: Tuple[Tuple[int, ...], Tuple[int, ...]]
        :return: Index in the basis.
        :rtype: int
        """
        return self.string_to_idx.get(s, self.dim)

    def get_ptm_1q(self, u: Any) -> Any:
        u = backend.convert_to_tensor(u)
        u_dag = backend.conj(backend.transpose(u))
        sigmas = self.pauli_mats  # (4, 2, 2)
        tmp = backend.matmul(u_dag, sigmas)
        rot_sigmas = backend.matmul(tmp, u)
        res = backend.matmul(
            backend.conj(backend.reshape(sigmas, [4, 4])),
            backend.transpose(backend.reshape(rot_sigmas, [4, 4])),
        )
        m = 0.5 * res
        return backend.real(m)

    def get_ptm_2q(self, u: Any) -> Any:
        u = backend.convert_to_tensor(u)
        u_dag = backend.conj(backend.transpose(u))
        s1 = self.pauli_mats
        sigmas_2q = backend.reshape(
            backend.reshape(s1, [4, 1, 2, 1, 2, 1])
            * backend.reshape(s1, [1, 4, 1, 2, 1, 2]),
            [16, 4, 4],
        )
        tmp = backend.matmul(u_dag, sigmas_2q)
        rot_sigmas = backend.matmul(tmp, u)
        res = backend.matmul(
            backend.conj(backend.reshape(sigmas_2q, [16, 16])),
            backend.transpose(backend.reshape(rot_sigmas, [16, 16])),
        )
        m = 0.25 * res
        return backend.real(m)

    def get_initial_state(self, structures: Any, weights: Any) -> Any:
        """
        Initialize the state vector in the k-local Hilbert space from Hamiltonian terms.

        :param structures: Hamiltonian structure array of shape [n_terms, n_qubits].
            Each entry is 0:I, 1:X, 2:Y, 3:Z.
        :type structures: Any
        :param weights: Coefficients for each Hamiltonian term.
        :type weights: Any
        :return: Initial state vector of size dim+1 (including sink).
        :rtype: Any

        .. code-block:: python

            # Initialize Z0 + Z1 for a 2-qubit system
            engine = PauliPropagationEngine(N=2, k=2)
            structures = [[3, 0], [0, 3]]
            weights = [1.0, 1.0]
            state = engine.get_initial_state(structures, weights)
        """
        structures = np.array(structures)
        indices = []
        source_indices = []

        for i in range(len(weights)):
            term = structures[i]
            qubits = tuple(np.where(term != 0)[0])
            if len(qubits) > self.k:
                continue
            codes = tuple(term[q] for q in qubits)
            s = (qubits, codes)
            if s in self.string_to_idx:
                indices.append([self.string_to_idx[s]])
                source_indices.append(i)

        # Flat state vector + 1 for SINK
        state = backend.zeros((self.dim + 1,), dtype="complex64")
        if len(indices) > 0:
            indices_tensor = backend.convert_to_tensor(
                np.array(indices, dtype=np.int32), dtype="int32"
            )
            if backend.is_tensor(weights):
                positions = backend.convert_to_tensor(
                    np.array(source_indices, dtype=np.int32), dtype="int32"
                )
                updates = backend.gather1d(weights, positions)
            else:
                updates = backend.stack([weights[i] for i in source_indices])
            updates_tensor = backend.cast(updates, "complex64")
            state = backend.scatter(state, indices_tensor, updates_tensor, mode="add")

        return state

    def expectation(self, state: Any) -> Any:
        r"""
        Compute the expectation value $\langle 0| O(t) |0 \rangle$.
        Sum coefficients of purely Z observables in the final state.

        :param state: Propagated observable state vector.
        :type state: Any
        :return: Real-valued expectation value.
        :rtype: Any
        """
        z_coeffs = backend.gather1d(state, self.z_indices)
        return backend.real(backend.sum(z_coeffs))

    def apply_gate(
        self, state: Any, gate_name: str, wires: Any, params: Any = None
    ) -> Any:
        r"""
        Propagate the observable through a quantum gate in the Heisenberg picture.
        Applies $O \to U^\dagger O U$.

        :param state: Current observable state vector.
        :type state: Any
        :param gate_name: Name of the gate (e.g., 'rx', 'cnot'); circuit gate aliases
            such as 'cx' are accepted.
        :type gate_name: str
        :param wires: List of qubit indices the gate acts on.
        :type wires: Any
        :param params: Optional gate parameters.
        :type params: Any
        :return: Updated observable state vector.
        :rtype: Any
        """
        if len(wires) not in (1, 2):
            raise NotImplementedError(
                "PauliPropagationEngine only supports one- and two-qubit gates."
            )

        u = _gate_unitary(Circuit.standardize_gate(gate_name), len(wires), params)

        if len(wires) == 1:
            ptm = self.get_ptm_1q(u)  # (4, 4)
            q = wires[0]

            # Fiber partitioning for qubit q
            repr_indices = np.where(
                self.neighbor_map_np[: self.dim, q, 0] == np.arange(self.dim)
            )[0]
            repr_idx_tensor = backend.convert_to_tensor(repr_indices, dtype="int32")

            # Neighbor indices for these representatives
            fiber_indices = backend.gather1d(
                self.neighbor_map[:, q, :], repr_idx_tensor
            )

            def fiber_update(indices: Any) -> Any:
                # gather values including SINK (which is always 0)
                vals = backend.gather1d(state, indices)
                new_vals = backend.tensordot(
                    backend.cast(ptm, vals.dtype), vals, ([1], [0])
                )
                return new_vals

            # Apply PTM to all fibers
            new_vals_all = backend.vmap(fiber_update)(fiber_indices)

            # Flatten and scatter back
            state = backend.scatter(
                state,
                backend.reshape(fiber_indices, [-1, 1]),
                backend.reshape(new_vals_all, [-1]),
                mode="update",
            )
            # Ensure SINK stays 0
            sink_idx = backend.convert_to_tensor([[self.dim]], dtype="int32")
            sink_val = backend.zeros([1], dtype=state.dtype)
            state = backend.scatter(state, sink_idx, sink_val, mode="update")

        elif len(wires) == 2:
            ptm = self.get_ptm_2q(u)  # (16, 16)
            q1, q2 = wires

            # Representatives have I at both q1 AND q2
            # neighbor_map is indexed by (global_idx, qubit, code)
            # string at glob_idx has I at q1 IF neighbor_map[glob_idx, q1, 0] == glob_idx
            mask = (self.neighbor_map_np[: self.dim, q1, 0] == np.arange(self.dim)) & (
                self.neighbor_map_np[: self.dim, q2, 0] == np.arange(self.dim)
            )
            repr_indices = np.where(mask)[0]
            repr_idx_tensor = backend.convert_to_tensor(repr_indices, dtype="int32")

            # To get 16 indices, we use neighbor_map twice
            # indices at q1 (4) -> for each, indices at q2 (4) -> 16 total
            fiber4_q1 = backend.gather1d(
                self.neighbor_map[:, q1, :], repr_idx_tensor
            )  # (N_repr, 4)

            # Vmap over the 4 columns for q2 lookup
            def lookup_q2(idx_q1: Any) -> Any:
                return backend.gather1d(self.neighbor_map[:, q2, :], idx_q1)

            fiber16 = backend.vmap(lookup_q2, vectorized_argnums=0)(
                backend.transpose(fiber4_q1)
            )  # (4, N_repr, 4)
            fiber16 = backend.transpose(fiber16, (1, 0, 2))  # (N_repr, 4, 4)
            fiber16 = backend.reshape(fiber16, [-1, 16])

            def fiber_update_16(indices: Any) -> Any:
                vals = backend.gather1d(state, indices)
                new_vals = backend.tensordot(
                    backend.cast(ptm, vals.dtype), vals, ([1], [0])
                )
                return new_vals

            new_vals_all = backend.vmap(fiber_update_16)(fiber16)
            state = backend.scatter(
                state,
                backend.reshape(fiber16, [-1, 1]),
                backend.reshape(new_vals_all, [-1]),
                mode="update",
            )
            sink_idx = backend.convert_to_tensor([[self.dim]], dtype="int32")
            sink_val = backend.zeros([1], dtype=state.dtype)
            state = backend.scatter(state, sink_idx, sink_val, mode="update")

        return state

    def compute_expectation_scan(
        self,
        ham_structures: Any,
        ham_weights: Any,
        layer_fn: Callable[..., None],
        params_batch: Any,
        extra_inputs: Optional[Sequence[Any]] = None,
    ) -> Any:
        """
        Compute expectation value with JAX scan optimization for layers.

        :param ham_structures: Hamiltonian structure array.
        :type ham_structures: Any
        :param ham_weights: Hamiltonian weights.
        :type ham_weights: Any
        :param layer_fn: A function `f(circuit, params, *extra_inputs)` that defines a circuit layer.
        :type layer_fn: Callable
        :param params_batch: Batched parameters for the layers.
        :type params_batch: Any
        :param extra_inputs: Optional per-layer inputs for the layer function, with
            leading dimension matching ``params_batch``.
        :type extra_inputs: Optional[Sequence[Any]]
        :return: Final expectation value.
        :rtype: Any
        """
        state = self.get_initial_state(ham_structures, ham_weights)

        def scan_body(state: Any, scan_inputs: Any) -> Any:
            # scan_inputs might be a tuple or a single tensor depending on backend and extra_inputs
            if isinstance(scan_inputs, (tuple, list)):
                p_l = scan_inputs[0]
                args = scan_inputs[1:]
            else:
                p_l = scan_inputs
                args = ()

            if isinstance(state, (tuple, list)):
                state = state[0]

            c_layer = Circuit(self.N)
            layer_fn(c_layer, p_l, *args)
            ops = c_layer.to_qir()

            for op in reversed(ops):
                state = self.apply_gate(state, *_qir_gate_args(op))

            return state

        scan_inputs = (
            params_batch if extra_inputs is None else (params_batch, *extra_inputs)
        )
        # Workaround for general reverse
        if isinstance(scan_inputs, (tuple, list)):
            scan_inputs_rev = tuple([backend.reverse(x) for x in scan_inputs])
        else:
            scan_inputs_rev = backend.reverse(scan_inputs)

        # Prepare inputs for scan consistently as a tuple
        scan_inputs = (
            (params_batch,) if extra_inputs is None else (params_batch, *extra_inputs)
        )
        scan_inputs_rev = tuple([backend.reverse(x) for x in scan_inputs])

        if backend.name in ["jax", "tensorflow"]:
            final_state = backend.scan(scan_body, scan_inputs_rev, state)
        else:
            final_state = state
            # Manual scan for backends like NumPy to avoid abstract_backend inconsistencies
            for i in range(backend.shape_tuple(scan_inputs_rev[0])[0]):
                scan_inputs_i = tuple([x[i] for x in scan_inputs_rev])
                final_state = scan_body(final_state, scan_inputs_i)

        return self.expectation(final_state)


def pauli_propagation(
    c: Circuit,
    observable: Any,
    weights: Optional[Any] = None,
    k: int = 3,
) -> Any:
    r"""
    High-level API for Heisenberg-picture Pauli propagation.

    :param c: The quantum circuit to propagate through.
    :type c: Circuit
    :param observable: The initial observable. Can be:
        1. A list of (coeff, pauli_string) pairs, e.g., ``[(1.0, "ZZ"), (-0.5, "XI")]``.
        2. A structure array if ``weights`` is also provided.
    :type observable: Any
    :param weights: Optional weights if ``observable`` is a structure array.
    :type weights: Optional[Any]
    :param k: Maximum locality to track. Defaults to 3.
    :type k: int
    :return: Real-valued expectation value $\langle 0 | U^\dagger O U | 0 \rangle$.
    :rtype: Any

    .. code-block:: python

        import tensorcircuit as tc
        from tensorcircuit.pauliprop import pauli_propagation

        c = tc.Circuit(2)
        c.h(0)
        c.cnot(0, 1)

        # Compute expectation of Z0 + Z1
        obs = [(1.0, "ZI"), (1.0, "IZ")]
        energy = pauli_propagation(c, obs, k=2)
    """
    N = c._nqubits
    pp = PauliPropagationEngine(N, k)

    if weights is not None:
        state = pp.get_initial_state(observable, weights)
    elif (
        isinstance(observable, list)
        and len(observable) > 0
        and isinstance(observable[0], tuple)
    ):
        map_char = gates.PAULI_CHAR_TO_INDEX
        num_terms = len(observable)
        structures = np.zeros((num_terms, N), dtype=int)
        weights_arr = np.zeros(num_terms, dtype=np.complex64)
        for i, (coeff, p_str) in enumerate(observable):
            weights_arr[i] = coeff
            for j, char in enumerate(p_str):
                if j < N:
                    structures[i, j] = map_char[char]
        state = pp.get_initial_state(structures, weights_arr)
    elif isinstance(observable, tuple) and len(observable) == 2:
        state = pp.get_initial_state(observable[0], observable[1])
    else:
        raise ValueError("observable format not supported")

    ops = c.to_qir()
    for op in reversed(ops):
        state = pp.apply_gate(state, *_qir_gate_args(op))

    return pp.expectation(state)


class SparsePauliPropagationEngine:
    """
    A Truly Sparse Pauli Propagation Engine that tracks Pauli strings
    using bitpacked integers. No combinatorial basis is precomputed,
    making it suitable for hundreds of qubits.

    .. note::
        The engine internally uses single precision (``complex64``) for coefficients,
        but utilizes ``int64`` bit-packing for encoding Pauli strings.
        It is highly recommended to call ``tc.set_dtype("complex128")`` when
        using this engine. While the coefficients remain single-precision, this setting
        ensures the backend (especially JAX) enables native 64-bit support, which is
        essential for the ``int64`` encoding and bitwise operations used in the
        large-scale simulation.

    .. note::
        The numerical precision error of ``complex64`` is significantly smaller than the
        systematic approximation error from buffer truncation, making double-precision
        coefficients practically unnecessary for this engine.
    """

    def __init__(self, N: int, k: int, buffer_size: int = 2000) -> None:
        self.N = N
        self.k = k
        self.buffer_size = buffer_size
        # Number of signed int64 words to track 2 bits per qubit.
        # Use 31 qubits per word so Pauli codes never occupy the sign bit.
        self.W = (N + SPARSE_WORD_QUBITS - 1) // SPARSE_WORD_QUBITS

        self.pauli_mats = backend.convert_to_tensor(
            np.array(
                [
                    [[1, 0], [0, 1]],
                    [[0, 1], [1, 0]],
                    [[0, -1j], [1j, 0]],
                    [[1, 0], [0, -1]],
                ]
            )
        )

    def get_initial_state(self, structures: Any, weights: Any) -> Any:
        """
        Initialize the sparse state (codes, coefficients).

        :param structures: Hamiltonian structures [n_terms, n_qubits].
        :type structures: Any
        :param weights: Hamiltonian coefficients.
        :type weights: Any
        :return: A tuple of (codes, weights) representing the sparse state.
        :rtype: Any

        .. code-block:: python

            # Initialize Z0 + Z1 for a 100-qubit system
            engine = SparsePauliPropagationEngine(N=100, k=2, buffer_size=1000)
            structures = np.zeros((2, 100), dtype=int)
            structures[0, 0] = 3 # Z
            structures[1, 1] = 3 # Z
            weights = [1.0, 1.0]
            state = engine.get_initial_state(structures, weights)
        """
        K = backend
        structures = K.convert_to_tensor(structures, dtype="int32")
        weights = K.convert_to_tensor(weights, dtype="complex64")
        M = K.shape_tuple(structures)[0]

        codes = []
        for w in range(self.W):
            word = K.zeros((M,), dtype="int64")
            for i in range(SPARSE_WORD_QUBITS):
                q = w * SPARSE_WORD_QUBITS + i
                if q < self.N:
                    op = K.cast(structures[:, q], "int64")
                    word = word | (op << (2 * i))
            codes.append(word)
        codes = K.stack(codes, axis=1)  # (M, W)

        num_pad = self.buffer_size - M
        if num_pad > 0:
            codes = K.concat([codes, K.zeros((num_pad, self.W), dtype="int64") - 1])
            weights = K.concat([weights, K.zeros((num_pad,), dtype="complex64")])

        return self._aggregate_and_truncate(codes, weights)

    def string_to_code(self, s: Tuple[Tuple[int, ...], Tuple[int, ...]]) -> Any:
        """
        Convert a Pauli string representation ((qidx, ...), (opcode, ...))
        to its bit-packed int64 representation.

        :param s: Pauli string as ((qidx, ...), (opcode, ...)).
        :type s: Tuple[Tuple[int, ...], Tuple[int, ...]]
        :return: Bit-packed int64 tensor.
        :rtype: Any
        """
        K = backend
        qubits, opcodes = s
        codes = []
        for w in range(self.W):
            word = 0
            for i in range(SPARSE_WORD_QUBITS):
                q = w * SPARSE_WORD_QUBITS + i
                if q in qubits:
                    idx = qubits.index(q)
                    op = opcodes[idx]
                    word = word | (int(op) << (2 * i))
            codes.append(word)
        return K.convert_to_tensor(np.array(codes, dtype=np.int64), dtype="int64")

    def expectation(self, state: Any) -> Any:
        r"""
        Compute the expectation value $\langle 0| O(t) |0 \rangle$.
        Sum coefficients of purely Z observables in the final state.

        :param state: Propagated sparse observable state (codes, weights).
        :type state: Any
        :return: Real-valued expectation value.
        :rtype: Any
        """
        codes, coeffs = state
        K = backend
        is_z = K.ones(K.shape_tuple(codes)[0], dtype="bool")
        m55 = 0x5555555555555555
        for w in range(self.W):
            word = codes[:, w]
            low_bits = word & m55
            high_bits = (word >> 1) & m55
            word_is_z = (low_bits == high_bits) & (word != -1)
            is_z = is_z & word_is_z
        return K.real(K.sum(K.where(is_z, coeffs, 0.0)))

    def _get_weight(self, codes: Any) -> Any:
        K = backend
        total_weight = K.zeros(K.shape_tuple(codes)[0], dtype="int32")
        m55 = 0x5555555555555555
        for w in range(self.W):
            word = codes[:, w]
            non_iden = (word & m55) | ((word >> 1) & m55)
            # Use hardware-accelerated popcount if available via backend
            total_weight += K.cast(K.popc(non_iden), "int32")
        return total_weight

    def _aggregate_and_truncate(self, codes: Any, coeffs: Any) -> Any:
        K = backend
        M = K.shape_tuple(coeffs)[0]
        # Sort by codes to group duplicates
        sort_idx = K.lexsort([codes[:, i] for i in range(self.W - 1, -1, -1)])
        codes_s = codes[sort_idx]
        coeffs_s = coeffs[sort_idx]

        # Identify boundaries of unique codes
        is_diff = K.zeros((M - 1,), dtype="bool")
        for w in range(self.W):
            is_diff = is_diff | (codes_s[1:, w] != codes_s[:-1, w])
        is_diff = K.concat([K.convert_to_tensor([True], dtype="bool"), is_diff])

        # Aggregate coefficients
        seg_ids = K.cumsum(K.cast(is_diff, "int32")) - 1
        unique_coeffs = K.zeros((M,), dtype="complex64")
        unique_coeffs = K.scatter(
            unique_coeffs, K.reshape(seg_ids, [-1, 1]), coeffs_s, mode="add"
        )

        # Use aggregated coefficients at boundary positions for truncation
        agg_coeffs_at_i = unique_coeffs[seg_ids]
        magnitudes = K.where(is_diff, K.abs(agg_coeffs_at_i), -1.0)

        # Keep top buffer_size terms
        _, top_idx = K.top_k(magnitudes, self.buffer_size)

        final_codes = codes_s[top_idx]
        final_coeffs = agg_coeffs_at_i[top_idx]

        # Only segment boundaries represent unique codes; non-boundary rows are
        # duplicate slots that may be selected only to fill buffer_size.
        boundary_selected = is_diff[top_idx]
        final_coeffs = K.where(boundary_selected, final_coeffs, 0.0)

        # Nullify inactive/empty slots
        is_active = (K.abs(final_coeffs) > 1e-12) & (final_codes[:, 0] != -1)
        final_codes = K.where(K.reshape(is_active, [-1, 1]), final_codes, -1)
        final_coeffs = K.where(is_active, final_coeffs, 0.0)
        return (final_codes, final_coeffs)

    def apply_gate(
        self, state: Any, gate_name: str, wires: Any, params: Any = None
    ) -> Any:
        r"""
        Propagate the observable through a quantum gate in the Heisenberg picture.
        Applies $O \to U^\dagger O U$.

        :param state: Current sparse observable state (codes, weights).
        :type state: Any
        :param gate_name: Name of the gate (e.g., 'rx', 'cnot'); circuit gate aliases
            such as 'cx' are accepted.
        :type gate_name: str
        :param wires: List of qubit indices the gate acts on.
        :type wires: Any
        :param params: Optional gate parameters.
        :type params: Any
        :return: Updated sparse observable state (codes, weights).
        :rtype: Any
        """
        gate_name = Circuit.standardize_gate(gate_name)
        ptm = self._get_ptm(gate_name, wires, params)
        return self._apply_ptm(state, gate_name, wires, params, ptm)

    def _apply_ptm(
        self, state: Any, gate_name: str, wires: Any, params: Any, ptm: Any
    ) -> Any:
        indices, coeffs = state
        K = backend
        m = len(wires)
        ptm_complex = K.cast(ptm, "complex64")

        current = 0
        for q in wires:
            word, bit = q // SPARSE_WORD_QUBITS, (q % SPARSE_WORD_QUBITS) * 2
            current = current * 4 + K.where(
                indices[:, word] != -1, (indices[:, word] >> bit) & 3, 0
            )

        cols = [indices[:, i] for i in range(self.W)]
        if gate_name in _CLIFFORD_GATES:
            target = K.gather1d(
                K.cast(K.argmax(K.abs(ptm_complex), axis=0), "int64"), current
            )
            flat_coeffs = coeffs * K.gather1d(
                K.reshape(K.transpose(ptm_complex), [-1]), current * 4**m + target
            )
        elif gate_name in _PAULI_ROTATION_GATES and not (
            isinstance(params, dict)
            and {"unitary", "hamiltonian", "hermitian"}.intersection(params)
        ):
            gen = K.convert_to_tensor(_PAULI_ROTATION_GATES[gate_name], dtype="int64")
            flipped = K.bitwise_xor(current, gen)
            offset = current * 4**m
            target = K.reshape(K.stack([current, flipped], axis=1), [-1])
            pair_idx = K.reshape(
                K.stack(
                    [offset + current, offset + flipped],
                    axis=1,
                ),
                [-1],
            )
            multipliers = K.gather1d(
                K.reshape(K.transpose(ptm_complex), [-1]), pair_idx
            )
            flat_coeffs = (
                K.reshape(K.stack([coeffs, coeffs], axis=1), [-1]) * multipliers
            )
            cols = [K.repeat(col, 2, axis=0) for col in cols]
        else:
            target = K.convert_to_tensor(
                np.tile(np.arange(4**m), K.shape_tuple(indices)[0]), dtype="int64"
            )
            multipliers = K.gather1d(K.transpose(ptm_complex), current)
            flat_coeffs = K.reshape(coeffs[:, None] * multipliers, [-1])
            cols = [K.repeat(col, 4**m, axis=0) for col in cols]

        for j, q in enumerate(wires):
            word, bit = q // SPARSE_WORD_QUBITS, (q % SPARSE_WORD_QUBITS) * 2
            mask = ~(K.convert_to_tensor(3, dtype="int64") << bit)
            op = (target >> (2 * (m - j - 1))) & 3
            for i in range(self.W):
                cols[i] = K.where(
                    K.convert_to_tensor(i == word),
                    (cols[i] & mask) | (op << bit),
                    cols[i],
                )
        flat_indices = K.stack(cols, axis=1)

        if self.k < self.N:
            flat_coeffs = K.where(
                self._get_weight(flat_indices) <= self.k, flat_coeffs, 0.0
            )
        return self._aggregate_and_truncate(flat_indices, flat_coeffs)

    def _get_ptm(self, gate_name: str, wires: Sequence[int], params: Any) -> Any:
        if len(wires) not in (1, 2):
            raise NotImplementedError(
                "SparsePauliPropagationEngine only supports one- and two-qubit gates."
            )

        K = backend
        u = _gate_unitary(gate_name, len(wires), params)
        u_dag = K.conj(K.transpose(u))
        s1 = self.pauli_mats
        if len(wires) == 1:
            rot = K.matmul(K.matmul(u_dag, s1), u)
            res = K.matmul(
                K.conj(K.reshape(s1, [4, 4])), K.transpose(K.reshape(rot, [4, 4]))
            )
            return K.real(0.5 * res)
        else:
            s2 = K.reshape(
                K.reshape(s1, [4, 1, 2, 1, 2, 1]) * K.reshape(s1, [1, 4, 1, 2, 1, 2]),
                [16, 4, 4],
            )
            rot = K.matmul(K.matmul(u_dag, s2), u)
            res = K.matmul(
                K.conj(K.reshape(s2, [16, 16])), K.transpose(K.reshape(rot, [16, 16]))
            )
            return K.real(0.25 * res)

    def compute_expectation_scan(
        self,
        structures: Any,
        weights: Any,
        layer: Callable[[Any, Any], None],
        params: Any,
    ) -> Any:
        """
        Compute expectation value with JAX scan optimization for layers.

        :param structures: Initial Hamiltonian structures.
        :type structures: Any
        :param weights: Initial Hamiltonian weights.
        :type weights: Any
        :param layer: A function `f(circuit, params)` that defines a circuit layer.
        :type layer: Callable
        :param params: Batched parameters for the layers.
        :type params: Any
        :return: Final expectation value.
        :rtype: Any
        """
        K = backend
        state = self.get_initial_state(structures, weights)

        def step(s: Any, p: Any) -> Any:
            c = Circuit(self.N)
            layer(c, p)
            for op in reversed(c.to_qir()):
                gatef = op.get("gatef")
                name = getattr(gatef, "n", "any")
                if _SPARSE_GATE_FACTORIES.get(name) is not gatef:
                    name = "any"
                wires = op["index"]
                ptm = self._get_ptm("any", wires, {"unitary": op["gate"].tensor})
                s = self._apply_ptm(s, name, wires, op.get("parameters"), ptm)
            return s

        final_state = K.scan(step, params[::-1], state)
        return self.expectation(final_state)
