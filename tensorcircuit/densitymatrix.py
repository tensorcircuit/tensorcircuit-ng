"""
Quantum circuit class but with density matrix simulator
"""

# pylint: disable=invalid-name

from functools import reduce
from operator import add
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensornetwork as tn

from . import gates
from . import channels
from .channels import kraus_to_super_gate, recorded_kraus
from .circuit import Circuit
from .cons import backend, contractor, dtypestr
from .basecircuit import BaseCircuit
from .quantum import QuOperator, _infer_num_sites

Gate = gates.Gate
Tensor = Any


class DMCircuit(BaseCircuit):
    is_dm = True

    def __init__(
        self,
        nqubits: int,
        empty: bool = False,
        inputs: Optional[Tensor] = None,
        mps_inputs: Optional[QuOperator] = None,
        tensors: Optional[Sequence[Tensor]] = None,
        dminputs: Optional[Tensor] = None,
        mpo_dminputs: Optional[QuOperator] = None,
        split: Optional[Dict[str, Any]] = None,
        dim: Optional[int] = None,
        leakage: bool = False,
    ) -> None:
        r"""
        The density matrix simulator based on tensornetwork engine.
        Supports unitary evolution with a uniform local dimension ``dim >= 2``.

        :param nqubits: Number of sites (qubits when ``dim=2``).
        :type nqubits: int
        :param empty: if True, nothing initialized, only for internal use, defaults to False
        :type empty: bool, optional
        :param inputs: the state input for the circuit, defaults to None
        :type inputs: Optional[Tensor], optional
        :param mps_inputs: QuVector for a MPS like initial pure state.
        :type mps_inputs: Optional[QuOperator]
        :param tensors: Sequence of tensors for a MPS like initial pure state.
            The order of legs for each tensor is assumed to be (bond-left, physical, bond-right).
        :type tensors: Optional[Sequence[Tensor]]
        :param dminputs: the density matrix input for the circuit, defaults to None
        :type dminputs: Optional[Tensor], optional
        :param mpo_dminputs: QuOperator for a MPO like initial density matrix.
        :type mpo_dminputs: Optional[QuOperator]
        :param split: dict if two qubit gate is ready for split, including parameters for at least one of
            ``max_singular_values`` and ``max_truncation_err``.
        :type split: Optional[Dict[str, Any]]
        :param dim: Local Hilbert space dimension, defaults to 2.
        :type dim: Optional[int]
        :param leakage: If True, each qubit has an additional leaked level
            :math:`\vert 2 \rangle`. The gates and channels are still those of qubits and act
            trivially on leaked qubits, see also :py:func:`tensorcircuit.channels.leakagechannel`,
            :py:func:`tensorcircuit.channels.pairleakagechannel` and
            :py:func:`tensorcircuit.channels.leakedphasechannel`. ``multicontrol``,
            ``mpo``, ``rzm`` and ``cmz`` are contracted into a single tensor. A qubit
            observable is zero on leaked qubits, so that expectations only count the qubit
            levels. Input states have dimension 3 for each qubit. Defaults to False.
        :type leakage: bool
        """
        if leakage and dim is not None:
            raise ValueError("`leakage` is for qubits and cannot be used with `dim`.")
        self._leakage = leakage
        self._d = 3 if leakage else (2 if dim is None else dim)
        if not empty:
            if (
                (inputs is None)
                and (dminputs is None)
                and (mps_inputs is None)
                and (mpo_dminputs is None)
                and (tensors is None)
            ):
                # Get nodes on the interior
                self._nodes = self.all_zero_nodes(nqubits, dim=self._d)
                self._front = [n.get_edge(0) for n in self._nodes]
                self.coloring_nodes(self._nodes)
                self._double_nodes_front()

            elif inputs is not None:
                inputs = backend.convert_to_tensor(inputs)
                inputs = backend.cast(inputs, dtype=dtypestr)
                inputs = backend.reshape(inputs, [-1])
                N = inputs.shape[0]
                n = _infer_num_sites(N, self._d)
                if n != nqubits:
                    raise ValueError(
                        f"inputs has {N} elements => {n} sites (dim={self._d}), "
                        f"expected {nqubits} sites"
                    )
                inputs = backend.reshape(inputs, [self._d] * n)
                inputs_gate = Gate(inputs)
                self._nodes = [inputs_gate]
                self.coloring_nodes(self._nodes)
                self._front = [inputs_gate.get_edge(i) for i in range(n)]
                self._double_nodes_front()

            elif mps_inputs is not None:
                mps_nodes = list(mps_inputs.nodes)
                for i, n in enumerate(mps_nodes):
                    mps_nodes[i].tensor = backend.cast(n.tensor, dtypestr)  # type: ignore
                mps_edges = mps_inputs.out_edges + mps_inputs.in_edges
                self._nodes, self._front = self.copy_nodes(mps_nodes, mps_edges)
                self.coloring_nodes(self._nodes)
                self._double_nodes_front()

            elif dminputs is not None:
                dminputs = backend.convert_to_tensor(dminputs)
                dminputs = backend.cast(dminputs, dtype=dtypestr)
                dminputs = backend.reshape(dminputs, [self._d] * (2 * nqubits))
                dminputs_gate = Gate(dminputs)
                nodes = [dminputs_gate]
                self._front = [dminputs_gate.get_edge(i) for i in range(2 * nqubits)]
                self._nodes = nodes
                self.coloring_nodes(self._nodes)
            elif tensors is not None:
                self._nodes, self._front = self._tensors_to_nodes(tensors)
                self.coloring_nodes(self._nodes)
                self._double_nodes_front()

            else:  # mpo_dminputs is not None
                mpo_nodes = list(mpo_dminputs.nodes)  # type: ignore
                for i, n in enumerate(mpo_nodes):
                    mpo_nodes[i].tensor = backend.cast(n.tensor, dtypestr)  # type: ignore
                mpo_edges = mpo_dminputs.out_edges + mpo_dminputs.in_edges  # type: ignore
                self._nodes = mpo_nodes
                self._front = mpo_edges
                self.coloring_nodes(self._nodes)

            self._start_index = len(self._nodes)

        self._nqubits = nqubits
        self.inputs = inputs
        self.dminputs = dminputs
        self.mps_inputs = mps_inputs
        self.tensors = tensors
        self.mpo_dminputs = mpo_dminputs
        self.split = split

        self.circuit_param = {
            "nqubits": nqubits,
            "inputs": inputs,
            "mps_inputs": mps_inputs,
            "tensors": tensors,
            "dminputs": dminputs,
            "mpo_dminputs": mpo_dminputs,
            "split": split,
            "dim": dim,
            "leakage": leakage,
        }

        self._qir: List[Dict[str, Any]] = []
        self._extra_qir: List[Dict[str, Any]] = []

    def _double_nodes_front(self) -> None:
        lnodes, lfront = self.copy_nodes(self._nodes, self._front, conj=True)
        self._front.extend(lfront)
        self._nodes.extend(lnodes)

    @classmethod
    def _meta_apply_channels(cls) -> None:
        for k in channels.channels:
            setattr(
                cls,
                k,
                cls.apply_general_kraus_delayed(getattr(channels, k + "channel")),
            )
            doc = """
            Apply %s quantum channel on the circuit.
            See :py:meth:`tensorcircuit.channels.%schannel`

            :param index: Qubit number that the gate applies on.
            :type index: int.
            :param vars: Parameters for the channel.
            :type vars: float.
            """ % (
                k,
                k,
            )
            getattr(cls, k).__doc__ = doc

    def _copy_DMCircuit(self) -> "DMCircuit":
        newnodes, newfront = self._copy()
        newDMCircuit = type(self)(self._nqubits, empty=True)
        newDMCircuit._nqubits = self._nqubits
        newDMCircuit._front = newfront
        newDMCircuit._nodes = newnodes
        return newDMCircuit

    _copy_dm_tensor = BaseCircuit._copy_state_tensor

    def _contract(self) -> None:
        t = contractor(self._nodes, output_edge_order=self._front)
        self._nodes = [t]

    @staticmethod
    def check_kraus(kraus: Sequence[Gate]) -> bool:
        r"""
        Check if Kraus operators satisfy the completeness relation:
        :math:`\sum_i K_i^\dagger K_i = I`

        :param kraus: Sequence of Kraus operators
        :type kraus: Sequence[Gate]
        :return: True if completeness relation is satisfied within tolerance
        :rtype: bool
        :raises ValueError: If completeness relation is not satisfied
        """
        k_tensors = [k.tensor if isinstance(k, tn.Node) else k for k in kraus]
        shape = backend.shape_tuple(k_tensors[0])
        dim = int(2 ** (len(shape) / 2))

        k_mats = [backend.reshape(k, [dim, dim]) for k in k_tensors]
        sum_kk = backend.zeros([dim, dim], dtype=k_tensors[0].dtype)
        for k in k_mats:
            kdag = backend.conj(backend.transpose(k))
            sum_kk = sum_kk + backend.matmul(kdag, k)

        identity = backend.eye(dim, dtype=sum_kk.dtype)
        if not np.allclose(sum_kk, identity, atol=1e-5):
            raise ValueError("Kraus operators do not satisfy completeness relation")

        return True

    def apply_general_kraus(
        self, kraus: Sequence[Gate], *index: Any, name: Optional[str] = None, **kws: Any
    ) -> None:
        """
        Apply the channel given by Kraus operators and record it as the built-in channels.
        It is not recorded if the operators act on different qubits.

        :param kraus: Kraus operators
        :type kraus: Sequence[Gate]
        :param index: The qubits the channel acts on, or a list of them for each operator
        :type index: int
        :param name: name of the channel, defaults to None
        :type name: Optional[str], optional
        """
        index = index or (kws["index"],)
        if not isinstance(index[0], int):
            if len({tuple(i) for i in index[0]}) > 1:
                self._recorded = False
                return DMCircuit._apply_kraus(self, kraus, index[0])
            index = index[0][0]
        kind = getattr(kraus, "name", None)
        tensors = [
            gates.array_to_tensor(k.tensor if isinstance(k, tn.Node) else k)
            for k in kraus
        ]
        d = int(np.prod(tensors[0].shape) ** (0.5 / len(index)) + 0.5)
        self.apply_general_kraus_delayed(recorded_kraus)(
            self,
            *index,
            kraus=backend.stack([backend.reshaped(k, d) for k in tensors]),
            kind=kind,
            is_unitary=bool(getattr(kraus, "is_unitary", False)),
            name=name or kind or "general_kraus",
        )

    general_kraus = apply_general_kraus

    def _apply_kraus(
        self, kraus: Sequence[Gate], index: Sequence[Tuple[int, ...]]
    ) -> None:
        # note the API difference for index arg between DM and DM2
        assert len(kraus) == len(index) or len(index) == 1
        if len(index) == 1:
            index = [index[0]]
            kraus = self._embed_kraus(kraus)
            index = index * len(kraus)
        self._contract()
        circuits = []
        for k, i in zip(kraus, index):
            dmc = self._copy_DMCircuit()
            dmc.apply_general_gate(k, *i)
            dd = dmc.densitymatrix()
            circuits.append(dd)
        tensor = reduce(add, circuits)
        tensor = backend.reshaped(tensor, d=self._d)
        self._nodes = [Gate(tensor)]
        dangling = [e for e in self._nodes[0]]
        self._front = dangling
        setattr(self, "state_tensor", None)

    @staticmethod
    def apply_general_kraus_delayed(
        krausf: Callable[..., Sequence[Gate]],
        **kws: Any,
    ) -> Callable[..., None]:
        _ = kws

        def apply(self: "DMCircuit", *index: int, **vars: float) -> None:
            localname = vars.get("name", None)
            for key in ["status", "name"]:
                if key in vars:
                    del vars[key]
            # compatibility with circuit API
            kraus = krausf(**vars)
            if localname is None:
                localname = getattr(kraus, "name", None)
            if localname is None:
                localname = getattr(krausf, "__name__", "channel").replace(  # type: ignore
                    "channel", ""
                )
            self._apply_kraus(kraus, [index])
            self._qir.append(
                {
                    "index": index,
                    "name": localname,
                    "is_channel": True,
                    "channel_f": krausf,
                    "channel_parameters": vars,
                    "channel_unitary": False,
                }
            )

        return apply

    def densitymatrix(self, check: bool = False, reuse: bool = True) -> Tensor:
        """
        Return the output density matrix of the circuit.

        :param check: check whether the final return is a legal density matrix, defaults to False
        :type check: bool, optional
        :param reuse: whether to reuse previous results, defaults to True
        :type reuse: bool, optional
        :return: The output densitymatrix in 2D shape tensor form
        :rtype: Tensor
        """
        nodes, d_edges = self._copy_dm_tensor(conj=False, reuse=reuse)
        if len(nodes) > 1:
            t = contractor(nodes, output_edge_order=d_edges)
        else:
            t = nodes[0]
        dm = backend.reshapem(t.tensor)
        if check:
            self.check_density_matrix(dm)
        return dm

    state = densitymatrix

    def wavefunction(self) -> Tensor:
        """
        get the wavefunction of outputs,
        raise error if the final state is not purified
        [Experimental: the phase factor is not fixed for different backend]

        :return: wavefunction vector
        :rtype: Tensor
        """
        dm = self.densitymatrix()
        e, v = backend.eigh(dm)
        np.testing.assert_allclose(
            e[:-1], backend.zeros([self._d**self._nqubits - 1]), atol=1e-5
        )
        return v[:, -1]

    get_dm_as_quvector = BaseCircuit.quvector

    def get_dm_as_quoperator(self) -> QuOperator:
        """
        Get the representation of the output state in the form of ``QuOperator``
        while maintaining the circuit uncomputed

        :return: ``QuOperator`` representation of the output state from the circuit
        :rtype: QuOperator
        """
        _, edges = self._copy()
        return QuOperator(edges[: self._nqubits], edges[self._nqubits :])

    def expectation(
        self,
        *ops: Tuple[tn.Node, List[int]],
        reuse: bool = True,
        noise_conf: Optional[Any] = None,
        status: Optional[Tensor] = None,
        **kws: Any,
    ) -> tn.Node.tensor:
        """
        Compute the expectation of corresponding operators.

        :param ops: Operator and its position on the circuit,
            eg. ``(tc.gates.z(), [1, ]), (tc.gates.x(), [2, ])`` is for operator :math:`Z_1X_2`.
        :type ops: Tuple[tn.Node, List[int]]
        :param reuse: whether contract the density matrix in advance, defaults to True
        :type reuse: bool
        :param noise_conf: Noise Configuration, defaults to None
        :type noise_conf: Optional[NoiseConf], optional
        :param status: external randomness given by tensor uniformly from [0, 1], defaults to None,
            used for noisfy circuit sampling
        :type status: Optional[Tensor], optional
        :return: Tensor with one element
        :rtype: Tensor
        """
        from .noisemodel import expectation_noisfy

        if noise_conf is None:
            nodes = self.expectation_before(*ops, reuse=reuse)
            return contractor(nodes).tensor
        else:
            return expectation_noisfy(
                self,
                *ops,
                noise_conf=noise_conf,
                status=status,
                **kws,
            )

    @staticmethod
    def check_density_matrix(dm: Tensor) -> None:
        tr = backend.trace(dm)
        if not np.allclose(tr, 1.0, atol=1e-5):
            raise ValueError(
                f"input is not a valid density matrix: trace={tr} (expected 1.0)"
            )

    def to_circuit(self, circuit_params: Optional[Dict[str, Any]] = None) -> Circuit:
        """
        convert into state simulator
        (current implementation ignores all noise channels)

        :param circuit_params: kws to initialize circuit object,
            defaults to None
        :type circuit_params: Optional[Dict[str, Any]], optional
        :return: Circuit with no noise
        :rtype: Circuit
        """
        if self._leakage:
            circuit_params = {"leakage": True, **(circuit_params or {})}
        qir = self.to_qir()
        c = Circuit.from_qir(qir, circuit_params)
        return c  # type: ignore


DMCircuit._meta_apply()
DMCircuit._meta_apply_channels()


class DMCircuit2(DMCircuit):
    def _apply_kraus(  # type: ignore[override]
        self, kraus: Sequence[Gate], *index: int
    ) -> None:
        # incompatible API for now
        kraus = self._embed_kraus(kraus)
        kraus = [
            Gate(
                backend.cast(
                    (
                        k.tensor
                        if isinstance(k, tn.Node)
                        else backend.convert_to_tensor(k)
                    ),
                    dtypestr,
                )
            )
            for k in kraus
        ]
        self._attach_superoperator(kraus_to_super_gate(kraus), *index)

    def apply_superoperator(self, superop: Tensor, *index: int) -> None:
        r"""
        Apply a channel given as a superoperator on the qubits ``index``.
        Composing gates and channels into one superoperator keeps the tensor
        network, and thus jit compilation, the same when only their values change.

        .. warning::

            This is a low-level method; use it with care. The superoperator is
            attached to the tensor network only and is **not** recorded in the
            circuit IR. Methods that rebuild or export the circuit from the IR,
            such as ``to_qir``, ``inverse``, ``to_circuit``, ``to_qiskit`` and
            ``draw``, silently drop it without an error, while detector
            probabilities that need the IR raise an error. Neither the shape nor the
            physicality (complete positivity, trace preservation) of ``superop``
            is checked.

        :Example:

        >>> c = tc.DMCircuit2(2)
        >>> kraus = tc.channels.isotropicdepolarizingchannel(0.1, 2)
        >>> c.apply_superoperator(tc.channels.kraus_to_super_gate(kraus), 0, 1)

        :param superop: Matrix of shape :math:`[d^{2k}, d^{2k}]` for :math:`k`
            qubits acting on the row-major vectorized density matrix, i.e.
            :math:`\sum_j K_j \otimes K_j^*` for Kraus operators :math:`K_j`, as
            given by :func:`tensorcircuit.channels.kraus_to_super_gate`; the row
            and column legs are each ordered as ``index`` for the ket, then
            ``index`` for the bra
        :type superop: Tensor
        :param index: The qubits the channel acts on, in the order of the legs of ``superop``
        :type index: int
        """
        self._recorded = False
        self._attach_superoperator(superop, *index)

    def _attach_superoperator(self, superop: Tensor, *index: int) -> None:
        superop = backend.cast(backend.convert_to_tensor(superop), dtypestr)
        index = tuple(i if i >= 0 else self._nqubits + i for i in index)
        nlegs = 4 * len(index)
        super_op = Gate(backend.reshape(superop, [self._d] * nlegs))
        o2i = int(nlegs / 2)
        r2l = int(nlegs / 4)
        for i, ind in enumerate(index):
            super_op.get_edge(i + r2l + o2i) ^ self._front[ind + self._nqubits]
            self._front[ind + self._nqubits] = super_op.get_edge(i + r2l)
            super_op.get_edge(i + o2i) ^ self._front[ind]
            self._front[ind] = super_op.get_edge(i)
        self._nodes.append(super_op)
        setattr(self, "state_tensor", None)

    @staticmethod
    def apply_general_kraus_delayed(
        krausf: Callable[..., Sequence[Gate]],
        **kws: Any,
    ) -> Callable[..., None]:
        _ = kws

        def apply(self: "DMCircuit2", *index: int, **vars: float) -> None:
            localname = vars.get("name", None)
            for key in ["status", "name"]:
                if key in vars:
                    del vars[key]
            kraus = krausf(**vars)
            if localname is None:
                localname = getattr(kraus, "name", None)
            if localname is None:
                localname = getattr(krausf, "__name__", "channel").replace(  # type: ignore
                    "channel", ""
                )
            self._apply_kraus(kraus, *index)
            self._qir.append(
                {
                    "index": index,
                    "name": localname,
                    "is_channel": True,
                    "channel_f": krausf,
                    "channel_parameters": vars,
                    "channel_unitary": False,
                }
            )

        return apply


DMCircuit2._meta_apply()
DMCircuit2._meta_apply_channels()
