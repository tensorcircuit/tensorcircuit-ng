"""
Methods for abstract circuits independent of nodes, edges and contractions
"""

# pylint: disable=invalid-name

import json
import logging
from functools import reduce
from operator import add
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import tensornetwork as tn

from . import gates
from .cons import backend, dtypestr
from .quantum import QuOperator
from .channels import embed_diagonal, embed_kraus
from .interfaces.tensortrans import tensor_to_numpy
from .utils import is_sequence
from .vis import qir2tex

logger = logging.getLogger(__name__)

Gate = gates.Gate
Tensor = Any

sgates = (
    ["i", "x", "y", "z", "h", "t", "s", "td", "sd", "wroot"]
    + ["cnot", "cz", "swap", "cy", "ox", "oy", "oz"]
    + ["toffoli", "fredkin"]
)
vgates = [
    "r",
    "cr",
    "u",
    "cu",
    "rx",
    "ry",
    "rz",
    "phase",
    "rxx",
    "ryy",
    "rzz",
    "cphase",
    "crx",
    "cry",
    "crz",
    "orx",
    "ory",
    "orz",
    "iswap",
    "any",
    "exp",
    "exp1",
    "su4",
]
mpogates = ["multicontrol", "mpo"]
gate_aliases = [
    ["cnot", "cx"],
    ["fredkin", "cswap"],
    ["toffoli", "ccnot"],
    ["toffoli", "ccx"],
    ["any", "unitary"],
    ["sd", "sdg"],
    ["td", "tdg"],
]
diaggates = ["diagonal", "rzm", "cmz"]

defined_gates = (
    sgates + vgates + mpogates + diaggates + [alias[1] for alias in gate_aliases]
)


def _is_number(x: Any, value: float) -> bool:
    # never compare tensors, which may be traced
    return isinstance(x, (int, float)) and x == value


class AbstractCircuit:
    _nqubits: int
    _d: int = 2
    _leakage: bool = False
    _recorded: bool = True  # whether the qir has all operations
    _qir: List[Dict[str, Any]]
    _extra_qir: List[Dict[str, Any]]
    inputs: Tensor
    circuit_param: Dict[str, Any]
    is_mps: bool

    sgates = sgates
    vgates = vgates
    mpogates = mpogates
    diaggates = diaggates
    gate_aliases = gate_aliases
    # instructions whose ``index`` refers to measurement records instead of qubits
    record_instructions = ["detector", "observable_include"]
    # instructions without effect on the state, skipped when simulating the
    # measurements and detectors
    passive_instructions = [
        "detector",
        "barrier",
        "delay",
        "tick",
        "qubit_coords",
        "shift_coords",
    ]

    def apply_general_gate(
        self,
        gate: Union[Gate, QuOperator],
        *index: int,
        name: Optional[str] = None,
        split: Optional[Dict[str, Any]] = None,
        mpo: bool = False,
        diagonal: bool = False,
        ir_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        An implementation of this method should also append gate dictionary to self._qir
        """
        raise NotImplementedError

    @staticmethod
    def _is_qubit_gate(gate: Any) -> bool:
        edges = gate.edges if isinstance(gate, tn.Node) else gate.out_edges
        return all(e.dimension == 2 for e in edges)

    def _embed_gate(self, gate: Any, diagonal: bool = False) -> Any:
        # a qubit gate acts trivially when any of its qubits is leaked
        if not self._leakage or not self._is_qubit_gate(gate):
            return gate
        if diagonal:
            diag = gate.tensor if isinstance(gate, tn.Node) else gate.copy().eval()
            return gates.Gate(embed_diagonal(diag))
        if isinstance(gate, tn.Node):
            return embed_kraus([gate], is_unitary=True)[0]
        # gates in the form of a network are contracted first
        dense = embed_kraus([gates.Gate(gate.copy().eval())], is_unitary=True)[0].tensor
        n = len(gate.out_edges)
        return QuOperator.from_tensor(dense, range(n), range(n, 2 * n))

    @staticmethod
    def apply_general_variable_gate_delayed(
        gatef: Callable[..., Any],
        name: Optional[str] = None,
        mpo: bool = False,
        diagonal: bool = False,
    ) -> Callable[..., None]:
        if name is None:
            name = getattr(gatef, "n")

        def apply(self: "AbstractCircuit", *index: int, **vars: Any) -> None:

            split = None
            localname = name
            if "name" in vars:
                localname = vars["name"]
                del vars["name"]
            if "split" in vars:
                split = vars["split"]
                del vars["split"]

            if name in diaggates or localname in diaggates:
                if "dim" not in vars:
                    vars["dim"] = self._d
                    if self._leakage and (
                        name != "diagonal"
                        or backend.sizen(gates.array_to_tensor(vars["diag"]))
                        == 2 ** len(index)
                    ):
                        vars["dim"] = 2
                if name in ["rzm", "cmz"] and "n" not in vars:
                    vars["n"] = len(index)
            if name == "any" and self._d != 2 and vars.get("dim") is None:
                vars["dim"] = self._d
                if self._leakage:
                    u = vars["unitary"]
                    u = u.tensor if isinstance(u, tn.Node) else gates.array_to_tensor(u)
                    if backend.sizen(u) == 4 ** len(index):
                        vars["dim"] = 2

            gate = self._embed_gate(gatef(**vars), diagonal)

            self.apply_general_gate(
                gate,
                *index,
                name=localname,
                split=split,
                mpo=mpo,
                diagonal=diagonal,
                ir_dict={
                    "gatef": gatef,
                    "index": index,
                    "name": localname,
                    "split": split,
                    "mpo": mpo,
                    "diagonal": diagonal,
                    "parameters": vars,
                },
            )

        def apply_list(self: "AbstractCircuit", *index: int, **vars: Any) -> None:
            if isinstance(index[0], int):
                apply(self, *index, **vars)
            elif is_sequence(index[0]) or isinstance(index[0], range):
                for i, ind in enumerate(zip(*index)):
                    nvars = {}
                    for k, v in vars.items():
                        try:
                            nvars[k] = v[i]
                        except Exception:  # pylint: disable=W0703
                            # (TypeError, IndexError) is not enough,
                            # tensorflow.python.framework.errors_impl.InvalidArgumentError
                            # not ideally captured here
                            nvars[k] = v
                    apply(self, *ind, **nvars)
            else:
                raise ValueError(
                    f"Illegal index specification: each positional index must be an int "
                    f"or a sequence/range of ints, got first element of type "
                    f"{type(index[0]).__name__}: {index[0]!r}"
                )

        return apply_list

    @staticmethod
    def apply_general_gate_delayed(
        gatef: Callable[[], Gate],
        name: Optional[str] = None,
        mpo: bool = False,
    ) -> Callable[..., None]:
        """
        Internal helper for registering named gate methods.

        Apply an arbitrary unitary via ``c.unitary(matrix, *index)`` instead.
        """
        # it is more like a register instead of apply
        # nested function must be utilized, functools.partial doesn't work for method register on class
        # see https://re-ra.xyz/Python-中实例方法动态绑定的几组最小对立/
        if name is None:
            name = getattr(gatef, "n")
        defaultname = name

        def apply(
            self: "AbstractCircuit",
            *index: int,
            split: Optional[Dict[str, Any]] = None,
            name: Optional[str] = None,
        ) -> None:
            if name is not None:
                localname = name
            else:
                localname = defaultname

            # split = None
            gate = self._embed_gate(gatef())
            gate_dict = {"gatef": gatef}

            self.apply_general_gate(
                gate,
                *index,
                name=localname,
                split=split,
                mpo=mpo,
                ir_dict=gate_dict,
            )

        def apply_list(self: "AbstractCircuit", *index: int, **kws: Any) -> None:
            if isinstance(index[0], int):
                apply(self, *index, **kws)
            elif is_sequence(index[0]) or isinstance(index[0], range):
                for ind in zip(*index):
                    apply(self, *ind, **kws)
            else:
                raise ValueError(
                    f"Illegal index specification: each positional index must be an int "
                    f"or a sequence/range of ints, got first element of type "
                    f"{type(index[0]).__name__}: {index[0]!r}"
                )

        return apply_list

    @classmethod
    def _meta_apply(cls) -> None:
        """
        The registration of gate methods on circuit class using reflection mechanism
        """
        for g in sgates:
            setattr(
                cls, g, cls.apply_general_gate_delayed(gatef=getattr(gates, g), name=g)
            )
            setattr(
                cls,
                g.upper(),
                cls.apply_general_gate_delayed(gatef=getattr(gates, g), name=g),
            )
            matrix = gates.matrix_for_gate(getattr(gates, g)())
            matrix = gates.bmatrix(matrix)
            doc = """
            Apply **%s** gate on the circuit.
            See :py:meth:`tensorcircuit.gates.%s_gate`.


            :param index: Qubit number that the gate applies on.
                The matrix for the gate is

                .. math::

                      %s

            :type index: int.
            """ % (
                g.upper(),
                g,
                matrix,
            )
            getattr(cls, g).__doc__ = doc
            getattr(cls, g.upper()).__doc__ = doc

        for g in vgates:
            setattr(
                cls,
                g,
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g), name=g
                ),
            )
            setattr(
                cls,
                g.upper(),
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g), name=g
                ),
            )
            doc = """
            Apply **%s** gate with parameters on the circuit.
            See :py:meth:`tensorcircuit.gates.%s_gate`.


            :param index: Qubit number that the gate applies on.
            :type index: int.
            :param vars: Parameters for the gate.
            :type vars: float.
            """ % (
                g.upper(),
                g,
            )
            getattr(cls, g).__doc__ = doc
            getattr(cls, g.upper()).__doc__ = doc

        for g in mpogates:
            setattr(
                cls,
                g,
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g), name=g, mpo=True
                ),
            )
            setattr(
                cls,
                g.upper(),
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g), name=g, mpo=True
                ),
            )
            doc = """
            Apply %s gate in MPO format on the circuit.
            See :py:meth:`tensorcircuit.gates.%s_gate`.

            :param index: Qubit number that the gate applies on.
            :type index: int.
            :param vars: Parameters for the gate.
            :type vars: float.
            """ % (
                g,
                g,
            )
            getattr(cls, g).__doc__ = doc
            getattr(cls, g.upper()).__doc__ = doc

        for g in diaggates:
            setattr(
                cls,
                g,
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g + "_gate"), name=g, diagonal=True
                ),
            )
            setattr(
                cls,
                g.upper(),
                cls.apply_general_variable_gate_delayed(
                    gatef=getattr(gates, g + "_gate"), name=g, diagonal=True
                ),
            )
            doc = """
            Apply %s gate on the circuit using hyperedge support for digonal gates.
            See :py:meth:`tensorcircuit.gates.%s_gate`.

            :param index: Qubit number that the gate applies on.
            :type index: int.
            :param vars: Parameters for the gate.
            :type vars: float.
            """ % (
                g,
                g,
            )
            getattr(cls, g).__doc__ = doc
            getattr(cls, g.upper()).__doc__ = doc

        for gate_alias in gate_aliases:
            present_gate = gate_alias[0]
            for alias_gate in gate_alias[1:]:
                setattr(cls, alias_gate, getattr(cls, present_gate))

    def to_qir(self, enable_instruction: bool = False) -> List[Dict[str, Any]]:
        """
        Return the quantum intermediate representation of the circuit.

        :Example:

        .. code-block:: python

            >>> c = tc.Circuit(2)
            >>> c.CNOT(0, 1)
            >>> c.to_qir()
            [{'gatef': cnot, 'gate': Gate(
                name: 'cnot',
                tensor:
                    array([[[[1.+0.j, 0.+0.j],
                            [0.+0.j, 0.+0.j]],

                            [[0.+0.j, 1.+0.j],
                            [0.+0.j, 0.+0.j]]],


                        [[[0.+0.j, 0.+0.j],
                            [0.+0.j, 1.+0.j]],

                            [[0.+0.j, 0.+0.j],
                            [1.+0.j, 0.+0.j]]]], dtype=complex64),
                edges: [
                    Edge(Dangling Edge)[0],
                    Edge(Dangling Edge)[1],
                    Edge('cnot'[2] -> 'qb-1'[0] ),
                    Edge('cnot'[3] -> 'qb-2'[0] )
                ]), 'index': (0, 1), 'name': 'cnot', 'split': None, 'mpo': False}]

        :param enable_instruction: whether to include the measurement, reset and other
            instructions, defaults to False, i.e. gates only
        :type enable_instruction: bool, optional
        :return: The quantum intermediate representation of the circuit, i.e. the
            gates, and the instructions if enabled, in time order.
        :rtype: List[Dict[str, Any]]

        .. note:: Returns a shallow copy of the internal instruction list, so the
            caller may freely mutate the result without corrupting this circuit's own IR.
        """
        if enable_instruction:
            return self._merge_extra_qir(self._qir, getattr(self, "_extra_qir", []))
        return list(self._qir)

    @classmethod
    def from_qir(
        cls,
        qir: List[Dict[str, Any]],
        circuit_params: Optional[Dict[str, Any]] = None,
        allow_channel: bool = False,
    ) -> "AbstractCircuit":
        """
        Restore the circuit from the quantum intermediate representation.

        :Example:

        >>> c = tc.Circuit(3)
        >>> c.H(0)
        >>> c.rx(1, theta=tc.array_to_tensor(0.7))
        >>> c.exp1(0, 1, unitary=tc.gates._zz_matrix, theta=tc.array_to_tensor(-0.2), split=split)
        >>> len(c)
        7
        >>> c.expectation((tc.gates.z(), [1]))
        array(0.764842+0.j, dtype=complex64)
        >>> qirs = c.to_qir()
        >>>
        >>> c = tc.Circuit.from_qir(qirs, circuit_params={"nqubits": 3})
        >>> len(c._nodes)
        7
        >>> c.expectation((tc.gates.z(), [1]))
        array(0.764842+0.j, dtype=complex64)

        :param qir: The quantum intermediate representation of a circuit, i.e. the
            gates and optionally the instructions in time order, as given by
            :py:meth:`to_qir`.
        :type qir: List[Dict[str, Any]]
        :param circuit_params: Extra circuit parameters.
        :type circuit_params: Optional[Dict[str, Any]]
        :param allow_channel: Whether to replay noise channels. If False, channel
            entries are omitted, defaults to False. A state circuit keeps the outcome
            of a channel if it is already drawn in the qir.
        :type allow_channel: bool, optional
        :return: The circuit have same gates and instructions in the qir.
        :rtype: Circuit
        """
        if circuit_params is None:
            circuit_params = {}
        if "nqubits" not in circuit_params:
            # the largest qubit index plus one, detectors index measurements instead,
            # and some instructions, e.g. tick, have no qubits
            circuit_params["nqubits"] = 1 + max(
                (
                    i
                    for d in qir
                    if not cls._is_record_instruction(d)
                    for i in d.get("index", [])
                ),
                default=0,
            )

        c = cls(**circuit_params)
        c.append_from_qir(qir, allow_channel=allow_channel)
        return c

    @staticmethod
    def _apply_qir(
        c: "AbstractCircuit", qir: List[Dict[str, Any]], allow_channel: bool = False
    ) -> "AbstractCircuit":
        for d in qir:
            if d.get("is_channel", False):
                if allow_channel and "gatef" in d and not getattr(c, "is_dm", False):
                    # the gate drawn in a trajectory is kept together with its channel
                    c.apply_general_variable_gate_delayed(d["gatef"], d["name"])(
                        c, *d["index"], **d["parameters"], split=d.get("split")
                    )
                    c._qir[-1].update({k: d[k] for k in d if "channel" in k})
                elif allow_channel:
                    channel_f = d.get("channel_f", None)
                    if channel_f is None:
                        raise ValueError("QIR channel entry is missing `channel_f`.")
                    channel_parameters = d.get("channel_parameters", {})
                    kwargs = dict(channel_parameters)
                    if "name" in d:
                        kwargs["name"] = d["name"]
                    channel_unitary = d.get("channel_unitary", False)
                    c.apply_general_kraus_delayed(channel_f, is_unitary=channel_unitary)(  # type: ignore
                        c, *d["index"], **kwargs
                    )
                continue
            if "parameters" not in d:
                c.apply_general_gate_delayed(d["gatef"], d["name"], mpo=d["mpo"])(
                    c, *d["index"], split=d["split"]
                )
            else:
                c.apply_general_variable_gate_delayed(
                    d["gatef"],
                    d["name"],
                    mpo=d.get("mpo", False),
                    diagonal=d.get("diagonal", False),
                )(c, *d["index"], **d["parameters"], split=d.get("split"))
        return c

    def inverse(
        self, circuit_params: Optional[Dict[str, Any]] = None
    ) -> "AbstractCircuit":
        """
        inverse the circuit, return a new inversed circuit

        :EXAMPLE:

        >>> c = tc.Circuit(2)
        >>> c.H(0)
        >>> c.rzz(1, 2, theta=0.8)
        >>> c1 = c.inverse()

        :param circuit_params: keywords dict for initialization the new circuit, defaults to None
        :type circuit_params: Optional[Dict[str, Any]], optional
        :return: the inversed circuit
        :rtype: Circuit
        """
        if circuit_params is None:
            circuit_params = {}
        if hasattr(self, "circuit_param"):
            for k, v in self.circuit_param.items():
                if (
                    k
                    not in [
                        "inputs",
                        "tableau_inputs",
                        "tensors",
                        "wavefunction",
                        "mps_inputs",
                        "dminputs",
                    ]
                    and k not in circuit_params
                ):
                    circuit_params[k] = v
        if "nqubits" not in circuit_params:
            if hasattr(self, "_nqubits"):
                circuit_params["nqubits"] = self._nqubits
            elif hasattr(self, "num_qubits"):
                circuit_params["nqubits"] = self.num_qubits

        # TODO(@refraction-ray): make the init args consistent across diff classes

        c = type(self)(**circuit_params)
        for d in reversed(self._qir):
            if d.get("is_channel", False):
                # Channels are generally non-unitary and not invertible.
                # Keep inverse behavior consistent with previous logic.
                continue
            if "parameters" not in d:
                gate_n = getattr(d["gatef"], "n", None)
                if gate_n in self.sgates and gate_n not in [
                    "wroot",
                    "sd",
                    "td",
                    "s",
                    "t",
                ]:
                    self.apply_general_gate_delayed(
                        d["gatef"], d["name"], mpo=d["mpo"]
                    )(c, *d["index"], split=d["split"])
                elif gate_n in ["sd", "td"]:
                    self.apply_general_gate_delayed(
                        getattr(gates, gate_n[:-1]), d["name"], mpo=d["mpo"]
                    )(c, *d["index"], split=d["split"])
                elif gate_n in ["s", "t"]:
                    self.apply_general_gate_delayed(
                        getattr(gates, gate_n + "d"), d["name"], mpo=d["mpo"]
                    )(c, *d["index"], split=d["split"])
                else:
                    self.apply_general_gate_delayed(
                        d["gatef"].adjoint(), d["name"], mpo=d["mpo"]
                    )(c, *d["index"], split=d["split"])
            else:
                gate_name = getattr(
                    d["gatef"],
                    "n",
                    getattr(d["gatef"], "__name__", str(d.get("gatef", ""))),
                )
                if isinstance(gate_name, str) and gate_name.endswith("_gate"):
                    gate_name = gate_name[:-5]

                if gate_name in ["diagonal", "rzm", "cmz", "mpo"]:
                    params = {k: v for k, v in d.get("parameters", {}).items()}
                    if gate_name == "diagonal":
                        params["diag"] = backend.conj(params["diag"])
                    elif gate_name == "rzm":
                        params["theta"] = -params["theta"]
                    elif gate_name == "mpo":
                        params["mpo"] = params["mpo"].adjoint()
                    getattr(c, gate_name)(*d["index"], **params)
                elif gate_name in ["r", "cr"]:
                    params = {k: v for k, v in d["parameters"].items()}
                    if "theta" in params:
                        params["theta"] = -params.get("theta", 0.0)
                    self.apply_general_variable_gate_delayed(
                        d["gatef"], d["name"], mpo=d["mpo"]
                    )(c, *d["index"], **params, split=d["split"])
                elif gate_name in ["u", "cu"]:
                    params = {k: v for k, v in d["parameters"].items()}
                    # deepcopy fail with tf+jit
                    params["lbd"] = -d["parameters"].get("phi", 0) + np.pi
                    params["phi"] = -d["parameters"].get("lbd", 0) + np.pi
                    self.apply_general_variable_gate_delayed(
                        d["gatef"], d["name"], mpo=d["mpo"]
                    )(c, *d["index"], **params, split=d["split"])
                elif gate_name in self.vgates and gate_name not in [
                    "any",
                    "exp",
                    "exp1",
                ]:
                    params = {k: v for k, v in d["parameters"].items()}
                    df = 0.0
                    if gate_name == "iswap":
                        df = 1.0
                    params["theta"] = -params.get("theta", df)
                    self.apply_general_variable_gate_delayed(
                        d["gatef"], d["name"], mpo=d["mpo"]
                    )(c, *d["index"], **params, split=d["split"])
                else:
                    self.apply_general_variable_gate_delayed(
                        d["gatef"].adjoint(), d["name"], mpo=d["mpo"]
                    )(c, *d["index"], **d["parameters"], split=d["split"])

        return c

    def append_from_qir(
        self, qir: List[Dict[str, Any]], allow_channel: bool = False
    ) -> None:
        """
        Apply the circuit in form of quantum intermediate representation after the current circuit.

        :Example:

        >>> c = tc.Circuit(3)
        >>> c.H(0)
        >>> c.to_qir()
        [{'gatef': h, 'gate': Gate(...), 'index': (0,), 'name': 'h', 'split': None, 'mpo': False}]
        >>> c2 = tc.Circuit(3)
        >>> c2.CNOT(0, 1)
        >>> c2.to_qir()
        [{'gatef': cnot, 'gate': Gate(...), 'index': (0, 1), 'name': 'cnot', 'split': None, 'mpo': False}]
        >>> c.append_from_qir(c2.to_qir())
        >>> c.to_qir()
        [{'gatef': h, 'gate': Gate(...), 'index': (0,), 'name': 'h', 'split': None, 'mpo': False},
         {'gatef': cnot, 'gate': Gate(...), 'index': (0, 1), 'name': 'cnot', 'split': None, 'mpo': False}]

        :param qir: The quantum intermediate representation, i.e. the gates and
            optionally the instructions in time order, as given by :py:meth:`to_qir`.
            Each instruction is placed after the gates preceding it.
        :type qir: List[Dict[str, Any]]
        :param allow_channel: whether to allow channel in the qir, defaults to False
        :type allow_channel: bool, optional
        """
        for d in qir:
            if d.get("instruction", False):
                self._add_instruction(d)
            else:
                self._apply_qir(self, [d], allow_channel=allow_channel)

    def initial_mapping(
        self,
        logical_physical_mapping: Dict[int, int],
        n: Optional[int] = None,
        circuit_params: Optional[Dict[str, Any]] = None,
    ) -> "AbstractCircuit":
        """
        generate a new circuit with the qubit mapping given by ``logical_physical_mapping``

        Only ``Circuit`` carries dense state-vector inputs over to the new layout. Other circuit
        types, such as ``DMCircuit``, start from their default initial state unless
        ``circuit_params`` supplies one; a custom density matrix is not preserved.

        :param logical_physical_mapping: how to map logical qubits to the physical qubits on the new circuit
        :type logical_physical_mapping: Dict[int, int]
        :param n: number of qubit of the new circuit, can be different from the original one, defaults to None
        :type n: Optional[int], optional
        :param circuit_params: keyword arguments forwarded to the new circuit constructor;
            if ``nqubits`` is not present it is inferred from ``n`` or the original circuit,
            defaults to None
        :type circuit_params: Optional[Dict[str, Any]], optional
        :return: A new circuit of the same type with both ``_qir`` and ``_extra_qir``
            instructions remapped onto the new qubit layout.
        :rtype: AbstractCircuit
        """
        if circuit_params is None:
            circuit_params = {}
        if self._leakage:
            circuit_params = {"leakage": True, **circuit_params}
        if "nqubits" not in circuit_params:
            if n is not None:
                circuit_params["nqubits"] = n
            else:
                circuit_params["nqubits"] = self._nqubits

        c = type(self)(**circuit_params)
        c.append_from_qir(
            [
                self._remap_qubits(d, logical_physical_mapping)
                for d in self.to_qir(enable_instruction=True)
            ],
            allow_channel=True,
        )
        return c

    @staticmethod
    def _merge_extra_qir(
        qir: Sequence[Dict[str, Any]], extra_qir: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merge the gates and the instructions in time order, where an instruction at
        ``pos`` comes before gate ``pos``, and those at the same ``pos`` keep their order.
        """
        nqir: List[Dict[str, Any]] = []
        inds: Dict[Union[int, float], List[Dict[str, Any]]] = {}
        for d in extra_qir:
            inds.setdefault(d.get("pos", len(qir)), []).append(d)
        for i, q in enumerate(qir):
            nqir += inds.get(i, [])
            nqir.append(q)
        for k in sorted(inds):
            if k >= len(qir):
                nqir += inds[k]
        return nqir

    @staticmethod
    def _is_measurement(d: Dict[str, Any]) -> bool:
        return bool(d.get("instruction", False)) and str(d.get("name", "")).upper() in [
            "MEASURE",
            "M",
            "MZ",
            "MR",
        ]

    @classmethod
    def _is_record_instruction(cls, d: Dict[str, Any]) -> bool:
        return str(d.get("name", "")).lower() in cls.record_instructions

    @classmethod
    def _measurement_records(cls, qir: Sequence[Dict[str, Any]]) -> List[int]:
        """
        The classical bit of each measurement in ``qir`` in order, i.e. its
        ``record_index``, defaulting to the next free bit as in :py:meth:`_add_instruction`.
        """
        records: List[int] = []
        counter = 0
        for d in qir:
            if cls._is_measurement(d):
                records.append(d.get("record_index", counter))
                counter = max(counter, records[-1] + 1)
        return records

    @classmethod
    def _remap_qubits(cls, d: Dict[str, Any], mapping: Any) -> Dict[str, Any]:
        """
        Copy a gate or an instruction onto the qubits given by ``mapping[q]``,
        where an instruction without qubits, e.g. a detector or tick, is kept.
        """
        if cls._is_record_instruction(d) or "index" not in d:
            return dict(d)
        return dict(d, index=[mapping[i] for i in d["index"]])

    @staticmethod
    def _undrawn(qir: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Copy the qir without the outcomes drawn for the channels, whose probabilities
        depend on the state.
        """
        return [
            {k: v for k, v in d.items() if k != "gatef" or not d.get("is_channel")}
            for d in qir
        ]

    def _shift_records(self, qir: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Copy the qir of another circuit to follow this circuit: its measurements are
        recorded after the classical bits of this circuit, and the non-negative,
        i.e. absolute, measurement indices of its detectors and observables count
        the measurements of this circuit first.
        """
        record_offset = getattr(self, "_measure_counter", 0)
        measure_offset = len(self._measurement_records(self._extra_qir))
        records = iter(self._measurement_records(qir))
        shifted = []
        for d in qir:
            if self._is_measurement(d):
                d = dict(d, record_index=next(records) + record_offset)
            elif self._is_record_instruction(d):
                d = dict(
                    d, index=[i + measure_offset if i >= 0 else i for i in d["index"]]
                )
            shifted.append(d)
        return shifted

    def _add_instruction(self, d: Dict[str, Any]) -> None:
        """
        Add a copy of a single instruction, e.g. measure, reset or barrier, after all
        the current gates, i.e. its ``pos`` is the current number of gates. A
        measurement keeps its ``record_index``, defaulting to the next free classical
        bit, and later measurements are recorded after it.
        """
        d = dict(d, pos=len(self._qir))
        if self._is_measurement(d):
            counter = getattr(self, "_measure_counter", 0)
            d.setdefault("record_index", counter)
            self._measure_counter = max(counter, d["record_index"] + 1)
        self._extra_qir.append(d)

    def get_positional_logical_mapping(self) -> Dict[int, int]:
        """
        Get positional logical mapping dict based on measure instruction.
        This function is useful when we only measure part of the qubits in the circuit,
        to process the count result from partial measurement, we must be aware of the mapping,
        i.e. for each position in the count bitstring, what is the corresponding qubits (logical)
        defined on the circuit. The position is the ``record_index`` of the measurement,
        i.e. its classical bit, which is the order of measure instructions by default.

        :return: ``positional_logical_mapping``
        :rtype: Dict[int, int]
        """
        measures = [inst for inst in self._extra_qir if inst["name"] == "measure"]
        if len(measures) == 0:
            return {i: i for i in range(self._nqubits)}
        return dict(
            sorted(
                zip(
                    self._measurement_records(measures),
                    [inst["index"][0] for inst in measures],
                )
            )
        )

    @staticmethod
    def standardize_gate(name: str) -> str:
        """
        standardize the gate name to tc common gate sets

        :param name: non-standard gate name
        :type name: str
        :return: the standard gate name
        :rtype: str
        """
        name = name.lower()
        for g1, g2 in gate_aliases:
            if name == g2:
                name = g1
                break
        if name not in sgates + vgates + mpogates:
            logger.warning(
                "gate name %s not in the common gate set that tc supported" % name
            )
        return name

    def gate_count(self, gate_list: Optional[Union[str, Sequence[str]]] = None) -> int:
        """
        count the gate number of the circuit

        :Example:

        >>> c = tc.Circuit(3)
        >>> c.h(0)
        >>> c.multicontrol(0, 1, 2, ctrl=[0, 1], unitary=tc.gates._x_matrix)
        >>> c.toffolli(1, 2, 0)
        >>> c.gate_count()
        3
        >>> c.gate_count(["multicontrol", "toffoli"])
        2

        :param gate_list: gate name or gate name list to be counted, defaults to None (counting all gates)
        :type gate_list: Optional[Sequence[str]], optional
        :return: the total number of all gates or gates in the ``gate_list``
        :rtype: int
        """
        if gate_list is None:
            return len(self._qir)
        else:
            if isinstance(gate_list, str):
                gate_list = [gate_list]
            gate_list = [self.standardize_gate(g) for g in gate_list]
            c = 0
            for d in self._qir:
                if d.get("is_channel", False):
                    gate_name = d.get("name", "").lower()
                else:
                    gate_name = d["gatef"].n
                if gate_name in gate_list:
                    c += 1
            return c

    def gate_count_by_condition(
        self, cond_func: Callable[[Dict[str, Any]], bool]
    ) -> int:
        """
        count the number of gates that satisfy certain condition

        :Example:

        >>> c = tc.Circuit(3)
        >>> c.x(0)
        >>> c.h(0)
        >>> c.multicontrol(0, 1, 2, ctrl=[0, 1], unitary=tc.gates._x_matrix)
        >>> c.gate_count_by_condition(lambda qir: qir["index"] == (0, ))
        2
        >>> c.gate_count_by_condition(lambda qir: qir["mpo"])
        1

        :param cond_func: the condition for counting the gate
        :type cond_func: Callable[[Dict[str, Any]], bool]
        :return: the total number of all gates which satisfy the ``condition``
        :rtype: int
        """
        count = 0
        for d in self._qir:
            if cond_func(d):
                count += 1
        return count

    def gate_summary(self) -> Dict[str, int]:
        """
        return the summary dictionary on gate type - gate count pair

        :return: the gate count dict by gate type
        :rtype: Dict[str, int]
        """
        summary: Dict[str, int] = {}
        for d in self._qir:
            summary[d["name"]] = summary.get(d["name"], 0) + 1
        return summary

    def measure_instruction(
        self,
        *index: int,
        p: Union[float, Sequence[float]] = 0.0,
        leaked: float = 1.0,
    ) -> None:
        """
        add a measurement instruction flag, no effect on numerical simulation

        :param index: the corresponding qubits
        :type index: int
        :param p: the probability to flip the recorded outcome in detector and measurement
            sampling, i.e. the readout error, the measured qubit is not affected. Two numbers
            are the probabilities to flip the outcomes 0 and 1, defaults to 0.0
        :type p: Union[float, Sequence[float]], optional
        :param leaked: the probability to record 1 for a leaked qubit in a circuit with
            ``leakage=True``, defaults to 1.0
        :type leaked: float, optional
        """
        l = len(self._qir)
        if not hasattr(self, "_measure_counter"):
            self._measure_counter = 0
        for ind in index:
            d = {
                "index": [ind],
                "name": "measure",
                "gatef": "measure",
                "instruction": True,
                "pos": l,
                "record_index": self._measure_counter,
            }
            parameters = {}
            if not _is_number(p, 0):
                parameters["p"] = p
            if not _is_number(leaked, 1):
                parameters["leaked"] = leaked
            if parameters:
                d["parameters"] = parameters
            self._measure_counter += 1
            self._extra_qir.append(d)

    def detector_instruction(
        self,
        lookback_indices: Sequence[int],
        coords: Optional[Sequence[float]] = None,
        **kws: Any,
    ) -> None:
        """
        add a detector instruction flag, no effect on numerical simulation

        :param lookback_indices: the corresponding measurement record indices
        :type lookback_indices: Sequence[int]
        """
        l = len(self._qir)
        d = {
            "index": lookback_indices,
            "name": "detector",
            "gatef": "detector",
            "instruction": True,
            "pos": l,
            "coords": coords,
        }
        d.update(kws)
        self._extra_qir.append(d)

    def sample_detector(self) -> Any:
        """
        placeholder for sample detector results
        """
        raise NotImplementedError("sample_detector is not implemented for this circuit")

    def reset_instruction(self, *index: int, leaked: float = 0.0) -> None:
        """
        add a reset instruction flag, no effect on numerical simulation

        :param index: the corresponding qubits
        :type index: int
        :param leaked: the probability that a leaked qubit remains leaked in a circuit with
            ``leakage=True``, defaults to 0.0. A nonzero value connects the qubit before and
            after the reset, which can make exact detector probabilities much more expensive.
        :type leaked: float, optional
        """
        l = len(self._qir)
        for ind in index:
            d = {
                "index": [ind],
                "name": "reset",
                "gatef": "reset",
                "instruction": True,
                "pos": l,
            }
            if not _is_number(leaked, 0):
                d["parameters"] = {"leaked": leaked}
            self._extra_qir.append(d)

    def mr_instruction(
        self, q: int, p: Union[float, Sequence[float]] = 0.0, **kws: Any
    ) -> None:
        """
        add a measure-reset instruction flag, no effect on numerical simulation, it is
        :py:meth:`measure_instruction` followed by :py:meth:`reset_instruction`, which have
        the options for leaked qubits

        :param q: the corresponding qubit
        :type q: int
        :param p: the probability to flip the recorded outcome, see :py:meth:`measure_instruction`,
            defaults to 0.0
        :type p: Union[float, Sequence[float]], optional
        """
        self.measure_instruction(q, p=p)
        self.reset_instruction(q)

    def depolarizing_instruction(
        self,
        q: int,
        px: Optional[float] = None,
        py: Optional[float] = None,
        pz: Optional[float] = None,
        **kws: Any,
    ) -> None:
        """
        add a depolarizing instruction flag, no effect on numerical simulation
        """
        l = len(self._qir)
        d = {
            "index": [q],
            "name": "depolarizing",
            "instruction": True,
            "pos": l,
        }
        if px is not None or py is not None or pz is not None:
            d["parameters"] = {"px": px, "py": py, "pz": pz}
        d.update(kws)
        self._extra_qir.append(d)

    def depolarizing2_instruction(self, q1: int, q2: int, p: float, **kws: Any) -> None:
        """
        add a 2-qubit depolarizing instruction flag, no effect on numerical simulation
        """
        l = len(self._qir)
        d = {
            "index": [q1, q2],
            "name": "depolarizing2",
            "instruction": True,
            "pos": l,
        }
        d["parameters"] = {"p": p}
        d.update(kws)
        self._extra_qir.append(d)

    def pauli_instruction(
        self,
        q: int,
        px: Optional[float] = None,
        py: Optional[float] = None,
        pz: Optional[float] = None,
        **kws: Any,
    ) -> None:
        """
        add a pauli instruction flag, no effect on numerical simulation
        """
        l = len(self._qir)
        d = {
            "index": [q],
            "name": "pauli",
            "instruction": True,
            "pos": l,
        }
        if px is not None or py is not None or pz is not None:
            d["parameters"] = {"px": px, "py": py, "pz": pz}
        d.update(kws)
        self._extra_qir.append(d)

    def pauli2_instruction(self, q1: int, q2: int, **kws: Any) -> None:
        """
        add a 2-qubit pauli instruction flag, no effect on numerical simulation
        """
        l = len(self._qir)
        d = {
            "index": [q1, q2],
            "name": "pauli2",
            "instruction": True,
            "pos": l,
        }
        d.update(kws)
        self._extra_qir.append(d)

    def barrier_instruction(self, *index: List[int]) -> None:
        """
        add a barrier instruction flag, no effect on numerical simulation

        :param index: the corresponding qubits
        :type index: List[int]
        """
        l = len(self._qir)
        d = {
            "index": index,
            "name": "barrier",
            "gatef": "barrier",
            "instruction": True,
            "pos": l,
        }
        self._extra_qir.append(d)

    @staticmethod
    def _delay_ns(duration: float, unit: str) -> float:
        """
        The duration in nanoseconds, rounded to 12 significant digits to remove the
        floating point error of the unit conversion, e.g. 40 ns converted to seconds
        by ``qiskit.transpile`` and back gives 39.99999999999999 ns otherwise.
        """
        units = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3}
        if unit not in units:
            raise ValueError(
                "Unknown delay unit %s, expected one of %s" % (unit, ", ".join(units))
            )
        return float("%.12g" % (float(duration) * units[unit]))

    def delay_instruction(self, *index: int, duration: float, unit: str = "ns") -> None:
        """
        add a delay instruction flag, i.e. each of the qubits idles for ``duration``,
        no effect on numerical simulation. On hardware, it controls the timing, e.g.
        the idle time between two gates or before a readout.

        The duration is stored in nanoseconds as ``parameters["duration"]``, one
        instruction per qubit. ``to_qiskit`` exports it as a qiskit ``Delay`` in
        ``"ns"``, and ``from_qiskit`` converts a ``Delay`` in ``"s"``, ``"ms"``,
        ``"us"``, ``"ns"`` or ``"ps"`` back, while one in ``"dt"``, the default unit
        of qiskit, or a stretch expression has no duration in nanoseconds and is
        skipped with a warning. OpenQASM 2 cannot hold the unit, so
        :py:meth:`to_openqasm` raises on delays, while ``to_json`` keeps them. Like
        the other instructions, delays are dropped by :py:meth:`inverse`.

        :Example:

        >>> c = tc.Circuit(2)
        >>> c.cz(0, 1)
        >>> c.delay_instruction(0, 1, duration=40)
        >>> c.cz(0, 1)
        >>> c.delay_instruction(0, duration=2, unit="us")  # stored as 2000.0 ns

        :param index: the corresponding qubits
        :type index: int
        :param duration: the idle time in ``unit``
        :type duration: float
        :param unit: the time unit of ``duration``, one of ``"s"``, ``"ms"``,
            ``"us"``, ``"ns"`` and ``"ps"``, defaults to ``"ns"``
        :type unit: str, optional
        """
        l = len(self._qir)
        duration = self._delay_ns(duration, unit)
        for ind in index:
            d = {
                "index": [ind],
                "name": "delay",
                "gatef": "delay",
                "instruction": True,
                "pos": l,
                "parameters": {"duration": duration},
            }
            self._extra_qir.append(d)

    def to_cirq(self, enable_instruction: bool = False) -> Any:
        """
        Translate ``tc.Circuit`` to a cirq circuit object.

        :param enable_instruction: whether also export measurement and reset instructions
        :type enable_instruction: bool, defaults to False
        :return: A cirq circuit of this circuit.
        """
        from .translation import qir2cirq

        qir = self.to_qir(enable_instruction=enable_instruction)
        return qir2cirq(qir, n=self._nqubits)

    def to_qiskit(
        self, enable_instruction: bool = False, enable_inputs: bool = False
    ) -> Any:
        """
        Translate ``tc.Circuit`` to a qiskit QuantumCircuit object.

        :param enable_instruction: whether also export the instructions, i.e.
            measurement, reset, barrier and delay
        :type enable_instruction: bool, defaults to False
        :param enable_inputs: whether also export the inputs
        :type enable_inputs: bool, defaults to False
        :return: A qiskit object of this circuit.
        """
        from .translation import qir2qiskit

        qir = self.to_qir(enable_instruction=enable_instruction)
        if enable_inputs and self.circuit_param.get("inputs") is not None:
            inputs = self.circuit_param["inputs"]
            inputs = (
                np.asarray(inputs) if is_sequence(inputs) else tensor_to_numpy(inputs)
            )
            initialization = (
                inputs.astype(np.complex128)
                .reshape([2] * self._nqubits)
                .transpose()
                .reshape(-1)
            )
        else:
            initialization = None
        return qir2qiskit(
            qir,
            n=self._nqubits,
            initialization=initialization,
        )

    def to_openqasm(self, **kws: Any) -> str:
        """
        transform circuit to openqasm via qiskit circuit,
        see https://qiskit.org/documentation/stubs/qiskit.circuit.QuantumCircuit.qasm.html
        for usage on possible options for ``kws``

        :return: circuit representation in openqasm format
        :rtype: str
        :raises ValueError: if the circuit has delays, see :py:meth:`delay_instruction`
        """
        from .translation import get_qiskit_qasm

        return get_qiskit_qasm(self.to_qiskit(enable_instruction=True), **kws)

    def to_openqasm_file(self, file: str, **kws: Any) -> None:
        """
        save the circuit to openqasm file

        :param file: the file path to save the circuit
        :type file: str
        """
        with open(file, "w") as f:
            f.write(self.to_openqasm(**kws))

    @classmethod
    def from_openqasm(
        cls,
        qasmstr: str,
        circuit_params: Optional[Dict[str, Any]] = None,
        keep_measure_order: bool = False,
    ) -> "AbstractCircuit":
        from qiskit.circuit import QuantumCircuit

        if keep_measure_order is True:
            from .translation import qiskit_from_qasm_str_ordered_measure

            qiskit_circ = qiskit_from_qasm_str_ordered_measure(qasmstr)
        else:
            qiskit_circ = QuantumCircuit.from_qasm_str(qasmstr)
        c = cls.from_qiskit(qiskit_circ, circuit_params=circuit_params)
        return c

    @classmethod
    def from_openqasm_file(
        cls,
        file: str,
        circuit_params: Optional[Dict[str, Any]] = None,
        keep_measure_order: bool = False,
    ) -> "AbstractCircuit":
        from qiskit.circuit import QuantumCircuit

        if keep_measure_order is True:
            from .translation import qiskit_from_qasm_str_ordered_measure

            with open(file) as f:
                qasmstr = f.read()
            qiskit_circ = qiskit_from_qasm_str_ordered_measure(qasmstr)
        else:
            qiskit_circ = QuantumCircuit.from_qasm_file(file)
        c = cls.from_qiskit(qiskit_circ, circuit_params=circuit_params)
        return c

    def draw(self, **kws: Any) -> Any:
        """
        Visualise the circuit.
        This method recevies the keywords as same as qiskit.circuit.QuantumCircuit.draw.
        More details can be found here: https://qiskit.org/documentation/stubs/qiskit.circuit.QuantumCircuit.draw.html.
        Interesting kws options include: ``idle_wires``(bool)

        :Example:
        >>> c = tc.Circuit(3)
        >>> c.H(1)
        >>> c.X(2)
        >>> c.CNOT(0, 1)
        >>> c.draw(output='text')
        q_0: ───────■──
             ┌───┐┌─┴─┐
        q_1: ┤ H ├┤ X ├
             ├───┤└───┘
        q_2: ┤ X ├─────
             └───┘
        """
        return self.to_qiskit(enable_instruction=True).draw(**kws)

    @classmethod
    def from_qiskit(
        cls,
        qc: Any,
        n: Optional[int] = None,
        inputs: Optional[List[float]] = None,
        circuit_params: Optional[Dict[str, Any]] = None,
        binding_params: Optional[Union[Sequence[float], Dict[Any, float]]] = None,
    ) -> "AbstractCircuit":
        """
        Import Qiskit QuantumCircuit object as a ``tc.Circuit`` object.

        :Example:

        >>> from qiskit import QuantumCircuit
        >>> qisc = QuantumCircuit(3)
        >>> qisc.h(2)
        >>> qisc.cswap(1, 2, 0)
        >>> qisc.swap(0, 1)
        >>> c = tc.Circuit.from_qiskit(qisc)

        :param qc: Qiskit Circuit object
        :type qc: QuantumCircuit in Qiskit
        :param n: The number of qubits for the circuit
        :type n: int
        :param inputs: possible input wavefunction for ``tc.Circuit``, defaults to None
        :type inputs: Optional[List[float]], optional
        :param circuit_params: kwargs given in Circuit.__init__ construction function, default to None.
        :type circuit_params: Optional[Dict[str, Any]]
        :param binding_params: (variational) parameters for the circuit.
            Could be either a sequence or dictionary depending on the type of parameters in the Qiskit circuit.
            For ``ParameterVectorElement`` use sequence. For ``Parameter`` use dictionary
        :type binding_params: Optional[Union[Sequence[float], Dict[Any, float]]]
        :return: The same circuit but as tensorcircuit object
        :rtype: Circuit
        """
        from .translation import qiskit2tc

        if n is None:
            n = qc.num_qubits

        return qiskit2tc(  # type: ignore
            qc,
            n,
            inputs,
            circuit_constructor=cls,
            circuit_params=circuit_params,
            binding_params=binding_params,
        )

    @classmethod
    def from_cirq(
        cls,
        qc: Any,
        n: Optional[int] = None,
        inputs: Optional[List[float]] = None,
        circuit_params: Optional[Dict[str, Any]] = None,
    ) -> "AbstractCircuit":
        """
        Import Cirq Circuit object as a ``tc.Circuit`` object.

        :Example:

        >>> import cirq
        >>> c = cirq.Circuit()
        >>> q = cirq.LineQubit.range(3)
        >>> c.append(cirq.H(q[0]))
        >>> c.append(cirq.CNOT(q[0], q[1]))
        >>> tc_c = tc.Circuit.from_cirq(c)

        :param qc: Cirq Circuit object
        :type qc: cirq.Circuit
        :param n: The number of qubits for the circuit
        :type n: int
        :param inputs: possible input wavefunction for ``tc.Circuit``, defaults to None
        :type inputs: Optional[List[float]], optional
        :param circuit_params: kwargs given in Circuit.__init__ construction function, default to None.
        :type circuit_params: Optional[Dict[str, Any]]
        :return: The same circuit but as tensorcircuit object
        :rtype: Circuit
        """
        from .translation import cirq2tc

        return cirq2tc(  # type: ignore
            qc,
            n,
            inputs,
            circuit_constructor=cls,
            circuit_params=circuit_params,
        )

    def vis_tex(self, **kws: Any) -> str:
        """
        Generate latex string based on quantikz latex package

        :return: Latex string that can be directly compiled via, e.g. latexit
        :rtype: str
        """
        if (not self.is_mps) and (self.inputs is not None):
            init = [""] * self._nqubits
            init[self._nqubits // 2] = r"\psi"
            okws = {"init": init}
        else:
            okws = {"init": None}  # type: ignore
        okws.update(kws)
        return qir2tex(self._qir, self._nqubits, **okws)  # type: ignore

    tex = vis_tex

    def to_json(self, file: Optional[str] = None, simplified: bool = False) -> Any:
        """
        Dump the circuit to json, including gates, noise channels, the measure /
        reset / barrier instructions in ``extra_qir`` and the circuit size.
        Custom input states are not included.

        :param file: file str to dump the json to, defaults to None, return the json str
        :type file: Optional[str], optional
        :param simplified: If True, omit the gate tensors which are not needed to
            restore the circuit, see :py:func:`tensorcircuit.translation.qir2json`,
            defaults to False
        :type simplified: bool
        :return: the json str
        :rtype: Any
        """
        from .translation import qir2json

        tcqasm = {
            "nqubits": self._nqubits,
            "dim": getattr(self, "_d", 2),
            "leakage": self._leakage,
            "qir": qir2json(self.to_qir(), simplified=simplified),
            "extra_qir": [dict(inst) for inst in self._extra_qir],
        }
        # the parameters of instructions may be tensors
        result = json.dumps(tcqasm, default=lambda t: tensor_to_numpy(t).tolist())
        if file is not None:
            with open(file, "w") as f:
                f.write(result)
        return result

    @classmethod
    def from_qsim_file(
        cls, file: str, circuit_params: Optional[Dict[str, Any]] = None
    ) -> "AbstractCircuit":
        with open(file, "r") as f:
            lines = f.readlines()
        if circuit_params is None:
            circuit_params = {}
        if "nqubits" not in circuit_params:
            circuit_params["nqubits"] = int(lines[0])

        c = cls(**circuit_params)
        c = cls._apply_qsim(c, lines)
        return c

    @staticmethod
    def _apply_qsim(c: "AbstractCircuit", qsim_str: List[str]) -> "AbstractCircuit":
        def _convert_ints_and_floats(x: str) -> Union[str, int, float]:
            try:
                return int(x)
            except ValueError:
                pass

            try:
                return float(x)
            except ValueError:
                pass

            return x.lower()

        qsim_gates = [
            tuple(map(_convert_ints_and_floats, line.strip().split(" ")))
            for line in qsim_str[1:]
            if line
        ]
        # https://github.com/quantumlib/qsim/blob/master/docs/input_format.md
        # https://github.com/jcmgray/quimb/blob/master/quimb/tensor/circuit.py#L241
        for gate in qsim_gates:
            if gate[1] == "h":
                getattr(c, "H")(gate[2])
            elif gate[1] == "x":
                getattr(c, "X")(gate[2])
            elif gate[1] == "y":
                getattr(c, "Y")(gate[2])
            elif gate[1] == "z":
                getattr(c, "Z")(gate[2])
            elif gate[1] == "s":
                getattr(c, "PHASE")(gate[2], theta=np.pi / 2)
            elif gate[1] == "t":
                getattr(c, "PHASE")(gate[2], theta=np.pi / 4)
            elif gate[1] == "x_1_2":
                getattr(c, "RX")(gate[2], theta=np.pi / 2)
            elif gate[1] == "y_1_2":
                getattr(c, "RY")(gate[2], theta=np.pi / 2)
            elif gate[1] == "z_1_2":
                getattr(c, "RZ")(gate[2], theta=np.pi / 2)
            elif gate[1] == "w_1_2":
                getattr(c, "U")(gate[2], theta=np.pi / 2, phi=-np.pi / 4, lbd=np.pi / 4)
            elif gate[1] == "hz_1_2":
                getattr(c, "WROOT")(gate[2])
            elif gate[1] == "cnot":
                getattr(c, "CNOT")(gate[2], gate[3])
            elif gate[1] == "cx":
                getattr(c, "CX")(gate[2], gate[3])
            elif gate[1] == "cy":
                getattr(c, "CY")(gate[2], gate[3])
            elif gate[1] == "cz":
                getattr(c, "CZ")(gate[2], gate[3])
            elif gate[1] == "is" or gate[1] == "iswap":
                getattr(c, "ISWAP")(gate[2], gate[3])
            elif gate[1] == "rx":
                getattr(c, "RX")(gate[2], theta=gate[3])
            elif gate[1] == "ry":
                getattr(c, "RY")(gate[2], theta=gate[3])
            elif gate[1] == "rz":
                getattr(c, "RZ")(gate[2], theta=gate[3])
            elif gate[1] == "fs" or gate[1] == "fsim":
                i, j, theta, phi = gate[2:]
                getattr(c, "ISWAP")(i, j, theta=-theta * 2 / np.pi)  # type: ignore
                getattr(c, "CPHASE")(i, j, theta=-phi)  # type: ignore
            else:
                raise NotImplementedError
        return c

    @classmethod
    def from_json(
        cls, jsonstr: str, circuit_params: Optional[Dict[str, Any]] = None
    ) -> "AbstractCircuit":
        """
        load json str as a Circuit

        :param jsonstr: json str or the loaded object from :py:meth:`to_json`,
            or a gate list from :py:func:`tensorcircuit.translation.qir2json`
        :type jsonstr: str
        :param circuit_params: Extra circuit parameters in the format of ``__init__``,
            defaults to None
        :type circuit_params: Optional[Dict[str, Any]], optional
        :return: the restored circuit
        :rtype: AbstractCircuit
        """
        from .translation import json2qir

        if isinstance(jsonstr, str):
            jsonstr = json.loads(jsonstr)
        if isinstance(jsonstr, list):
            jsonstr = {"qir": jsonstr}  # type: ignore
        params: Dict[str, Any] = {}
        if "nqubits" in jsonstr:
            params["nqubits"] = jsonstr["nqubits"]  # type: ignore
        if jsonstr.get("leakage", False):  # type: ignore
            params["leakage"] = True
        elif jsonstr.get("dim", 2) != 2:  # type: ignore
            params["dim"] = jsonstr["dim"]  # type: ignore
        params.update(circuit_params or {})
        qir = cls._merge_extra_qir(
            json2qir(jsonstr["qir"]), jsonstr.get("extra_qir", [])  # type: ignore
        )
        if not getattr(cls, "is_dm", False):
            # a state circuit only has the channels with a drawn outcome
            qir = [d for d in qir if not d.get("is_channel", False) or "gatef" in d]
        c = cls.from_qir(qir, params, allow_channel=True)
        return c

    @classmethod
    def from_json_file(
        cls, file: str, circuit_params: Optional[Dict[str, Any]] = None
    ) -> "AbstractCircuit":
        """
        load json file and convert it to a circuit

        :param file: filename
        :type file: str
        :param circuit_params: _description_, defaults to None
        :type circuit_params: Optional[Dict[str, Any]], optional
        :return: _description_
        :rtype: AbstractCircuit
        """
        with open(file, "r") as f:
            jsonstr = json.load(f)
        return cls.from_json(jsonstr, circuit_params)

    def select_gate(self, which: Tensor, kraus: Sequence[Gate], *index: int) -> None:
        """
        Apply ``which``-th gate from ``kraus`` list, i.e. apply kraus[which]

        :param which: Tensor of shape [] and dtype int
        :type which: Tensor
        :param kraus: A list of gate in the form of ``tc.gate`` or Tensor
        :type kraus: Sequence[Gate]
        :param index: the qubit lines the gate applied on
        :type index: int
        """
        kraus = [k.tensor if isinstance(k, tn.Node) else k for k in kraus]
        kraus = [gates.array_to_tensor(k) for k in kraus]
        l = len(kraus)
        r = backend.onehot(which, l)
        r = backend.cast(r, dtype=dtypestr)
        tensor = reduce(add, [r[i] * kraus[i] for i in range(l)])
        self.any(*index, unitary=tensor)  # type: ignore

    conditional_gate = select_gate

    def cond_measurement(self, index: int) -> Tensor:
        """
        Measurement on z basis at ``index`` qubit based on quantum amplitude
        (not post-selection). The highlight is that this method can return the
        measured result as a int Tensor and thus maintained a jittable pipeline.

        :Example:

        >>> c = tc.Circuit(2)
        >>> c.H(0)
        >>> r = c.cond_measurement(0)
        >>> c.conditional_gate(r, [tc.gates.i(), tc.gates.x()], 1)
        >>> c.expectation([tc.gates.z(), [0]]), c.expectation([tc.gates.z(), [1]])
        # two possible outputs: (1, 1) or (-1, -1)

        .. note::

            In terms of ``DMCircuit``, this method returns nothing and the density
            matrix after this method is kept in mixed state without knowing the
            measurement results

        :param index: the qubit for the z-basis measurement
        :type index: int
        :return: 0 or 1 for z measurement on up and down freedom
        :rtype: Tensor
        """
        return self.general_kraus(  # type: ignore
            [np.array([[1.0, 0], [0, 0]]), np.array([[0, 0], [0, 1]])],
            index,
            name="measure",
        )

    cond_measure = cond_measurement

    def prepend(self, c: "AbstractCircuit") -> "AbstractCircuit":
        """
        Prepend circuit ``c`` in place, preserving noise channels. In a state circuit those
        of this circuit are drawn again, as they act on another state.
        The measurements of this circuit are recorded after the classical bits of ``c``,
        and its detectors keep referring to its own measurements.

        :param c: The other circuit to be prepended
        :type c: BaseCircuit
        :return: The composed circuit
        :rtype: BaseCircuit
        """
        newc = self.from_qir(
            c.to_qir(enable_instruction=True)
            + self._undrawn(c._shift_records(self.to_qir(enable_instruction=True))),
            self.circuit_param,
            allow_channel=True,
        )
        self.__dict__.update(newc.__dict__)
        return self

    def append(
        self, c: "AbstractCircuit", indices: Optional[List[int]] = None
    ) -> "AbstractCircuit":
        """
        Append circuit ``c`` after this circuit in place.

        Noise channels are preserved, in a state circuit those of ``c`` are drawn
        again, as they act on another state. The measurements
        of ``c`` are recorded after the classical bits of this circuit, and its
        detectors keep referring to its own measurements.

        :example:

        >>> c1 = tc.Circuit(2)
        >>> c1.H(0)
        >>> c1.H(1)
        >>> c2 = tc.Circuit(2)
        >>> c2.cnot(0, 1)
        >>> c1.append(c2)
        <tensorcircuit.circuit.Circuit object at 0x7f8402968970>
        >>> c1.draw()
            ┌───┐
        q_0:┤ H ├──■──
            ├───┤┌─┴─┐
        q_1:┤ H ├┤ X ├
            └───┘└───┘

        :param c: The other circuit to be appended
        :type c: BaseCircuit
        :param indices: the qubit indices to which ``c`` is appended on.
            Defaults to None, which means plain concatenation.
        :type indices: Optional[List[int]], optional
        :return: This circuit after it has been updated in place with ``c``.
        :rtype: BaseCircuit
        """
        later = self._shift_records(c.to_qir(enable_instruction=True))
        if indices is not None:
            later = [self._remap_qubits(d, indices) for d in later]
        newc = self.from_qir(
            self.to_qir(enable_instruction=True) + self._undrawn(later),
            self.circuit_param,
            allow_channel=True,
        )
        self.__dict__.update(newc.__dict__)
        return self

    def copy(self) -> "AbstractCircuit":
        """
        Copy the circuit with its instructions and noise channels, whose drawn
        outcomes are kept in a state circuit.
        """
        return self.from_qir(
            self.to_qir(enable_instruction=True),
            self.circuit_param,
            allow_channel=True,
        )

    def expectation(
        self,
        *ops: Tuple[tn.Node, List[int]],
        reuse: bool = True,
        noise_conf: Optional[Any] = None,
        nmc: int = 1000,
        status: Optional[Tensor] = None,
        **kws: Any,
    ) -> Tensor:
        raise NotImplementedError

    def expectation_ps(
        self,
        x: Optional[Sequence[int]] = None,
        y: Optional[Sequence[int]] = None,
        z: Optional[Sequence[int]] = None,
        ps: Optional[Sequence[int]] = None,
        reuse: bool = True,
        noise_conf: Optional[Any] = None,
        nmc: int = 1000,
        status: Optional[Tensor] = None,
        **kws: Any,
    ) -> Tensor:
        """
        Shortcut for Pauli string expectation.
        x, y, z list are for X, Y, Z positions

        :Example:

        >>> c = tc.Circuit(2)
        >>> c.X(0)
        >>> c.H(1)
        >>> c.expectation_ps(x=[1], z=[0])
        array(-0.99999994+0.j, dtype=complex64)

        >>> c = tc.Circuit(2)
        >>> c.cnot(0, 1)
        >>> c.rx(0, theta=0.4)
        >>> c.rx(1, theta=0.8)
        >>> c.h(0)
        >>> c.h(1)
        >>> error1 = tc.channels.generaldepolarizingchannel(0.1, 1)
        >>> error2 = tc.channels.generaldepolarizingchannel(0.06, 2)
        >>> noise_conf = NoiseConf()
        >>> noise_conf.add_noise("rx", error1)
        >>> noise_conf.add_noise("cnot", [error2], [[0, 1]])
        >>> c.expectation_ps(x=[0], noise_conf=noise_conf, nmc=10000)
        (0.46274087-3.764033e-09j)

        :param x: sites to apply X gate, defaults to None
        :type x: Optional[Sequence[int]], optional
        :param y: sites to apply Y gate, defaults to None
        :type y: Optional[Sequence[int]], optional
        :param z: sites to apply Z gate, defaults to None
        :type z: Optional[Sequence[int]], optional
        :param ps: or one can apply a ps structures instead of ``x``, ``y``, ``z``,
            e.g. [0, 1, 3, 0, 2, 2] for X_1Z_2Y_4Y_5
            defaults to None, ``ps`` can overwrite ``x``, ``y`` and ``z``
        :type ps: Optional[Sequence[int]], optional
        :param reuse: whether to cache and reuse the wavefunction, defaults to True
        :type reuse: bool, optional
        :param noise_conf: Noise Configuration, defaults to None
        :type noise_conf: Optional[NoiseConf], optional
        :param nmc: repetition time for Monte Carlo sampling for noisfy calculation, defaults to 1000
        :type nmc: int, optional
        :param status: external randomness given by tensor uniformly from [0, 1], defaults to None,
            used for noisfy circuit sampling
        :type status: Optional[Tensor], optional
        :return: Expectation value
        :rtype: Tensor
        """
        obs = []
        if ps is not None:
            from .quantum import ps2xyz

            d = ps2xyz(ps)  # type: ignore
            x = d.get("x", None)
            y = d.get("y", None)
            z = d.get("z", None)

        if x is not None:
            for i in x:
                obs.append([gates.x(), [i]])  # type: ignore
        if y is not None:
            for i in y:
                obs.append([gates.y(), [i]])  # type: ignore
        if z is not None:
            for i in z:
                obs.append([gates.z(), [i]])  # type: ignore
        return self.expectation(
            *obs, reuse=reuse, noise_conf=noise_conf, nmc=nmc, status=status, **kws  # type: ignore
        )
