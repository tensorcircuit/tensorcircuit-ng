"""
quantum error mitigation functionalities
"""

from typing import Any, List, Union, Optional, Dict, Tuple, Callable, Sequence
import functools
from functools import partial
import collections
import operator
from random import choice
import logging

logger = logging.getLogger(__name__)

import numpy as np

try:
    from mitiq import zne, ddd
    from mitiq.zne.scaling import fold_gates_at_random

    zne_option = zne
    dd_option = ddd
except ModuleNotFoundError:
    logger.warning("mitiq is not installed, please ``pip install mitiq`` first")
    zne_option = None
    dd_option = None

from ... import backend, gates
from ...compiler import simple_compiler
from ...compiler.simple_compiler import _check_noiseless

Gate = gates.Gate


def apply_zne(
    circuit: Any,
    executor: Callable[[Union[Any, Sequence[Any]]], Any],
    factory: Optional[Any],
    scale_noise: Optional[Callable[[Any, float], Any]] = None,
    num_to_average: int = 1,
    **kws: Any,
) -> Any:
    """
    Apply zero-noise extrapolation (ZNE) and return the mitigated results.

    Reconstructed circuits retain the input circuit's type and initial state.
    The folded gates, e.g. ``G G^{-1} G``, are cancelled by a compiler that
    cancels inverse pairs, e.g. qiskit's, before running on hardware, unless a
    barrier separates them.

    :param circuit: The aim circuit.
    :type circuit: Any
    :param executor: A executor that executes a single circuit or a batch of circuits and return results.
    :type executor: Callable[[Union[Any, Sequence[Any]]], Any]
    :param factory: Determines the extropolation method.
    :type factory: Optional[Factory]
    :param scale_noise: The scaling function for the aim circuit, defaults to fold_gates_at_random
    :type scale_noise: Callable[[Any, float], Any], optional
    :param num_to_average: Number of times expectation values are computed by
            the executor, average each point, defaults to 1.
    :type num_to_average: int, optional
    :return: Mitigated average value by ZNE.
    :rtype: float
    """
    _check_noiseless(circuit)
    if scale_noise is None:
        scale_noise = fold_gates_at_random

    circuit_type = type(circuit)
    circuit_params = circuit.circuit_param.copy()

    def executortc(c):  # type: ignore
        c = circuit_type.from_qiskit(
            c, c.num_qubits, circuit_params=circuit_params.copy()
        )
        return executor(c)

    circuit = circuit.to_qiskit(enable_instruction=True)
    result = zne.execute_with_zne(
        circuit=circuit,
        executor=executortc,
        factory=factory,
        scale_noise=scale_noise,
        num_to_average=num_to_average,
        **kws,
    )
    return result


def prune_ddcircuit(c: Any, qlist: List[int]) -> Any:
    """
    Discard DD sequence on idle qubits and Discard identity gate
    (no identity/idle gate on device now) filled in DD sequence.

    :param c: circuit
    :type c: Any
    :param qlist: qubit list to apply DD sequence
    :type qlist: list
    :return: new circuit
    :rtype: Any
    """
    _check_noiseless(c)
    kept = []
    for d in c.to_qir(enable_instruction=True):
        if d.get("instruction", False):
            kept.append(d)
        elif d["index"][0] in qlist:
            if_iden = np.sum(abs(np.array([[1, 0], [0, 1]]) - d["gate"].get_tensor()))
            if if_iden > 1e-4:
                kept.append(d)
    return type(c).from_qir(kept, c.circuit_param)


def used_qubits(c: Any) -> List[int]:
    """
    Create a qubit list that includes all qubits having gate manipulation.

    :param c: a circuit
    :type c: Any
    :return: qubit list
    :rtype: List
    """
    qir = c.to_qir()
    qlist = []
    for d in qir:
        for i in range(len(d["index"])):
            if d["index"][i] not in qlist:
                qlist.append(d["index"][i])
    return qlist


def add_dd(c: Any, rule: Callable[[int], Any]) -> Any:
    """
    Add DD sequence to A circuit

    :param c: circuit
    :type c: Any
    :param rule: The rule to conduct the DD sequence
    :type rule:  Callable[[int], Any]
    :return: new circuit
    :rtype: Any
    """
    _check_noiseless(c)
    nqubit = c.circuit_param["nqubits"]
    input_circuit = c.to_qiskit()
    circuit_dd = dd_option.insert_ddd_sequences(input_circuit, rule=rule)
    circuit_dd = type(c).from_qiskit(
        circuit_dd, nqubit, circuit_params=c.circuit_param.copy()
    )
    return circuit_dd


def apply_dd(
    circuit: Any,
    executor: Callable[[Any], Any],
    rule: Union[Callable[[int], Any], List[str]],
    rule_args: Optional[Dict[str, Any]] = None,
    num_trials: int = 1,
    full_output: bool = False,
    ignore_idle_qubit: bool = True,
    fulldd: bool = False,
    iscount: bool = False,
) -> Union[
    float, Tuple[float, List[Any]], Dict[str, float], Tuple[Dict[str, float], List[Any]]
]:
    """
    Apply dynamic decoupling (DD) and return the mitigated results.

    Reconstructed circuits retain the input circuit's type and initial state.

    :param circuit: The aim circuit.
    :type circuit: Any
    :param executor: A executor that executes a circuit and return results.
    :type executor: Callable[[Any], Any]
    :param rule: The rule to construct DD sequence, can use default rule "dd_option.rules.xx"
    or custom rule "['X','X']"
    :type rule: Union[Callable[[int], Any], List[str]]
    :param rule_args:An optional dictionary of keyword arguments for ``rule``, defaults to {}.
    :type rule_args: Dict[str, Any], optional
    :param num_trials: The number of independent experiments to average over, defaults to 1
    :type num_trials: int, optional
    :param full_output: If ``False`` only the mitigated expectation value is
        returned. If ``True`` a dictionary containing all DD data is
        returned too, defaults to False
    :type full_output: bool, optional
    :param ignore_idle_qubit: ignore the DD sequences that added to unused qubits, defaults to True
    :type ignore_idle_qubit: bool, optional
    :param fulldd: dd sequence full fill the idle circuits, defaults to False
    :type fulldd: bool, optional
    :param iscount: whether the output is bit string, defaults to False
    :type iscount: bool, optional
    :return: mitigated expectation value or mitigated expectation value and DD circuit information
    :rtype: Union[float, Tuple[float, Dict[str, Any]]]
    """
    if rule_args is None:
        rule_args = {}

    def dd_rule(slack_length: int, spacing: int = -1) -> Any:
        """
        Set DD rule.

        :param slack_length: Length of idle window to fill. Automatically calculated for a circuit.
        :type slack_length: int
        :param spacing: How many identity spacing gates to apply between dynamical
              decoupling gates, defaults to -1
        :type spacing: int, optional
        """
        dd_sequence = dd_option.rules.general_rule(
            slack_length=slack_length,
            spacing=spacing,
            gates=gates,
        )
        return dd_sequence

    if isinstance(rule, list):
        import cirq

        gates = []
        for i in rule:
            gates.append(getattr(cirq, i))
        rule = dd_rule

    if ignore_idle_qubit is True:
        qlist = used_qubits(circuit)
    else:
        qlist = list(range(circuit.circuit_param["nqubits"]))

    rule_partial = partial(
        rule, **rule_args
    )  # rule_args influence the finall DD sequence
    c2 = circuit
    c3 = add_dd(c2, rule_partial)
    c3 = prune_ddcircuit(c3, qlist)
    if fulldd is True:
        while c2.to_openqasm() != c3.to_openqasm():
            c2 = c3
            c3 = add_dd(c2, rule_partial)
            c3 = prune_ddcircuit(c3, qlist)

    exp = []
    for i in range(num_trials):  # type: ignore
        exp.append(executor(c3))

    if iscount is True:
        sumcount = dict(
            functools.reduce(operator.add, map(collections.Counter, exp))  # type: ignore
        )  # type: ignore
        result = {k: sumcount[k] / num_trials for k in sumcount.keys()}
    else:
        result = np.mean(exp)  # type: ignore

    if full_output is True:
        result = [result, c3]  # type: ignore

    return result  # type: ignore


def rc_candidates(gate: Gate) -> List[Any]:
    if isinstance(gate, gates.Gate):
        gate = gate.tensor
    matrix = backend.numpy(backend.reshapem(gate))
    paulis = [g.tensor for g in gates.pauli_gates]
    products = np.stack([np.kron(p, q) for p in paulis for q in paulis])
    left = products @ matrix
    right = matrix @ products
    matches = np.all(
        np.isclose(left[:, None], right[None, :], rtol=0, atol=1e-7), axis=(-2, -1)
    ) | np.all(
        np.isclose(left[:, None], -right[None, :], rtol=0, atol=1e-7), axis=(-2, -1)
    )
    return [
        (
            int(right_index // 4),
            int(right_index % 4),
            int(left_index // 4),
            int(left_index % 4),
        )
        for right_index, left_index in np.argwhere(matches.T)
    ]


def _apply_gate(c: Any, i: int, j: int) -> Any:
    if i == 0:
        c.i(j)
    elif i == 1:
        c.x(j)
    elif i == 2:
        c.y(j)
    elif i == 3:
        c.z(j)
    return c


_RC_CACHE_MAXSIZE = 1_000_000
candidate_dict: collections.OrderedDict[Tuple[str, bytes], List[Any]] = (
    collections.OrderedDict()
)


def rc_circuit(c: Any, rng: Optional[np.random.Generator] = None) -> Any:
    """
    Apply Pauli twirling to the two-qubit gates of a circuit, keeping the
    measurement and reset instructions in place.

    Cached candidates are reused only for an identical gate matrix and dtype.
    The cache retains at most 1,000,000 matrices, evicting the least recently
    used entry when full. Candidate selection is an eager compilation step
    on concrete gate matrices.

    :param c: Input circuit.
    :param rng: The random generator choosing the twirls, defaults to None,
        i.e. the unseeded ``random.choice``
    :type rng: Optional[np.random.Generator], optional
    :return: Randomized circuit.
    """
    _check_noiseless(c)
    cnew = type(c)(**c.circuit_param)
    for d in c.to_qir(enable_instruction=True):
        if d.get("instruction", False):
            cnew._add_instruction(d)
        elif len(d["index"]) == 2:
            matrix = backend.numpy(backend.reshapem(d["gate"].tensor))
            key = (matrix.dtype.str, matrix.tobytes())
            rc_cand = candidate_dict.get(key)
            if rc_cand is None:
                rc_cand = rc_candidates(d["gate"])
                candidate_dict[key] = rc_cand
                if len(candidate_dict) > _RC_CACHE_MAXSIZE:
                    candidate_dict.popitem(last=False)
            else:
                candidate_dict.move_to_end(key)
            if rng is None:
                rc_list = choice(rc_cand)
            else:
                rc_list = rc_cand[rng.integers(len(rc_cand))]

            cnew = _apply_gate(cnew, rc_list[0], d["index"][0])
            cnew = _apply_gate(cnew, rc_list[1], d["index"][1])
            if "parameters" not in d:
                cnew.apply_general_gate_delayed(d["gatef"], d["name"])(
                    cnew, *d["index"]
                )
            else:
                cnew.apply_general_variable_gate_delayed(d["gatef"], d["name"])(
                    cnew, *d["index"], **d["parameters"]
                )
            cnew = _apply_gate(cnew, rc_list[2], d["index"][0])
            cnew = _apply_gate(cnew, rc_list[3], d["index"][1])
        else:
            if "parameters" not in d:
                cnew.apply_general_gate_delayed(d["gatef"], d["name"])(
                    cnew, *d["index"]
                )
            else:
                cnew.apply_general_variable_gate_delayed(d["gatef"], d["name"])(
                    cnew, *d["index"], **d["parameters"]
                )
    return cnew


def apply_rc(
    circuit: Any,
    executor: Callable[[Any], Any],
    num_to_average: int = 1,
    simplify: bool = True,
    iscount: bool = False,
    **kws: Any,
) -> Tuple[float, List[Any]]:
    """
    Apply Randomized Compiling or Pauli twirling on two-qubit gates.

    :param circuit: Input circuit
    :type circuit: Any
    :param executor: A executor that executes a circuit and return results.
    :type executor: Callable[[Any], Any]
    :param num_to_average: Number of circuits for RC, defaults to 1
    :type num_to_average: int, optional
    :param simplify: Whether simplify the circuits by merging single qubit gates,
        only for measurement and reset instructions at the end, defaults to True
    :type simplify: bool, optional
    :param iscount: whether the output is bit string, defaults to False
    :type iscount: bool, optional
    :return: Mitigated results by RC
    :rtype: float
    """
    exp = []
    circuit_list = []
    for _ in range(num_to_average):
        circuit1 = rc_circuit(circuit)

        if simplify is True:
            circuit1 = prune_ddcircuit(
                circuit1, qlist=list(range(circuit1.circuit_param["nqubits"]))
            )
            ngates = len(circuit1._qir)
            if any(d.get("pos", ngates) < ngates for d in circuit1._extra_qir):
                raise ValueError(
                    "`simplify` only supports measurement and reset instructions "
                    "at the end of the circuit"
                )
            merged = simple_compiler.merge(circuit1)
            merged.append_from_qir(circuit1._extra_qir)
            circuit1 = merged

        exp.append(executor(circuit1))
        circuit_list.append(circuit1)

    if iscount is True:
        sumcount = dict(
            functools.reduce(operator.add, map(collections.Counter, exp))  # type: ignore
        )  # type: ignore
        result = {k: sumcount[k] / num_to_average for k in sumcount.keys()}
    else:
        result = np.mean(exp)  # type: ignore

    return result, circuit_list  # type: ignore


# TODO(yuqinchen) add executor with batch ability
