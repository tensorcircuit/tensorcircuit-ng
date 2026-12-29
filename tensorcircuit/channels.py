"""
Some common noise quantum channels.
"""

import sys
from typing import Any, Sequence, Union, Optional, Dict
from functools import partial, reduce
import numpy as np
import tensornetwork as tn


from . import cons
from . import interfaces
from .cons import backend, dtypestr
from . import gates
from .gates import array_to_tensor

thismodule = sys.modules[__name__]

Gate = gates.Gate
Tensor = Any
Matrix = Any


class KrausList(list):  # type: ignore
    def __init__(self, iterable, name, is_unitary):  # type: ignore
        super().__init__(iterable)
        self.name = name
        self.is_unitary = is_unitary


def _sqrt(a: Tensor) -> Tensor:
    r"""
    Return the square root of Tensor with default global dtype

    .. math::
        \sqrt{a}

    :param a: Tensor
    :type a: Tensor
    :return: Square root of Tensor
    :rtype: Tensor
    """
    a = backend.convert_to_tensor(a)
    a = backend.cast(a, cons.rdtypestr)
    return backend.cast(backend.sqrt(a), dtype=cons.dtypestr)


def _safe_sqrt(perfect_square: int) -> int:
    square_root = int(np.sqrt(perfect_square) + 1e-9)
    if square_root**2 != perfect_square:
        raise ValueError("The input must be a square number.")
    return square_root


def depolarizingchannel(px: float, py: float, pz: float) -> Sequence[Gate]:
    r"""
    Return a Depolarizing Channel

    .. math::
        \sqrt{1-p_x-p_y-p_z}
        \begin{bmatrix}
            1 & 0\\
            0 & 1\\
        \end{bmatrix}\qquad
        \sqrt{p_x}
        \begin{bmatrix}
            0 & 1\\
            1 & 0\\
        \end{bmatrix}\qquad
        \sqrt{p_y}
        \begin{bmatrix}
            0 & -1j\\
            1j & 0\\
        \end{bmatrix}\qquad
        \sqrt{p_z}
        \begin{bmatrix}
            1 & 0\\
            0 & -1\\
        \end{bmatrix}

    :Example:

    >>> cs = depolarizingchannel(0.1, 0.15, 0.2)
    >>> tc.channels.single_qubit_kraus_identity_check(cs)

    :param px: :math:`p_x`
    :type px: float
    :param py: :math:`p_y`
    :type py: float
    :param pz: :math:`p_z`
    :type pz: float
    :return: Sequences of Gates
    :rtype: Sequence[Gate]
    """
    # px/py/pz may be backend tensors, so we cannot assert px+py+pz<=1 here.
    i = Gate(_sqrt(1 - px - py - pz) * gates.i().tensor)  # type: ignore
    x = Gate(_sqrt(px) * gates.x().tensor)  # type: ignore
    y = Gate(_sqrt(py) * gates.y().tensor)  # type: ignore
    z = Gate(_sqrt(pz) * gates.z().tensor)  # type: ignore
    return KrausList([i, x, y, z], name="depolarizing", is_unitary=True)


def isotropicdepolarizingchannel(p: float, num_qubits: int = 1) -> Sequence[Gate]:
    r"""
    Return an isotropic depolarizing channel.

    .. math::

        \mathcal{E}(\rho) = (1 - p)\rho + p/(4^n-1)\sum_j P_j \rho P_j

    where $n$ is the number of qubits and $P_j$ are $n$-qubit Pauli strings except $I$.
    Or alternatively

    .. math::

        \mathcal{E}(\rho) = \frac{4^n}{4^n-1}p \frac{I}{2} + (1 - \frac{4^n}{4^n-1}p) \rho

    .. note::

        The definition of ``p`` in this method is different from :func:`generaldepolarizingchannel`.

    :Example:

    >>> cs = tc.channels.isotropicdepolarizingchannel(0.30,2)
    >>> tc.channels.kraus_identity_check(cs)


    :param p: error probability, can be a tensor for jit and autodiff
    :type p: Union[float, Tensor]
    :param num_qubits: number of qubits, defaults 1
    :type num_qubits: int, optional
    :return: Sequences of Gates
    :rtype: Sequence[Gate]
    """
    real_p = p / (4**num_qubits - 1)
    return generaldepolarizingchannel(real_p, num_qubits)


def generaldepolarizingchannel(
    p: Union[float, Sequence[float]], num_qubits: int = 1
) -> Sequence[Gate]:
    r"""
    Return a depolarizing channel.
    If :math:`p` is a float number, the one qubit channel is

    .. math::

        \mathcal{E}(\rho) = (1 - 3p)\rho + p(X\rho X + Y\rho Y + Z\rho Z)

    Or alternatively

    .. math::

        \mathcal{E}(\rho) = 4p \frac{I}{2} + (1 - 4p) \rho

    .. note::

        The definition of ``p`` in this method is different from :func:`isotropicdepolarizingchannel`.


    And if :math:`p` is a sequence, the one qubit channel is

    .. math::

        \mathcal{E}(\rho) = (1 - \sum_i p_i) \rho + p_1 X\rho X + p_2 Y\rho Y + p_3 Z\rho Z

    The logic for two-qubit or more-qubit channel follows similarly.

    :Example:

    >>> cs = tc.channels.generaldepolarizingchannel([0.1,0.1,0.1],1)
    >>> tc.channels.kraus_identity_check(cs)
    >>> cs = tc.channels.generaldepolarizingchannel(0.02,2)
    >>> tc.channels.kraus_identity_check(cs)


    :param p: parameter for each Pauli channel, a scalar or a sequence of
        :math:`4^n-1` values; tensors are accepted for jit and autodiff, in which
        case the range of the values is not checked
    :type p: Union[float, Tensor, Sequence]
    :param num_qubits: number of qubits, defaults 1
    :type num_qubits: int, optional
    :return: Sequences of Gates
    :rtype: Sequence[Gate]
    """
    m = 4**num_qubits - 1
    if isinstance(p, (int, float)):
        probs = [1 - m * p] + m * [p]
    elif isinstance(p, Sequence) and all(isinstance(pi, (int, float)) for pi in p):
        if not len(p) == m:
            raise ValueError(f"Invalid probability input {p}")
        probs = [1 - sum(p)] + list(p)
    elif isinstance(p, Sequence):
        if not len(p) == m:
            raise ValueError(f"Invalid probability input {p}")
        ps = backend.stack(
            [backend.cast(backend.convert_to_tensor(pi), cons.rdtypestr) for pi in p]
        )
        probs = backend.concat([backend.reshape(1 - backend.sum(ps), [1]), ps])
    else:
        ps = backend.cast(backend.convert_to_tensor(p), cons.rdtypestr)
        if len(backend.shape_tuple(ps)) == 0:
            ones = backend.ones([m], dtype=cons.rdtypestr)
            probs = backend.concat([backend.reshape(1 - m * ps, [1]), ps * ones])
        elif backend.shape_tuple(ps) == (m,):
            probs = backend.concat([backend.reshape(1 - backend.sum(ps), [1]), ps])
        else:
            raise ValueError(f"Invalid probability input {p}")
    if isinstance(probs, list) and not np.all(np.array(probs) >= 0):
        raise ValueError(f"Invalid probability input {p}")

    # paulis = [gates.i().tensor, gates.x().tensor, gates.y().tensor, gates.z().tensor]  # type: ignore
    # vectorized implementation
    base = np.stack(
        [
            gates._i_matrix,
            gates._x_matrix,
            gates._y_matrix,
            gates._z_matrix,
        ]
    )
    current = base
    for _ in range(num_qubits - 1):
        n_prev = current.shape[1]
        b = base[:, None, :, None, :, None]
        c = current[None, :, None, :, None, :]
        res = b * c
        current = res.reshape(-1, 2 * n_prev, 2 * n_prev)

    final_shape = [-1] + [2] * (2 * num_qubits)
    tup = current.reshape(final_shape)
    tup = backend.convert_to_tensor(tup)
    tup = backend.cast(tup, dtype=cons.dtypestr)
    sqrt_probs = backend.reshape(
        _sqrt(probs), [-1] + [1] * (len(backend.shape_tuple(tup)) - 1)
    )
    weighted_paulis = sqrt_probs * tup
    Gkarus = [Gate(weighted_paulis[i]) for i in range(m + 1)]

    return KrausList(Gkarus, name="depolarizing", is_unitary=True)


def amplitudedampingchannel(gamma: float, p: float) -> Sequence[Gate]:
    r"""
    Return an amplitude damping channel.
    Notice: Amplitude damping corresponds to p = 1.

    .. math::
        \sqrt{p}
        \begin{bmatrix}
            1 & 0\\
            0 & \sqrt{1-\gamma}\\
        \end{bmatrix}\qquad
        \sqrt{p}
        \begin{bmatrix}
            0 & \sqrt{\gamma}\\
            0 & 0\\
        \end{bmatrix}\qquad
        \sqrt{1-p}
        \begin{bmatrix}
            \sqrt{1-\gamma} & 0\\
            0 & 1\\
        \end{bmatrix}\qquad
        \sqrt{1-p}
        \begin{bmatrix}
            0 & 0\\
            \sqrt{\gamma} & 0\\
        \end{bmatrix}

    :Example:

    >>> cs = amplitudedampingchannel(0.25, 0.3)
    >>> tc.channels.single_qubit_kraus_identity_check(cs)

    :param gamma: the damping parameter of amplitude (:math:`\gamma`)
    :type gamma: float
    :param p: :math:`p`
    :type p: float
    :return: An amplitude damping channel with given :math:`\gamma` and :math:`p`
    :rtype: Sequence[Gate]
    """
    # https://cirq.readthedocs.io/en/stable/docs/noise.html
    # https://github.com/quantumlib/Cirq/blob/master/cirq/ops/common_channels.py

    g00 = Gate(np.array([[1, 0], [0, 0]], dtype=cons.npdtype))
    g01 = Gate(np.array([[0, 1], [0, 0]], dtype=cons.npdtype))
    g10 = Gate(np.array([[0, 0], [1, 0]], dtype=cons.npdtype))
    g11 = Gate(np.array([[0, 0], [0, 1]], dtype=cons.npdtype))
    m0 = _sqrt(p) * (g00 + _sqrt(1 - gamma) * g11)
    m1 = _sqrt(p) * (_sqrt(gamma) * g01)
    m2 = _sqrt(1 - p) * (_sqrt(1 - gamma) * g00 + g11)
    m3 = _sqrt(1 - p) * (_sqrt(gamma) * g10)
    return KrausList([m0, m1, m2, m3], name="amplitude_damping", is_unitary=False)


def resetchannel() -> Sequence[Gate]:
    r"""
    Reset channel

    .. math::
        \begin{bmatrix}
            1 & 0\\
            0 & 0\\
        \end{bmatrix}\qquad
        \begin{bmatrix}
            0 & 1\\
            0 & 0\\
        \end{bmatrix}

    :Example:

    >>> cs = resetchannel()
    >>> tc.channels.single_qubit_kraus_identity_check(cs)

    :return: Reset channel
    :rtype: Sequence[Gate]
    """
    m0 = Gate(np.array([[1, 0], [0, 0]], dtype=cons.npdtype))
    m1 = Gate(np.array([[0, 1], [0, 0]], dtype=cons.npdtype))
    return KrausList([m0, m1], name="reset", is_unitary=False)


def phasedampingchannel(gamma: float) -> Sequence[Gate]:
    r"""
    Return a phase damping channel with given :math:`\gamma`

    .. math::
        \begin{bmatrix}
            1 & 0\\
            0 & \sqrt{1-\gamma}\\
        \end{bmatrix}\qquad
        \begin{bmatrix}
            0 & 0\\
            0 & \sqrt{\gamma}\\
        \end{bmatrix}

    :Example:

    >>> cs = phasedampingchannel(0.6)
    >>> tc.channels.single_qubit_kraus_identity_check(cs)

    :param gamma: The damping parameter of phase (:math:`\gamma`)
    :type gamma: float
    :return: A phase damping channel with given :math:`\gamma`
    :rtype: Sequence[Gate]
    """
    g00 = Gate(np.array([[1, 0], [0, 0]], dtype=cons.npdtype))
    g11 = Gate(np.array([[0, 0], [0, 1]], dtype=cons.npdtype))
    m0 = 1.0 * (g00 + _sqrt(1 - gamma) * g11)  # 1* ensure gate
    m1 = _sqrt(gamma) * g11
    return KrausList([m0, m1], name="phase_damping", is_unitary=False)


def thermalrelaxationchannel(
    t1: float,
    t2: float,
    time: float,
    method: str = "ByChoi",
    excitedstatepopulation: float = 0.0,
) -> Sequence[Gate]:
    r"""
    Return a thermal_relaxation_channel


    :Example:

    >>> cs = thermalrelaxationchannel(100,200,100,"AUTO",0.1)
    >>> tc.channels.single_qubit_kraus_identity_check(cs)

    :param t1: the T1 relaxation time.
    :type t1: float
    :param t2: the T2 dephasing time.
    :type t2: float
    :param time: gate time
    :type time: float
    :param method: method to express error (default: "ByChoi"). "ByKraus" requires :math:`T1>T2`;
        "ByChoi" works for both. "AUTO" chooses "ByKraus" when ``t1`` and ``t2`` are Python
        numbers with :math:`T1>T2` and "ByChoi" otherwise, so it is jitable when they are tensors.
    :type method: str, optional
    :param excitedstatepopulation: the population of  state :math:`|1\rangle` at equilibrium (default: 0)
    :type excitedstatepopulation: float, optional
    :return: A thermal_relaxation_channel
    :rtype: Sequence[Gate]
    """
    if method == "AUTO":
        if isinstance(t1, (int, float)) and isinstance(t2, (int, float)) and t1 > t2:
            method = "ByKraus"
        else:
            method = "ByChoi"
    t1 = backend.cast(array_to_tensor(t1), dtype=cons.dtypestr)
    t2 = backend.cast(array_to_tensor(t2), dtype=cons.dtypestr)
    time = backend.cast(array_to_tensor(time), dtype=cons.dtypestr)

    # T1 relaxation rate: :math:`|1\rangle \rightarrow \0\rangle`
    rate1 = 1.0 / t1
    p_reset = 1 - backend.exp(-time * rate1)

    # T2 dephasing rate: :math:`|+\rangle \rightarrow \-\rangle`
    rate2 = 1.0 / t2
    exp_t2 = backend.exp(-time * rate2)

    # Qubit state equilibrium probabilities
    p0 = 1 - excitedstatepopulation
    p1 = excitedstatepopulation
    p0 = backend.cast(array_to_tensor(p0), dtype=cons.dtypestr)
    p1 = backend.cast(array_to_tensor(p1), dtype=cons.dtypestr)

    if method == "ByKraus":
        # jit avaliable
        m0 = backend.convert_to_tensor(
            np.array([[1, 0], [0, 0]], dtype=cons.npdtype)
        )  # reset channel
        m1 = backend.convert_to_tensor(
            np.array([[0, 1], [0, 0]], dtype=cons.npdtype)
        )  # reset channel
        m2 = backend.convert_to_tensor(
            np.array([[0, 0], [1, 0]], dtype=cons.npdtype)
        )  # X gate + rest channel
        m3 = backend.convert_to_tensor(
            np.array([[0, 0], [0, 1]], dtype=cons.npdtype)
        )  # X gate + rest channel

        tup = [
            gates.i().tensor,  # type: ignore
            gates.z().tensor,  # type: ignore
            m0,
            m1,
            m2,
            m3,
        ]

        p_z = (
            (1 - p_reset) * (1 - backend.exp(-time * (rate2 - rate1))) / 2
        )  # must have rate2 > rate1
        p_identity = 1 - p_z - p_reset * p0 - p_reset * p1
        # factorized square roots keep gradients finite when p0 or p1 is zero
        sqrt_reset0 = _sqrt(p_reset) * _sqrt(p0)
        sqrt_reset1 = _sqrt(p_reset) * _sqrt(p1)
        sqrt_probs = [
            _sqrt(p_identity),
            _sqrt(p_z),
            sqrt_reset0,
            sqrt_reset0,
            sqrt_reset1,
            sqrt_reset1,
        ]

        Gkraus = []
        for sp, paugate in zip(sqrt_probs, tup):
            Gkraus.append(Gate(sp * paugate))
        return KrausList(Gkraus, name="thermal_relaxation", is_unitary=False)

    elif method == "ByChoi":
        # jit avaliable
        choi = (1 - p1 * p_reset) * backend.convert_to_tensor(
            np.array(
                [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                dtype=cons.npdtype,
            )
        )
        choi += (exp_t2) * backend.convert_to_tensor(
            np.array(
                [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]],
                dtype=cons.npdtype,
            )
        )
        choi += (p1 * p_reset) * backend.convert_to_tensor(
            np.array(
                [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                dtype=cons.npdtype,
            )
        )
        choi += (p0 * p_reset) * backend.convert_to_tensor(
            np.array(
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
                dtype=cons.npdtype,
            )
        )
        choi += (1 - p0 * p_reset) * backend.convert_to_tensor(
            np.array(
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]],
                dtype=cons.npdtype,
            )
        )

        nmax = 4
        if isinstance(excitedstatepopulation, (int, float)) and (
            excitedstatepopulation in (0, 1)
        ):
            nmax = 3

        listKraus = choi_to_kraus(choi, truncation_rules={"max_singular_values": nmax})
        Gatelist = [Gate(i) for i in listKraus]
        return KrausList(Gatelist, name="thermal_relaxation", is_unitary=False)

    else:
        raise ValueError(
            f"No valid method is provided for thermalrelaxationchannel: "
            f"got method={method!r}, expected one of "
            f"['ByChoi', 'ByKraus', 'AUTO']."
        )


def leakagechannel(p: float, ps: float = 0.0) -> Sequence[Gate]:
    r"""
    Return the leakage channel of a qubit in a circuit with ``leakage=True``, whose leaked
    level is :math:`\vert 2 \rangle`. The population of :math:`\vert 1 \rangle` leaks with
    probability ``p`` and the leaked population returns to :math:`\vert 1 \rangle` with
    probability ``ps``, without coherence between the leaked and the qubit levels.

    :Example:

    >>> c = tc.DMCircuit(1, leakage=True)
    >>> c.x(0)
    >>> c.leakage(0, p=0.1)

    :param p: the probability to leak from :math:`\vert 1 \rangle`
    :type p: float
    :param ps: the probability to return from the leaked level, defaults to 0.0
    :type ps: float, optional
    :return: Kraus operators of shape [3, 3]
    :rtype: Sequence[Gate]
    """
    g = [
        [Gate(m) for m in row] for row in np.eye(9, dtype=cons.npdtype).reshape([3] * 4)
    ]
    return KrausList(
        [
            g[0][0] + _sqrt(1 - p) * g[1][1],
            _sqrt(p) * g[2][1],
            _sqrt(ps) * g[1][2],
            _sqrt(1 - ps) * g[2][2],
        ],
        name="leakage",
        is_unitary=False,
    )


def leakedphasechannel(phi: float) -> Sequence[Gate]:
    r"""
    Return the phase that a qubit in :math:`\vert 1 \rangle` gets when the other qubit is
    leaked, e.g. after a CZ gate, in a circuit with ``leakage=True``. It is the identity
    when neither or both of the qubits are leaked.

    :param phi: the phase :math:`\phi`
    :type phi: float
    :return: A single unitary of shape [3, 3, 3, 3]
    :rtype: Sequence[Gate]
    """
    one_leaked = np.zeros([9], dtype=cons.npdtype)
    one_leaked[[5, 7]] = 1.0  # |12> and |21>
    phase = backend.exp(1j * backend.cast(backend.convert_to_tensor(phi), dtypestr))
    rest = backend.convert_to_tensor(1 - one_leaked)
    diagonal = rest + phase * backend.convert_to_tensor(one_leaked)
    unitary = backend.reshape(backend.diagflat(diagonal), [3] * 4)
    return KrausList([Gate(unitary)], name="leakedphase", is_unitary=True)


def pairleakagechannel(p20: float, p02: float = 0.0) -> Sequence[Gate]:
    r"""
    Return the leakage channel of two qubits in :math:`\vert 11 \rangle`, e.g. after a CZ
    gate, in a circuit with ``leakage=True``. One qubit leaks and the other one falls to
    :math:`\vert 0 \rangle`, by an exchange of :math:`\vert 11 \rangle` with
    :math:`\vert 20 \rangle` and :math:`\vert 02 \rangle`. Thus :math:`\vert 20 \rangle` and
    :math:`\vert 02 \rangle` also return to :math:`\vert 11 \rangle` with the same
    probabilities, and into each other with a smaller one if both are nonzero. There is no
    coherence between the leaked and the qubit levels after it.

    :Example:

    >>> c = tc.DMCircuit(2, leakage=True)
    >>> c.x(0)
    >>> c.x(1)
    >>> c.cz(0, 1)
    >>> c.pairleakage(0, 1, p20=0.02, p02=0.01)

    :param p20: the probability from :math:`\vert 11 \rangle` to :math:`\vert 20 \rangle`,
        i.e. that the first qubit leaks
    :type p20: float
    :param p02: the probability from :math:`\vert 11 \rangle` to :math:`\vert 02 \rangle`,
        i.e. that the second qubit leaks, defaults to 0.0
    :type p02: float, optional
    :return: Kraus operators of shape [3, 3, 3, 3]
    :rtype: Sequence[Gate]
    """
    levels = [backend.convert_to_tensor(v) for v in np.eye(9, dtype=cons.npdtype)]
    both, leaked = levels[4], _sqrt(p20) * levels[6] + _sqrt(p02) * levels[2]
    stay = _sqrt(1 - p20 - p02)
    unitary = (
        backend.convert_to_tensor(np.eye(9, dtype=cons.npdtype))
        - (1 - stay) * backend.outer_product(both, both)
        - 1j * backend.outer_product(leaked, both)
        - 1j * backend.outer_product(both, leaked)
        - backend.outer_product(leaked, leaked) / (1 + stay)
    )
    # each qubit is either leaked or not afterwards
    projectors = [np.diag([1, 1, 0]), np.diag([0, 0, 1])]
    kraus = [
        backend.convert_to_tensor(np.kron(a, b).astype(cons.npdtype)) @ unitary
        for a in projectors
        for b in projectors
    ]
    return KrausList(
        [Gate(backend.reshape(k, [3] * 4)) for k in kraus],
        name="pairleakage",
        is_unitary=False,
    )


def recorded_kraus(
    kraus: Sequence[Tensor], kind: Optional[str] = None, is_unitary: bool = False
) -> Sequence[Gate]:
    """
    The Kraus operators as given, to record a channel without the function creating it.

    :param kraus: tensors of the Kraus operators
    :type kraus: Sequence[Tensor]
    :param kind: name of the channel, defaults to None
    :type kind: Optional[str], optional
    :param is_unitary: whether each operator is proportional to a unitary, defaults to False
    :type is_unitary: bool, optional
    :return: Kraus operators
    :rtype: Sequence[Gate]
    """
    # numpy arrays if restored from json
    kraus = [array_to_tensor(k) if isinstance(k, np.ndarray) else k for k in kraus]
    return KrausList([Gate(k) for k in kraus], kind, is_unitary)


def kraus_to_qir(kraus: Sequence[Gate], index: Sequence[int]) -> Dict[str, Any]:
    """
    The qir of a channel given by its Kraus operators.

    :param kraus: Kraus operators
    :type kraus: Sequence[Gate]
    :param index: The qubits the channel acts on
    :type index: Sequence[int]
    :return: qir of the channel
    :rtype: Dict[str, Any]
    """
    tensors = [
        k.tensor if isinstance(k, tn.Node) else array_to_tensor(k) for k in kraus
    ]
    d = round(backend.sizen(tensors[0]) ** (0.5 / len(index)))
    name = getattr(kraus, "name", None) or "general_kraus"
    is_unitary = bool(getattr(kraus, "is_unitary", False))
    return {
        "index": index,
        "name": name,
        "is_channel": True,
        "channel_f": recorded_kraus,
        "channel_parameters": {
            "kraus": [backend.reshaped(k, d) for k in tensors],
            "kind": name,
            "is_unitary": is_unitary,
        },
        "channel_unitary": is_unitary,
    }


def embed_kraus(kraus: Sequence[Gate], is_unitary: bool = False) -> Sequence[Gate]:
    """
    Embed qubit operators into qubits with a leaked level. The channel acts trivially
    when any of its qubits is leaked.

    :param kraus: Kraus operators on qubits
    :type kraus: Sequence[Gate]
    :param is_unitary: whether each operator is proportional to a unitary, in which case
        their number is kept, defaults to False
    :type is_unitary: bool, optional
    :return: Kraus operators with dimension 3 for each leg
    :rtype: Sequence[Gate]
    """
    ops = [k.tensor if isinstance(k, tn.Node) else k for k in kraus]
    ops = [backend.cast(backend.convert_to_tensor(k), dtypestr) for k in ops]
    ops = [backend.reshapem(k) for k in ops]
    n = int(np.log2(ops[0].shape[0]) + 1e-9)
    unleaked = np.all(np.indices([3] * n).reshape([n, -1]) < 2, axis=0)
    basis = np.eye(3**n, dtype=cons.npdtype)[:, unleaked]
    leaked = backend.convert_to_tensor(np.diag(1 - unleaked).astype(cons.npdtype))
    right = backend.convert_to_tensor(basis.T)
    left = backend.convert_to_tensor(basis)
    embedded = [left @ k @ right for k in ops]
    if is_unitary:
        weights = [backend.sum(backend.abs(k) ** 2) / 2**n for k in ops]
        embedded = [k + _sqrt(w) * leaked for k, w in zip(embedded, weights)]
    else:
        embedded.append(leaked)
    return KrausList(
        [Gate(backend.reshape(k, [3] * (2 * n))) for k in embedded],
        name=getattr(kraus, "name", None),
        is_unitary=is_unitary,
    )


def embed_diagonal(diag: Tensor) -> Tensor:
    """
    Same as :func:`embed_kraus` for the diagonal elements of a diagonal qubit gate.

    :param diag: diagonal elements on qubits
    :type diag: Tensor
    :return: diagonal elements with dimension 3 for each leg, 1 when any qubit is leaked
    :rtype: Tensor
    """
    diag = backend.reshape(backend.cast(diag, dtypestr), [-1])
    n = int(np.log2(diag.shape[0]) + 1e-9)
    unleaked = np.all(np.indices([3] * n).reshape([n, -1]) < 2, axis=0)
    # positions in the original elements, the additional last one is for leaked qubits
    index = np.where(unleaked, np.cumsum(unleaked) - 1, 2**n)
    elements = backend.concat([diag, backend.ones([1], dtype=dtypestr)])
    embedded = backend.gather1d(elements, backend.convert_to_tensor(index))
    return backend.reshape(embedded, [3] * n)


def leakage_basis() -> Any:
    """
    The five components of the density matrix of a qubit with a leaked level that remain
    without coherence between the leaked and the qubit levels.

    :return: Orthonormal rows of shape [5, 9] on the row-major vectorized density matrix:
        I, X, Y, Z of the qubit levels and the leaked population
    :rtype: Array
    """
    basis = np.zeros([5, 3, 3], dtype=cons.npdtype)
    basis[0, :2, :2] = np.eye(2)
    basis[1, :2, :2] = [[0, 1], [1, 0]]
    basis[2, :2, :2] = [[0, 1j], [-1j, 0]]
    basis[3, :2, :2] = np.diag([1, -1])
    basis[:4] /= np.sqrt(2)
    basis[4, 2, 2] = 1
    return basis.reshape([5, 9])


def kraus_to_leakage_super(kraus: Sequence[Gate]) -> Tensor:
    """
    Superoperator of a channel in :func:`leakage_basis`.

    :param kraus: Kraus operators with dimension 3 for each leg
    :type kraus: Sequence[Gate]
    :return: Tensor with dimension 5 for each leg, the output legs first
    :rtype: Tensor
    """
    superop = kraus_to_super_gate(kraus)
    n = int(np.log(superop.shape[0]) / np.log(9) + 1e-9)
    order = [i + k for i in range(n) for k in (0, n)]
    order += [2 * n + i for i in order]
    superop = backend.transpose(backend.reshape(superop, [3] * (4 * n)), order)
    basis = reduce(np.kron, [leakage_basis()] * n)
    left = backend.convert_to_tensor(basis)
    right = backend.convert_to_tensor(basis.conj().T)
    superop = left @ backend.reshape(superop, [9**n, 9**n]) @ right
    return backend.reshape(superop, [5] * (2 * n))


def _collect_channels() -> Sequence[str]:
    r"""
    Return channels names in this module.

    :Example:

    >>> tc.channels._collect_channels()
    ['amplitudedamping', 'depolarizing', 'phasedamping', 'reset']

    :return: A list of channel names
    :rtype: Sequence[str]
    """
    cs = []
    for name in dir(thismodule):
        if name.endswith("channel"):
            n = name[:-7]
            cs.append(n)
    return cs


channels = _collect_channels()
# channels = ["depolarizing", "amplitudedamping", "reset", "phasedamping"]


def kraus_identity_check(kraus: Sequence[Gate]) -> None:
    r"""
    Check identity of Kraus operators.

    .. math::
        \sum_{k}^{} K_k^{\dagger} K_k = I


    :Examples:

    >>> cs = resetchannel()
    >>> tc.channels.kraus_identity_check(cs)

    :param kraus: List of Kraus operators.
    :type kraus: Sequence[Gate]
    """

    dim = backend.shape_tuple(kraus[0].tensor)
    dim2 = int(2 ** (len(dim) / 2))
    kraus_tensors = backend.stack(
        [backend.reshape(k.tensor, [dim2, dim2]) for k in kraus]
    )
    placeholder = backend.einsum(
        "kji,kjl->il", backend.conj(kraus_tensors), kraus_tensors
    )
    placeholder = backend.cast(placeholder, dtype=cons.dtypestr)
    np.testing.assert_allclose(placeholder, np.eye(dim2), atol=1e-5)


single_qubit_kraus_identity_check = kraus_identity_check  # backward compatibility


def kraus_to_super_gate(kraus_list: Sequence[Gate]) -> Tensor:
    r"""
    Convert Kraus operators to one Tensor (as one Super Gate).

    .. math::
        \sum_{k}^{} K_k \otimes K_k^{*}

    :param kraus_list: A sequence of Gate
    :type kraus_list: Sequence[Gate]
    :return: The corresponding Tensor of the list of Kraus operators
    :rtype: Tensor
    """
    kraus_tensor_list = [k.tensor for k in kraus_list]
    kraus_tensor_list = [backend.reshapem(k) for k in kraus_tensor_list]

    k = kraus_tensor_list[0]
    u = backend.kron(k, backend.conj(k))
    for k in kraus_tensor_list[1:]:
        u += backend.kron(k, backend.conj(k))
    return u


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def kraus_to_super(kraus_list: Sequence[Matrix]) -> Matrix:
    r"""
    Convert Kraus operator representation to Louivile-Superoperator representation.

    In the col-vec basis, the evolution of a state :math:`\rho` in terms of tensor components
    of superoperator :math:`\varepsilon` can be expressed as

    .. math::
        \rho'_{mn} = \sum_{\mu \nu}^{} \varepsilon_{nm,\nu \mu} \rho_{\mu \nu}

    The superoperator :math:`\varepsilon` must make the dynamic map from :math:`\rho` to :math:`\rho'` to
    satisfy hermitian-perserving (HP), trace-preserving (TP), and completely positive (CP).

    We can construct the superoperator from Kraus operators by

    .. math::
        \varepsilon = \sum_{k} K_k^{*} \otimes K_k


    :Examples:

    >>> kraus = resetchannel()
    >>> tc.channels.kraus_to_super(kraus)

    :param kraus_list: A sequence of Gate
    :type kraus_list: Sequence[Gate]
    :return: The corresponding Tensor of Superoperator
    :rtype: Matrix
    """
    k = kraus_list[0]
    u = backend.kron(backend.conj(k), k)
    for k in kraus_list[1:]:
        u += backend.kron(backend.conj(k), k)
    return u


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def super_to_choi(superop: Matrix) -> Matrix:
    r"""
    Convert Louivile-Superoperator representation to Choi representation.

    In the col-vec basis, the evolution of a state :math:`\rho` in terms of Choi
    matrix :math:`\Lambda` can be expressed as

    .. math::
        \rho'_{mn} = \sum_{\mu,\nu}^{} \Lambda_{\mu m,\nu n} \rho_{\mu \nu}

    The Choi matrix :math:`\Lambda` must make the dynamic map from :math:`\rho` to :math:`\rho'` to
    satisfy hermitian-perserving (HP), trace-preserving (TP), and completely positive (CP).

    Interms of tensor components we have the relationship of Louivile-Superoperator representation
    and Choi representation

    .. math::
        \Lambda_{mn,\mu \nu} = \varepsilon_{\nu n,\mu m}


    :Examples:

    >>> kraus = resetchannel()
    >>> superop = tc.channels.kraus_to_super(kraus)
    >>> tc.channels.super_to_choi(superop)


    :param superop: Superoperator
    :type superop: Matrix
    :return: Choi matrix
    :rtype: Matrix
    """

    return reshuffle(superop, (3, 1, 2, 0))


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def reshuffle(op: Matrix, order: Sequence[int]) -> Matrix:
    """
    Reshuffle the dimension index of a matrix.

    :param op: Input matrix
    :type op: Matrix
    :param order: required order
    :type order: Tuple
    :return: Reshuffled matrix
    :rtype: Matrix
    """
    dim = backend.shape_tuple(op)
    input_dim = _safe_sqrt(dim[0])
    output_dim = _safe_sqrt(dim[1])
    shape = (output_dim, output_dim, input_dim, input_dim)

    return backend.reshape(
        backend.transpose(backend.reshape(op, shape), order),
        (shape[order[0]] * shape[order[1]], shape[order[2]] * shape[order[3]]),
    )


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def choi_to_kraus(
    choi: Matrix, truncation_rules: Optional[Dict[str, Any]] = None
) -> Matrix:
    r"""
    Convert the Choi matrix representation to Kraus operator representation.

    This can be done by firstly geting eigen-decomposition of Choi-matrix

    .. math::
        \Lambda = \sum_k \gamma_k  \vert \phi_k \rangle \langle \phi_k \vert

    Then define Kraus operators

    .. math::
        K_k = \sqrt{\gamma_k} V_k

    where :math:`\gamma_k\geq0` and :math:`\phi_k` is the col-val vectorization of :math:`V_k` .


    :Examples:


    >>> kraus = tc.channels.phasedampingchannel(0.2)
    >>> superop = tc.channels.kraus_to_choi(kraus)
    >>> kraus_new = tc.channels.choi_to_kraus(superop, truncation_rules={"max_singular_values":3})


    :param choi: Choi matrix
    :type choi: Matrix
    :param truncation_rules: A dictionary to restrict the calculation of kraus matrices. The restriction
        can be the number of kraus terms, which is jitable. It can also be the truncattion error, which is not jitable.
    :type truncation_rules: Dictionary
    :return: A list of Kraus operators
    :rtype: Sequence[Matrix]
    """
    dim = backend.shape_tuple(choi)
    input_dim = _safe_sqrt(dim[0])
    output_dim = _safe_sqrt(dim[1])

    # Get eigen-decomposition of Choi-matrix
    e, v = backend.eigh(choi)  #  value of e is from minimal to maxmal
    e = backend.real(e)
    v = backend.transpose(v)

    # CP-map Kraus representation
    kraus = []

    if truncation_rules is None:
        truncation_rules = {}

    if truncation_rules.get("max_singular_values", None) is not None:
        nkraus = truncation_rules["max_singular_values"]
        for i in range(nkraus):
            k = backend.sqrt(backend.cast(e[-(i + 1)], dtypestr)) * backend.transpose(
                backend.reshape(v[-(i + 1)], [output_dim, input_dim]), [1, 0]
            )
            kraus.append(k)

    else:
        if truncation_rules.get("max_truncation_err", None) is None:
            atol = 1e-5
        else:
            atol = truncation_rules["max_truncation_err"]

        for i in range(dim[0]):
            if e[-(i + 1)] > atol:
                k = backend.sqrt(
                    backend.cast(e[-(i + 1)], dtypestr)
                ) * backend.transpose(
                    backend.reshape(v[-(i + 1)], [output_dim, input_dim]), [1, 0]
                )
                kraus.append(k)

    if not kraus:
        kraus.append(backend.zeros([output_dim, input_dim], dtype=dtypestr))
    return kraus


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def kraus_to_choi(kraus_list: Sequence[Matrix]) -> Matrix:
    """
    Convert from Kraus representation to Choi representation.

    :param kraus_list: A list Kraus operators
    :type kraus_list: Sequence[Matrix]
    :return: Choi matrix
    :rtype: Matrix
    """
    superop = kraus_to_super(kraus_list)
    return super_to_choi(superop)


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def choi_to_super(choi: Matrix) -> Matrix:
    """
    Convert from Choi representation to Superoperator representation.

    :param choi: Choi matrix
    :type choi: Matrix
    :return: Superoperator
    :rtype: Matrix
    """
    return super_to_choi(choi)


@partial(
    interfaces.args_to_tensor,
    argnums=[0],
    gate_to_tensor=True,
)
def super_to_kraus(superop: Matrix) -> Matrix:
    """
    Convert from Superoperator representation to Kraus representation.

    :param superop: Superoperator
    :type superop: Matrix
    :return: A list of Kraus operator
    :rtype: Matrix
    """
    choi = super_to_choi(superop)
    return choi_to_kraus(choi)


@partial(
    interfaces.args_to_tensor,  # type: ignore
    argnums=[0],
    gate_to_tensor=True,
)
def is_hermitian_matrix(mat: Matrix, rtol: float = 1e-8, atol: float = 1e-5):
    """
    Test if an array is a Hermitian matrix.

    :param mat: Matrix to test.
    :type mat: Matrix
    :param rtol: Relative tolerance for the comparison, defaults to 1e-8.
    :type rtol: float, optional
    :param atol: Absolute tolerance for the comparison, defaults to 1e-5.
    :type atol: float, optional
    :return: True if `mat` is a 2D Hermitian matrix within tolerance.
    :rtype: bool
    """

    if len(backend.shape_tuple(mat)) != 2:
        return False
    return np.allclose(
        mat, backend.conj(backend.transpose(mat, [1, 0])), rtol=rtol, atol=atol
    )


def krausgate_to_krausmatrix(kraus_list: Sequence[Gate]) -> Sequence[Matrix]:
    """
    Convert Kraus of Gate form to Matrix form.

    :param kraus_list: A list of Kraus
    :type kraus_list: Sequence[Gate]
    :return: A list of Kraus operators
    :rtype: Sequence[Matrix]
    """

    if isinstance(kraus_list[0], Gate):
        dim = backend.shape_tuple(kraus_list[0].tensor)
        dim2 = int(2 ** (len(dim) / 2))
        return [backend.reshape(k.tensor, [dim2, dim2]) for k in kraus_list]
    else:
        return kraus_list


def krausmatrix_to_krausgate(kraus_list: Sequence[Matrix]) -> Sequence[Gate]:
    """
    Convert Kraus of Matrix form to Gate form.

    :param kraus_list: A list of Kraus
    :type kraus_list: Sequence[Matrix]
    :return: A list of Kraus operators
    :rtype: Sequence[Gate]
    """
    if not kraus_list or isinstance(kraus_list[0], Gate):
        return kraus_list

    return [Gate(backend.reshape2(k)) for k in kraus_list]


@partial(
    interfaces.args_to_tensor,
    argnums=[0, 1],
    gate_to_tensor=True,
)
def evol_kraus(density_matrix: Matrix, kraus_list: Sequence[Matrix]) -> Matrix:
    r"""
    The dynamic evolution according to Kraus operators.

    .. math::
        \rho' = \sum_{k} K_k \rho K_k^{\dagger}

    :Examples:

    >>> density_matrix = np.array([[0.5,0.5],[0.5,0.5]])
    >>> kraus = tc.channels.phasedampingchannel(0.2)
    >>> evol_kraus(density_matrix,kraus)


    :param density_matrix: Initial density matrix
    :type density_matrix: Matrix
    :param kraus_list: A list of Kraus operator
    :type kraus_list: Sequence[Matrix]
    :return: Final density matrix
    :rtype: Matrix
    """

    final_density_matrix = 0
    for k in kraus_list:
        mid = k @ density_matrix @ backend.conj(backend.transpose(k, [1, 0]))
        final_density_matrix += mid
    return final_density_matrix


@partial(
    interfaces.args_to_tensor,
    argnums=[0, 1],
    gate_to_tensor=True,
)
def evol_superop(density_matrix: Matrix, superop: Matrix) -> Matrix:
    """
    The dynamic evolution according to Superoperator.

    :Examples:

    >>> density_matrix = np.array([[0.5,0.5],[0.5,0.5]])
    >>> kraus = tc.channels.phasedampingchannel(0.2)
    >>> superop = kraus_to_super(kraus)
    >>> evol_superop(density_matrix,superop)


    :param density_matrix: Initial density matrix
    :type density_matrix: Matrix
    :param superop: Superoperator
    :type superop: Sequence[Matrix]
    :return: Final density matrix
    :rtype: Matrix
    """

    dim = backend.shape_tuple(density_matrix)

    density_vec = backend.reshape(density_matrix, [dim[0] ** 2, 1])

    superoprow = reshuffle(superop, (1, 0, 3, 2))
    final_density_vec = superoprow @ density_vec

    return backend.reshape(final_density_vec, dim)


@partial(
    interfaces.args_to_tensor,  # type: ignore
    argnums=[0, 1],
    gate_to_tensor=True,
)
def check_rep_transformation(
    kraus: Sequence[Gate], density_matrix: Matrix, verbose: bool = False
):
    """
    Check the convertation between those representations.

    :param kraus: A sequence of Gate
    :type kraus: Sequence[Gate]
    :param density_matrix: Initial density matrix
    :type density_matrix: Matrix
    :param verbose: Whether print Kraus and new Kraus operators, defaults to False
    :type verbose: bool, optional
    """

    # from kraus to choi
    choi = kraus_to_choi(kraus)

    # from choi to kraus2
    # choi = backend.convert_to_tensor(choi)
    kraus2 = choi_to_kraus(choi)

    # from kraus2 to choi2
    choi2 = kraus_to_choi(kraus2)

    if verbose:
        print("kraus:", kraus)
        print("kraus_new", kraus2)

    if verbose:
        print("test identity from kraus/choi to superop")
    superop = kraus_to_super(kraus)
    superop2 = choi_to_super(choi)
    np.testing.assert_allclose(superop, superop2, atol=1e-5)

    # cheack kraus2 satisfy identity
    if verbose:
        print("test normaliztion of kraus_new")
    krausg = krausmatrix_to_krausgate(kraus2)
    kraus_identity_check(krausg)

    # cheack choi2 equals to choi
    if verbose:
        print("test identity of choi and choi_new")
    np.testing.assert_allclose(choi, choi2, atol=1e-5)

    # cheack evolution
    if verbose:
        print("test evolution identity of kraus and kraus_new")
    density_matrix1 = evol_kraus(density_matrix, kraus)
    density_matrix2 = evol_kraus(density_matrix, kraus2)
    np.testing.assert_allclose(density_matrix1, density_matrix2, atol=1e-5)

    if verbose:
        print("test evolution identity of kraus and superop")
    density_matrix3 = evol_superop(density_matrix, superop)
    np.testing.assert_allclose(density_matrix1, density_matrix3, atol=1e-5)


def composedkraus(*kraus_lists: KrausList) -> KrausList:
    r"""
    Compose two or more Kraus channels into a single noise channel.

    .. note::

        **Application order.** The channels are composed so that the first
        argument is the *outermost* operator and the last argument is applied
        *first* to the state. Equivalently, on a density matrix
        :math:`\rho`, ``composedkraus(c0, c1, ..., c_{m-1})`` acts as

        .. math::

            \rho \mapsto (c_0 \circ c_1 \circ \cdots \circ c_{m-1})(\rho),

        i.e. :math:`c_{m-1}` is applied to :math:`\rho` first, then
        :math:`c_{m-2}`, and so on, with :math:`c_0` applied last. For two
        channels this is the direct pairwise product
        :math:`\{K_i^{(0)} K_j^{(1)}\}` where :math:`K^{(0)}` is the outer
        operator, so ``composedkraus(c0, c1)`` applies ``c1`` first and then
        ``c0``. This convention is preserved across the two-channel and
        multi-channel code paths.

    For two channels the Kraus operators are combined directly as
    :math:`\{K_i L_j\}`, which has the lowest constant overhead and returns
    only non-zero products.
    For three or more channels, the channels are first converted to the
    superoperator representation :math:`\varepsilon = \sum_k K_k^* \otimes K_k`,
    multiplied as matrices, and converted back to Kraus operators once.
    This avoids the exponential growth of Kraus operators
    (:math:`4^m` for ``m`` channels with four Kraus operators each) that the
    direct pairwise composition would incur when chained.

    The m>=3 path fixes the output length at :math:`D^2` (the superoperator
    dimension) for JIT compatibility; the result may include zero operators
    when rank-deficient but stays trace-preserving. The reconstructed operators
    need not be proportional to unitaries, even when all input channels use
    unitary Kraus operators, so this path returns ``is_unitary=False`` for
    general state-dependent trajectory sampling.

    :param kraus_lists: Two or more noise channels to compose. The first
        argument is the outermost channel (applied last to the state); the last
        argument is applied first.
    :type kraus_lists: KrausList
    :return: Composed noise channel
    :rtype: KrausList
    """
    if len(kraus_lists) < 2:
        raise ValueError("composedkraus requires at least two channels")

    name = "_".join(k.name for k in kraus_lists)
    is_unitary = all(k.is_unitary for k in kraus_lists)

    if len(kraus_lists) == 2:
        kraus1, kraus2 = kraus_lists
        new_kraus = []
        for i in kraus1:
            for j in kraus2:
                k = Gate(backend.reshapem(i.tensor) @ backend.reshapem(j.tensor))
                new_kraus.append(k)
        return KrausList(new_kraus, name=name, is_unitary=is_unitary)

    # m>=3: superoperator round-trip avoids exponential Kraus-operator growth.
    superop = kraus_to_super(kraus_lists[0])
    for kl in kraus_lists[1:]:
        superop = superop @ kraus_to_super(kl)
    # Cap at D^2 via a static truncation rule; the default atol-based
    # truncation branches on tensor values and is not jittable.
    sup_shape = backend.shape_tuple(superop)
    choi = super_to_choi(superop)
    kraus_m = choi_to_kraus(
        choi, truncation_rules={"max_singular_values": sup_shape[0]}
    )
    return KrausList(
        krausmatrix_to_krausgate(kraus_m),
        name=name,
        is_unitary=False,
    )
