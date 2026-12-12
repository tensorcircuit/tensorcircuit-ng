"""
Classical shadows functions
"""

from typing import Any, Union, Optional, Sequence, Tuple, List
from string import ascii_letters as ABC

import numpy as np

from .cons import backend, dtypestr, rdtypestr
from .circuit import Circuit
from .quantum import _resolve_keep_or_subsystem

Tensor = Any


def shadow_bound(
    observables: Union[Tensor, Sequence[int]], epsilon: float, delta: float = 0.01
) -> Tuple[int, int]:
    r"""Calculate the shadow bound of the Pauli observables, please refer to the Theorem S1 and Lemma S3 in
    Huang, H.-Y., R. Kueng, and J. Preskill, 2020, Nat. Phys. 16, 1050.

    :param observables: shape = (nq,) or (M, nq), where nq is the number of qubits, M is the number of observables
    :type: Union[Tensor, Sequence[int]]
    :param epsilon: error on the estimator
    :type: float
    :param delta: rate of failure for the bound to hold
    :type: float

    :return Nk: number of snapshots
    :rtype: int
    :return k: number of equal parts to split the shadow snapshot states to compute the median of means.
               k=1 (default) corresponds to simply taking the mean over all shadow snapshot states.
    :rtype: int
    """
    count = np.sign(np.asarray(observables))
    if len(count.shape) == 1:
        count = count[None, :]
    M = count.shape[0]
    k = np.ceil(2 * np.log(2 * M / delta))
    max_length = np.max(np.sum(count, axis=1))
    N = np.ceil((34 / epsilon**2) * 3**max_length)
    return int(N * k), int(k)


def shadow_snapshots(
    psi: Tensor,
    pauli_strings: Tensor,
    status: Optional[Tensor] = None,
    sub: Optional[Sequence[int]] = None,
    measurement_only: bool = False,
) -> Tensor:
    r"""To generate the shadow snapshots from given pauli string observables on psi

    :param psi: shape = (2 ** nq,), where nq is the number of qubits
    :type: Tensor
    :param pauli_strings: shape = (ns, nq), where ns is the number of pauli strings
    :type: Tensor
    :param status: shape = None or (ns, repeat), where repeat is the times to measure on one pauli string
    :type: Optional[Tensor]
    :param sub: qubit indices of subsystem
    :type: Optional[Sequence[int]]
    :param measurement_only: return snapshots (True) or snapshot states (False), default=False
    :type: bool

    :return snapshots: shape = (ns, repeat, nq) if measurement_only=True otherwise (ns, repeat, nq, 2, 2)
    :rtype: Tensor
    """
    pauli_strings = backend.cast(pauli_strings, dtype="int32") - 1
    ns, nq = pauli_strings.shape
    if 2**nq != len(psi):
        raise ValueError(
            f"The number of qubits of psi and pauli_strings should be the same, "
            f"but got {nq} and {int(np.log2(len(psi)))}."
        )
    if status is None:
        status = backend.convert_to_tensor(np.random.rand(ns, 1))
    elif status.shape[0] != ns:
        raise ValueError(f"status.shape[0] should be {ns}, but got {status.shape[0]}.")
    status = backend.cast(status, dtype=rdtypestr)
    repeat = status.shape[1]

    angles = backend.cast(
        backend.convert_to_tensor(
            [
                [-np.pi / 2, np.pi / 4, 0],
                [np.pi / 4, np.pi / 2, 0],
                [0, 0, 0],
            ]
        ),
        dtype=rdtypestr,
    )  # (3, 3)

    def proj_measure(pauli_string: Tensor, st: Tensor) -> Tensor:
        c_ = Circuit(nq, inputs=psi)
        parameters = backend.gather(angles, pauli_string)
        for i in range(nq):
            c_.r(  # type: ignore
                i,
                theta=parameters[i, 0],
                alpha=parameters[i, 1],
                phi=parameters[i, 2],
            )
        return c_.sample(batch=repeat, format="sample_bin", allow_state=True, status=st)

    vpm = backend.vmap(proj_measure, vectorized_argnums=(0, 1))
    snapshots = vpm(pauli_strings, status)  # (ns, repeat, nq)
    if measurement_only:
        return snapshots if sub is None else slice_sub(snapshots, sub)
    else:
        return local_snapshot_states(snapshots, pauli_strings + 1, sub)


def local_snapshot_states(
    snapshots: Tensor, pauli_strings: Tensor, sub: Optional[Sequence[int]] = None
) -> Tensor:
    r"""To generate the local snapshots states from snapshots and pauli strings

    :param snapshots: shape = (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = (ns, nq) or (ns, repeat, nq)
    :type: Tensor
    :param sub: qubit indices of subsystem
    :type: Optional[Sequence[int]]

    :return lss_states: shape = (ns, repeat, nq, 2, 2)
    :rtype: Tensor
    """
    if sub is not None:
        snapshots = slice_sub(backend.convert_to_tensor(snapshots), sub)
        pauli_strings = backend.gather(
            backend.convert_to_tensor(pauli_strings),
            backend.convert_to_tensor(sub, dtype="int32"),
            axis=-1,
        )
    pauli_strings = backend.cast(pauli_strings, dtype="int32") - 1
    if len(pauli_strings.shape) < len(snapshots.shape):
        pauli_strings = pauli_strings[:, None, :]

    X_dm = backend.cast(
        backend.convert_to_tensor([[[1, 1], [1, 1]], [[1, -1], [-1, 1]]]) / 2,
        dtype=dtypestr,
    )
    Y_dm = backend.cast(
        backend.convert_to_tensor(
            np.array([[[1, -1j], [1j, 1]], [[1, 1j], [-1j, 1]]]) / 2
        ),
        dtype=dtypestr,
    )
    Z_dm = backend.cast(
        backend.convert_to_tensor([[[1, 0], [0, 0]], [[0, 0], [0, 1]]]), dtype=dtypestr
    )
    pauli_dm = backend.stack((X_dm, Y_dm, Z_dm), axis=0)  # (3, 2, 2, 2)

    indices = 2 * pauli_strings + backend.cast(snapshots, "int32")
    lss_states = backend.gather(backend.reshape(pauli_dm, (6, 2, 2)), indices)
    return 3 * lss_states - backend.eye(2)[None, None, None, :, :]


def global_shadow_state(
    snapshots: Tensor,
    pauli_strings: Optional[Tensor] = None,
    sub: Optional[Sequence[int]] = None,
) -> Tensor:
    """
    Generate the global shadow state from local snapshot states or snapshots and Pauli strings.

    The result always uses the complex dtype configured by ``tc.set_dtype``,
    including when the local snapshot matrices are real.

    :param snapshots: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = None or (ns, nq) or (ns, repeat, nq)
    :type: Optional[Tensor]
    :param sub: qubit indices of subsystem
    :type: Optional[Sequence[int]]

    :return gsdw_state: shape = (2 ** nq, 2 ** nq)
    :rtype: Tensor
    """
    if pauli_strings is not None:
        if len(snapshots.shape) != 3:
            raise ValueError(
                f"snapshots should be 3-d if pauli_strings is not None, got {len(snapshots.shape)}-d instead."
            )
        lss_states = local_snapshot_states(
            snapshots, pauli_strings, sub
        )  # (ns, repeat, nq_sub, 2, 2)
    else:
        if sub is not None:
            lss_states = slice_sub(snapshots, sub)
        else:
            lss_states = snapshots  # (ns, repeat, nq, 2, 2)

    nq = lss_states.shape[2]
    flat = backend.reshape(lss_states, (-1, nq, 2, 2))
    flat = backend.cast(flat, dtypestr)
    if nq == 1:
        return backend.reshape(backend.mean(flat, axis=(0,)), (2, 2))

    def half_prod(dms: Tensor) -> Tensor:
        acc = backend.reshape(dms[:, 0], (-1, 2, 2))
        for i in range(1, backend.shape_tuple(dms)[1]):
            acc = backend.reshape(
                acc[:, :, None, :, None] * dms[:, i, None, :, None, :],
                (-1, 2 ** (i + 1), 2 ** (i + 1)),
            )
        return backend.reshape(acc, (-1, 4 ** backend.shape_tuple(dms)[1]))

    mid = nq // 2
    dl, dr = 1 << mid, 1 << (nq - mid)
    left = half_prod(flat[:, :mid])
    right = half_prod(flat[:, mid:])
    combined = backend.matmul(backend.transpose(left), right) / backend.cast(
        backend.shape_tensor(flat)[0], dtypestr
    )
    return backend.reshape(
        backend.transpose(backend.reshape(combined, (dl, dl, dr, dr)), (0, 2, 1, 3)),
        (dl * dr, dl * dr),
    )


def expectation_ps_shadow(
    snapshots: Tensor,
    pauli_strings: Optional[Tensor] = None,
    x: Optional[Sequence[int]] = None,
    y: Optional[Sequence[int]] = None,
    z: Optional[Sequence[int]] = None,
    ps: Optional[Sequence[int]] = None,
    k: int = 1,
) -> List[Tensor]:
    r"""To calculate the expectation value of an observable on shadow snapshot states

    :param snapshots: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = None or (ns, nq) or (ns, repeat, nq)
    :type: Optional[Tensor]
    :param x: sites to apply X gate, defaults to None
    :type: Optional[Sequence[int]]
    :param y: sites to apply Y gate, defaults to None
    :type: Optional[Sequence[int]]
    :param z: sites to apply Z gate, defaults to None
    :type: Optional[Sequence[int]]
    :param ps: or one can apply a ps structures instead of x, y, z, e.g. [1, 1, 0, 2, 3, 0] for X_0X_1Y_3Z_4
               defaults to None, ps can overwrite x, y and z
    :type: Optional[Sequence[int]]
    :param k: Number of equal parts to split the shadow snapshot states to compute the median of means.
              k=1 (default) corresponds to simply taking the mean over all shadow snapshot states.
    :type: int

    :return expectation values: shape = (k,)
    :rtype: List[Tensor]
    """
    if pauli_strings is not None:
        if len(snapshots.shape) != 3:
            raise ValueError(
                f"snapshots should be 3-d if pauli_strings is not None, got {len(snapshots.shape)}-d instead."
            )
        ns, repeat, nq = snapshots.shape
    else:
        ns, repeat, nq, _, _ = snapshots.shape
    ns *= repeat

    if ps is None:
        ps = [0] * nq
        if x is not None:
            for i in x:
                ps[i] = 1
        if y is not None:
            for i in y:
                ps[i] = 2
        if z is not None:
            for i in z:
                ps[i] = 3
    elif len(ps) != nq:
        raise ValueError(
            f"The number of qubits of the shadow state is {nq}, but got a {len(ps)}-qubit pauli string observable."
        )
    ps_tensor = backend.cast(backend.convert_to_tensor(ps), dtype="int32")  # (nq,)

    if pauli_strings is not None:
        pauli_strings = backend.cast(pauli_strings, "int32")
        if len(pauli_strings.shape) == 2:
            pauli_strings = pauli_strings[:, None, :]
        signs = 1 - 2 * backend.cast(snapshots, rdtypestr)
        factors = backend.where(
            ps_tensor == 0,
            backend.ones_like(signs),
            backend.where(
                pauli_strings == ps_tensor, 3 * signs, backend.zeros_like(signs)
            ),
        )
        factors = backend.reshape(factors, (ns, nq))
        products = backend.ones((ns,), dtype=rdtypestr)
        for i in range(nq):
            products = products * factors[:, i]
        batch = int(np.ceil(ns / k))
        return [backend.mean(products[i : i + batch]) for i in range(0, ns, batch)]

    ss_states = backend.reshape(snapshots, (ns, nq, 2, 2))

    paulis = backend.convert_to_tensor(
        backend.cast(
            np.array(
                [
                    [[1, 0], [0, 1]],
                    [[0, 1], [1, 0]],
                    [[0, -1j], [1j, 0]],
                    [[1, 0], [0, -1]],
                ]
            ),
            dtype=dtypestr,
        )
    )  # (4, 2, 2)

    def trace_paulis_prod(dm: Tensor, idx: Tensor) -> Tensor:
        return backend.real(backend.trace(backend.gather1d(paulis, idx) @ dm))

    v = backend.vmap(trace_paulis_prod, vectorized_argnums=(0, 1))  # (nq,)

    def prod(dm: Tensor) -> Tensor:
        return backend.shape_prod(v(dm, ps_tensor))

    vv = backend.vmap(prod, vectorized_argnums=0)  # (ns,)

    batch = int(np.ceil(ns / k))
    return [backend.mean(vv(ss_states[i : i + batch])) for i in range(0, ns, batch)]


def entropy_shadow(
    snapshots: Tensor,
    pauli_strings: Optional[Tensor] = None,
    sub: Optional[Sequence[int]] = None,
    alpha: int = 2,
    *,
    subsystem_to_keep: Optional[Sequence[int]] = None,
    subsystems_to_trace_out: Optional[Sequence[int]] = None,
) -> Tensor:
    r"""To calculate the Renyi entropy of a subsystem from shadow state or shadow snapshot states

    The subsystem can be specified by ``sub`` (legacy, the qubits to **keep**) or
    by exactly one of ``subsystem_to_keep`` / ``subsystems_to_trace_out``. If
    both ``sub`` and a new argument are given, the new argument wins and ``sub``
    is ignored (with a ``UserWarning``). If none is given, the entropy of the
    full system is computed.

    .. warning::

        Unlike :func:`tensorcircuit.quantum.reduced_density_matrix`, the legacy
        ``sub`` argument here names the qubits to **keep**, not to trace out.
        Prefer the explicit ``subsystem_to_keep`` / ``subsystems_to_trace_out``
        to avoid ambiguity.

    :param snapshots: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = None or (ns, nq) or (ns, repeat, nq)
    :type: Optional[Tensor]
    :param sub: qubit indices of subsystem (kept).
    :type: Optional[Sequence[int]]
    :param alpha: order of the Renyi entropy, alpha=1 corresponds to the von Neumann entropy
    :type: int
    :param subsystem_to_keep: qubit indices to keep (entropy of this subsystem).
        Mutually exclusive with ``subsystems_to_trace_out``.
    :type subsystem_to_keep: Optional[Sequence[int]]
    :param subsystems_to_trace_out: qubit indices to trace out (complement is kept).
    :type subsystems_to_trace_out: Optional[Sequence[int]]

    :return Renyi entropy: shape = ()
    :rtype: Tensor
    """
    if alpha <= 0:
        raise ValueError("Alpha should not be less than 1!")

    nq = snapshots.shape[2]
    keep = _resolve_keep_or_subsystem(
        nq, sub, subsystem_to_keep, subsystems_to_trace_out, name="entropy_shadow"
    )

    sdw_rdm = global_shadow_state(snapshots, pauli_strings, keep)  # (2 ** nq, 2 ** nq)

    evs = backend.relu(backend.real(backend.eigvalsh(sdw_rdm)))
    evs /= backend.sum(evs)
    if alpha == 1:
        return -backend.sum(evs * backend.log(evs + 1e-12))
    else:
        return backend.log(backend.sum(backend.power(evs, alpha))) / (1 - alpha)


def renyi_entropy_2(
    snapshots: Tensor,
    sub: Optional[Sequence[int]] = None,
    *,
    subsystem_to_keep: Optional[Sequence[int]] = None,
    subsystems_to_trace_out: Optional[Sequence[int]] = None,
) -> Tensor:
    r"""To calculate the second order Renyi entropy of a subsystem from snapshot, please refer to
    Brydges, T. et al. Science 364, 260-263 (2019). This function is not jitable.

    The subsystem can be specified by ``sub`` (legacy, the qubits to **keep**) or
    by exactly one of ``subsystem_to_keep`` / ``subsystems_to_trace_out``. If
    both ``sub`` and a new argument are given, the new argument wins and ``sub``
    is ignored (with a ``UserWarning``). If none is given, the entropy of the
    full system is computed.

    .. warning::

        Unlike :func:`tensorcircuit.quantum.reduced_density_matrix`, the legacy
        ``sub`` argument here names the qubits to **keep**, not to trace out.
        Prefer the explicit ``subsystem_to_keep`` / ``subsystems_to_trace_out``
        to avoid ambiguity.

    :param snapshots: shape = (ns, repeat, nq)
    :type: Tensor
    :param sub: qubit indices of subsystem (kept).
    :type: Optional[Sequence[int]]
    :param subsystem_to_keep: qubit indices to keep (entropy of this subsystem).
        Mutually exclusive with ``subsystems_to_trace_out``.
    :type subsystem_to_keep: Optional[Sequence[int]]
    :param subsystems_to_trace_out: qubit indices to trace out (complement is kept).
    :type subsystems_to_trace_out: Optional[Sequence[int]]

    :return second order Renyi entropy: shape = ()
    :rtype: Tensor

    .. note::

        Pairs formed by a shot with itself are excluded from the estimator,
        which makes ``tr`` unbiased for ``Tr(rho**2)`` (Elben et al.,
        Phys. Rev. A 99, 052323 (2019)), so ``repeat >= 2`` is required.
        ``tr`` is a signed sum that only converges to a positive value
        with sufficient snapshots.
        When ``ns``/``repeat`` is too small (or the subsystem is near-maximally
        mixed, so the true value is ~= 0), finite-sample noise can drive ``tr``
        to zero or negative, and this function returns ``NaN``/``+inf``. This
        is the correct "estimate failed" signal — increase ``ns``/``repeat``
        rather than interpreting such a return as a finite entropy.
    """
    if snapshots.shape[1] < 2:
        raise ValueError(
            f"renyi_entropy_2 requires repeat >= 2, got {snapshots.shape[1]}."
        )
    nq_full = snapshots.shape[2]
    keep = _resolve_keep_or_subsystem(
        nq_full, sub, subsystem_to_keep, subsystems_to_trace_out, name="renyi_entropy_2"
    )
    snapshots = slice_sub(snapshots, keep)
    snapshots = backend.cast(snapshots, dtype="int32")
    ns, repeat, nq = snapshots.shape
    if nq == 0:
        return np.float64(0.0)

    # rows sorted by lexsort over packed byte columns; packed: (M, ceil(nq/8))
    packed = np.packbits(backend.numpy(snapshots).reshape(ns * repeat, nq), axis=1)
    perm = np.lexsort(packed.T[::-1])
    packed = packed[perm]
    new = np.ones(len(packed), dtype=bool)
    new[1:] = np.any(packed[1:] != packed[:-1], axis=1)
    inverse = np.empty(len(packed), dtype=np.intp)
    inverse[perm] = np.cumsum(new) - 1
    packed = packed[new]
    counts = np.zeros((len(packed), ns), dtype=np.float64)
    np.add.at(counts, (inverse, np.repeat(np.arange(ns), repeat)), 1)

    # Hamming distance matrix H (M, M) via packed-bit XOR + popcount lookup,
    # removing the per-pair nq Python factor.
    _popcount_table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    h = np.zeros((packed.shape[0], packed.shape[0]), dtype=np.int32)
    for b in range(packed.shape[1]):
        h += _popcount_table[packed[:, None, b] ^ packed[None, :, b]]

    # sum_{r != r'} over shot pairs within each setting: the ns * repeat
    # same-shot pairs have h = 0 and weight 1, so they are subtracted.
    pairs = np.sum((counts @ counts.T) * (-2.0) ** (-h)) - ns * repeat
    tr = pairs / (ns * repeat * (repeat - 1))
    return -np.log(tr * 2**nq)


def global_shadow_state1(
    snapshots: Tensor,
    pauli_strings: Optional[Tensor] = None,
    sub: Optional[Sequence[int]] = None,
) -> Tensor:
    r"""To generate the global snapshots states from local snapshot states or snapshots and pauli strings.
    Note: This version uses a single pure einsum which may be slower during compilation
    and execution for larger qubit counts compared to `global_shadow_state`.

    :param snapshots: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = None or (ns, nq) or (ns, repeat, nq)
    :type: Optional[Tensor]
    :param sub: qubit indices of subsystem
    :type: Optional[Sequence[int]]

    :return gsdw_state: shape = (2 ** nq, 2 ** nq)
    :rtype: Tensor
    """
    if pauli_strings is not None:
        if len(snapshots.shape) != 3:
            raise ValueError(
                f"snapshots should be 3-d if pauli_strings is not None, got {len(snapshots.shape)}-d instead."
            )
        lss_states = local_snapshot_states(
            snapshots, pauli_strings, sub
        )  # (ns, repeat, nq_sub, 2, 2)
    else:
        if sub is not None:
            lss_states = slice_sub(snapshots, sub)
        else:
            lss_states = snapshots  # (ns, repeat, nq, 2, 2)
    lss_states = backend.transpose(
        lss_states, (2, 0, 1, 3, 4)
    )  # (nq, ns, repeat, 2, 2)
    nq, ns, repeat, _, _ = lss_states.shape

    old_indices = [f"ab{ABC[2 + 2 * i: 4 + 2 * i]}" for i in range(nq)]
    new_indices = f"ab{ABC[2:2 * nq + 2:2]}{ABC[3:2 * nq + 2:2]}"

    gss_states = backend.reshape(
        backend.einsum(
            f'{",".join(old_indices)}->{new_indices}', *lss_states, optimize=True
        ),
        (ns, repeat, 2**nq, 2**nq),
    )
    return backend.mean(gss_states, axis=(0, 1))


def global_shadow_state2(
    snapshots: Tensor,
    pauli_strings: Optional[Tensor] = None,
    sub: Optional[Sequence[int]] = None,
) -> Tensor:
    r"""To generate the global snapshots states from local snapshot states or snapshots and pauli strings.
    Note: This version uses vmap over einsum which may be slower during compilation
    and execution for larger qubit counts compared to `global_shadow_state`.

    .. warning::

        Not compatible with the tensorflow backend: the inner vmap unpacks the
        per-qubit axis (``*dms``), which is forbidden inside tensorflow's graph
        mode. Use `global_shadow_state` instead on tensorflow.

    :param snapshots: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param pauli_strings: shape = None or (ns, nq) or (ns, repeat, nq)
    :type: Optional[Tensor]
    :param sub: qubit indices of subsystem
    :type: Optional[Sequence[int]]

    :return gsdw_state: shape = (2 ** nq, 2 ** nq)
    :rtype: Tensor
    """
    if pauli_strings is not None:
        if len(snapshots.shape) != 3:
            raise ValueError(
                f"snapshots should be 3-d if pauli_strings is not None, got {len(snapshots.shape)}-d instead."
            )
        lss_states = local_snapshot_states(
            snapshots, pauli_strings, sub
        )  # (ns, repeat, nq_sub, 2, 2)
    else:
        if sub is not None:
            lss_states = slice_sub(snapshots, sub)
        else:
            lss_states = snapshots  # (ns, repeat, nq, 2, 2)
    nq = lss_states.shape[2]

    old_indices = [f"{ABC[2 * i: 2 + 2 * i]}" for i in range(nq)]
    new_indices = f"{ABC[0:2 * nq:2]}{ABC[1:2 * nq:2]}"

    def tensor_prod(dms: Tensor) -> Tensor:
        return backend.reshape(
            backend.einsum(
                f'{",".join(old_indices)}->{new_indices}', *dms, optimize=True
            ),
            (2**nq, 2**nq),
        )

    v = backend.vmap(tensor_prod, vectorized_argnums=0)
    vv = backend.vmap(v, vectorized_argnums=0)
    gss_states = vv(lss_states)
    return backend.mean(gss_states, axis=(0, 1))


def slice_sub(entirety: Tensor, sub: Sequence[int]) -> Tensor:
    r"""To slice off the subsystem

    :param entirety: shape = (ns, repeat, nq, 2, 2) or (ns, repeat, nq)
    :type: Tensor
    :param sub: qubit indices of subsystem
    :type: Sequence[int]

    :return subsystem: shape = (ns, repeat, nq_sub, 2, 2)
    :rtype: Tensor
    """
    if len(entirety.shape) < 3:
        entirety = entirety[:, None, :]

    return backend.gather(
        entirety, backend.convert_to_tensor(sub, dtype="int32"), axis=2
    )
