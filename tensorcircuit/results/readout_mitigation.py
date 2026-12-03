"""
readout error mitigation functionalities
"""

# Part of the code in this file is from mthree: https://github.com/Qiskit-Partners/mthree (Apache2)
# https://journals.aps.org/prxquantum/pdf/10.1103/PRXQuantum.2.040326

from typing import Any, Callable, List, Sequence, Optional, Union, Dict
import warnings
from time import perf_counter
import os
import contextlib

import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse.linalg as spla

try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*NumPy 1.x.*")
        with open(os.devnull, "w") as fnull:
            with contextlib.redirect_stderr(fnull):
                from mthree.matrix import _reduced_cal_matrix
                from mthree.utils import counts_to_vector, vector_to_quasiprobs
                from mthree.norms import ainv_onenorm_est_lu, ainv_onenorm_est_iter
                from mthree.matvec import M3MatVec
                from mthree.exceptions import M3Error
                from mthree.classes import QuasiCollection

    mthree_installed = True
except ImportError:
    mthree_installed = False

from .counts import count2vec, vec2count, ct, marginal_count, expectation, sort_count
from ..circuit import Circuit
from ..utils import is_sequence

Tensor = Any


_SQUARE_MAX_ITERATIONS = 1000
_SQUARE_ABSOLUTE_TOL = 1e-9
_SQUARE_RELATIVE_TOL = 1e-6
_SQUARE_MIN_LIPSCHITZ = 1e-12


class ReadoutMit:
    def __init__(self, execute: Callable[..., List[ct]], iter_threshold: int = 4096):
        """
        The Class for readout error mitigation

        :param execute: execute function to run the cirucit
        :type execute: Callable[..., List[ct]]
        :param iter_threshold: iteration threshold, defaults to 4096
        :type iter_threshold: int, optional
        """

        self.cal_qubits = None  #  qubit list for calibration
        self.use_qubits = None  # qubit list for mitigation

        self.local = None
        self.single_qubit_cals = None
        self.global_cals = None

        self.iter_threshold = iter_threshold

        if isinstance(execute, str):
            # execute is a device name str
            from ..cloud.wrapper import batch_submit_template

            self.devstr: Optional[str] = execute
            self.execute_fun: Callable[..., List[ct]] = batch_submit_template(execute)
        else:
            self.execute_fun = execute
            self.devstr = None

    def ubs(self, i: int, qubits: Optional[Sequence[Any]]) -> int:
        """
        Help omit calibration results that not in used qubit list.

        :param i: index
        :type i: int
        :param qubits: used qubit list
        :type qubits: Sequence[Any]
        :return: omitation related value
        :rtype: int
        """
        name = "{:0" + str(len(self.cal_qubits)) + "b}"  # type: ignore
        lisbs = [int(x) for x in name.format(i)]

        vomit = 0
        for k in list(filter(lambda x: x not in qubits, self.cal_qubits)):  # type: ignore
            vomit += lisbs[self.cal_qubits.index(k)]  # type: ignore

        return vomit

    def newrange(self, m: int, qubits: Optional[Sequence[Any]]) -> int:
        """
        Rerange the order according to used qubit list.

        :param m: index
        :type m: int
        :param qubits: used qubit list
        :type qubits: Sequence[Any]
        :return: new index
        :rtype: int
        """
        # sorted_index = sorted(
        #     range(len(qubits)), key=lambda k: qubits[k]  # type: ignore
        # )
        sorted_index = []
        qubits1 = sorted(qubits)  # type: ignore
        for i in qubits:  # type: ignore
            sorted_index.append(qubits1.index(i))

        name = "{:0" + str(len(qubits)) + "b}"  # type: ignore
        lisbs = [int(x) for x in name.format(m)]
        lisbs2 = [lisbs[i] for i in sorted_index]

        indexstr = ""
        for i in lisbs2:
            indexstr += str(i)
        return int(indexstr, 2)

    def get_matrix(self, qubits: Optional[Sequence[Any]] = None) -> Tensor:
        """
        Calculate cal_matrix according to use qubit list.

        :param qubits: used qubit list, defaults to None
        :type qubits: Sequence[Any], optional
        :return: cal_matrix
        :rtype: Tensor
        """

        if qubits is None:
            if self.use_qubits is not None:
                qubits = self.use_qubits
            else:
                qubits = self.cal_qubits

        if self.local is False:
            calmatrix = np.zeros((2 ** len(qubits), 2 ** len(qubits)))

            m = 0
            for i, count in enumerate(self.global_cal):
                vv = self.ubs(i, qubits)

                if vv == 0:
                    marginal = marginal_count(count, qubits)
                    for s in marginal:
                        calmatrix[int(s, 2)][self.newrange(m, qubits)] = (
                            marginal[s] / self.cal_shots
                        )
                    m += 1
            self.calmatrix = calmatrix
            return calmatrix

        # self.local = True
        calmatrix = self.single_qubit_cals[qubits[0]]  # type: ignore
        for i in range(1, len(qubits)):  # type: ignore
            calmatrix = np.kron(calmatrix, self.single_qubit_cals[qubits[i]])  # type: ignore
        self.calmatrix = calmatrix  # type: ignore
        return calmatrix

    def _form_cals(self, qubits):  # type: ignore
        qubits = np.asarray(qubits, dtype=int)
        cals = np.zeros(4 * qubits.shape[0], dtype=float)

        # Reverse index qubits for easier indexing later
        for kk, qubit in enumerate(qubits[::-1]):
            cals[4 * kk : 4 * kk + 4] = self.single_qubit_cals[qubit].ravel()  # type: ignore
        return cals

    def local_miti_readout_circ(self) -> List[Circuit]:
        """
        Generate circuits for local calibration.

        :return: circuit list
        :rtype: List[Circuit]
        """
        # TODO(@yutuer): Note on qubit mapping
        miticirc = []
        c = Circuit(max(self.cal_qubits) + 1)  # type: ignore
        miticirc.append(c)
        c = Circuit(max(self.cal_qubits) + 1)  # type: ignore
        for i in self.cal_qubits:  # type: ignore
            c.X(i)  # type: ignore
        miticirc.append(c)
        return miticirc

    def local_miti_readout_circ_by_mask(self, bsl: List[str]) -> List[Circuit]:
        cs = []
        n = max(self.cal_qubits) + 1  # type: ignore
        for bs in bsl:
            c = Circuit(n)
            for j, i in enumerate(bs):
                if i == "1":
                    c.X(j)  # type: ignore
            cs.append(c)
        return cs

    def global_miti_readout_circ(self) -> List[Circuit]:
        """
         Generate circuits for global calibration.

        :return: circuit list
        :rtype: List[Circuit]
        """
        miticirc = []
        for i in range(2 ** len(self.cal_qubits)):  # type: ignore
            name = "{:0" + str(len(self.cal_qubits)) + "b}"  # type: ignore
            lisbs = [int(x) for x in name.format(i)]
            c = Circuit(max(self.cal_qubits) + 1)  # type: ignore
            for k in range(len(self.cal_qubits)):  # type: ignore
                if lisbs[k] == 1:
                    c.X(self.cal_qubits[k])  # type: ignore
            miticirc.append(c)
        return miticirc

    def cals_from_api(
        self, qubits: Union[int, List[int]], device: Optional[str] = None
    ) -> None:
        """
        Get local calibriation matrix from cloud API from tc supported providers

        :param qubits: list of physical qubits to be calibriated. When given as
            an ``int``, it is the *number* of qubits calibrated (qubits
            ``0..n-1``), not a single qubit id
        :type qubits: Union[int, List[int]]
        :param device: the device str to qurey for the info, defaults to None
        :type device: Optional[str], optional
        """
        if device is None and self.devstr is None:
            raise ValueError("device argument cannot be None")
        if device is None:
            device = self.devstr.split("?")[0]  # type: ignore

        if isinstance(qubits, int):
            qubits = list(range(qubits))

        self.cal_qubits = qubits  # type: ignore
        self.local = True  # type: ignore
        self.single_qubit_cals = [None] * (max(self.cal_qubits) + 1)  # type: ignore

        from ..cloud.apis import list_properties

        pro = list_properties(device)

        for q in qubits:
            error01 = pro["bits"][q].get("ReadoutF0Err")
            error10 = pro["bits"][q].get("ReadoutF1Err")
            if error01 is None or error10 is None:
                raise ValueError("No readout error of qubit %s from %s" % (q, device))
            readout_single = np.array(
                [
                    [1 - error01, error10],
                    [error01, 1 - error10],
                ]
            )
            self.single_qubit_cals[q] = readout_single  # type: ignore
            # only works in zero based qubit information

    def cals_from_system(
        self,
        qubits: Union[int, List[int]],
        shots: int = 8192,
        method: str = "local",
        masks: Optional[List[str]] = None,
    ) -> None:
        """
        Get calibrattion information from system.

        :param qubits: calibration qubit list (physical qubits on device)
        :type qubits: Sequence[Any]
        :param shots: shots used for runing the circuit, defaults to 8192
        :type shots: int, optional
        :param method: calibration method, defaults to "local", it can also be "global"
        :type method: str, optional
        """
        if not is_sequence(qubits):
            qubits = list(range(qubits))  # type: ignore
        qubits = sorted(qubits)  # type: ignore
        self.cal_qubits = qubits  # type: ignore
        self.cal_shots = shots

        if method == "local":
            self.local = True  # type: ignore
            if masks is None:
                miticirc = self.local_miti_readout_circ()
                lbsall = self.execute_fun(miticirc, self.cal_shots)
                lbs = [marginal_count(i, self.cal_qubits) for i in lbsall]  # type: ignore

                self.single_qubit_cals = [None] * (max(self.cal_qubits) + 1)  # type: ignore
                for i in range(len(self.cal_qubits)):  # type: ignore
                    error00 = 0
                    for s in lbs[0]:
                        if s[i] == "0":
                            error00 = error00 + lbs[0][s] / self.cal_shots  # type: ignore

                    error10 = 0
                    for s in lbs[1]:
                        if s[i] == "0":
                            error10 = error10 + lbs[1][s] / self.cal_shots  # type: ignore

                    readout_single = np.array(
                        [
                            [error00, error10],
                            [1 - error00, 1 - error10],
                        ]
                    )
                    self.single_qubit_cals[self.cal_qubits[i]] = readout_single  # type: ignore

            else:
                miticirc = self.local_miti_readout_circ_by_mask(masks)
                lbsall = self.execute_fun(miticirc, self.cal_shots)
                # lbs = [marginal_count(i, self.cal_qubits) for i in lbsall]  # type: ignore
                self.single_qubit_cals = [None] * (max(self.cal_qubits) + 1)  # type: ignore
                for i in self.cal_qubits:  # type: ignore
                    error00n = 0
                    error00d = 0
                    error11n = 0
                    error11d = 0
                    for j, bs in enumerate(lbsall):
                        ans = masks[j][i]
                        if ans == "0":
                            error00d += self.cal_shots
                        else:  # ans == "1"
                            error11d += self.cal_shots
                        for s in bs:
                            if s[i] == ans and ans == "0":
                                error00n += bs[s]
                            elif s[i] == ans and ans == "1":
                                error11n += bs[s]

                    if error00d == 0 or error11d == 0:
                        missing = "0" if error00d == 0 else "1"
                        raise ValueError(
                            f"Qubit {i} is never prepared in basis state "
                            f"'{missing}' across the supplied masks; cannot "
                            f"calibrate its readout error. Provide masks that "
                            f"cover both '0' and '1' for every calibrated qubit."
                        )
                    readout_single = np.array(
                        [
                            [error00n / error00d, 1 - error11n / error11d],
                            [1 - error00n / error00d, error11n / error11d],
                        ]
                    )
                    self.single_qubit_cals[i] = readout_single  # type: ignore

        elif method == "global":
            self.local = False  # type: ignore
            miticirc = self.global_miti_readout_circ()
            lbsall = self.execute_fun(miticirc, self.cal_shots)
            self.global_cal = lbsall

        else:
            raise ValueError("Unrecognized `miti_method`: %s" % method)

    @staticmethod
    def _project_simplex(v: Any) -> Any:
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, len(v) + 1)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(v - theta, 0.0)

    def _apply_local_cals(
        self, vec: Any, *, transpose: bool = False, inverse: bool = False
    ) -> Any:
        qubits = self.use_qubits if self.use_qubits is not None else self.cal_qubits
        arr = vec.reshape([2] * len(qubits) + list(vec.shape[1:]))  # type: ignore[arg-type]
        for axis, qubit in enumerate(qubits):  # type: ignore[var-annotated, arg-type]
            mat = self.single_qubit_cals[qubit]  # type: ignore[index]
            if inverse:
                mat = np.linalg.inv(mat)
            elif transpose:
                mat = mat.T
            arr = np.tensordot(mat, arr, axes=([1], [axis]))
            arr = np.moveaxis(arr, 0, axis)
        return arr.reshape(vec.shape)

    def _solve_square(
        self,
        p_noisy: Any,
        apply_c: Callable[[Any], Any],
        apply_ct: Callable[[Any], Any],
        lip: float,
        max_iterations: int = _SQUARE_MAX_ITERATIONS,
    ) -> Any:
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        step = 1.0 / max(lip, _SQUARE_MIN_LIPSCHITZ)
        x = np.clip(p_noisy, 0.0, None)
        total = float(np.sum(x))
        x = x / total if total > 0 else np.full_like(x, 1.0 / len(x))
        residual = apply_c(x) - p_noisy
        if np.linalg.norm(residual, ord=np.inf) <= np.finfo(x.dtype).eps:
            return x
        grad = apply_ct(residual)
        # The simplex duality gap bounds the remaining least-squares objective error.
        tolerance = min(
            _SQUARE_ABSOLUTE_TOL, _SQUARE_RELATIVE_TOL * float(x @ (grad - grad.min()))
        )
        y, t = x, 1.0
        for iteration in range(max_iterations):
            if iteration:
                grad = apply_ct(apply_c(y) - p_noisy)
            x_next = self._project_simplex(y - step * grad)
            if (
                np.linalg.norm(x_next - x, ord=np.inf) <= _SQUARE_ABSOLUTE_TOL
                or iteration + 1 == max_iterations
            ):
                grad_next = apply_ct(apply_c(x_next) - p_noisy)
                vertex = np.argmin(grad_next)
                gap = float(x_next @ (grad_next - grad_next[vertex]))
                if gap <= tolerance:
                    break
                if iteration + 1 == max_iterations:
                    warnings.warn(
                        f"Readout least squares reached {max_iterations} iterations "
                        f"with simplex duality gap {gap:.3g} (target {tolerance:.3g})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break
                # A short projected step can hide a nearly flat feasible direction.
                # Minimize the quadratic along the segment to the best simplex vertex.
                direction = -x_next.copy()
                direction[vertex] += 1.0
                delta = apply_c(direction)
                curvature = float(delta @ delta)
                if curvature > 0.0:
                    x = x_next + min(1.0, gap / curvature) * direction
                    y, t = x, 1.0
                    continue
            if np.dot(y - x_next, x_next - x) > 0.0:
                t = 1.0
                y = x_next
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                y = x_next + ((t - 1.0) / t_next) * (x_next - x)
                t = t_next
            x = x_next
        return x_next

    def mitigate_probability(
        self, probability_noise: Tensor, method: str = "inverse"
    ) -> Tensor:
        """
        Get the mitigated probability.

        :param probability_noise: probability of raw count
        :type probability_noise: Tensor
        :param method: mitigation methods, defaults to "inverse", it can also be "square"
        :type method: str, optional
        :return: mitigated probability
        :rtype: Tensor
        """
        if method == "inverse" and self.local is not False:
            probability = np.asarray(probability_noise)
            if probability.ndim > 1:
                probability = np.moveaxis(probability, -2, 0)
            probability = self._apply_local_cals(probability, inverse=True)
            if probability.ndim > 1:
                probability = np.moveaxis(probability, 0, -2)
            return probability
        if method == "inverse":
            calmatrix = self.get_matrix()
            probability_cali = np.linalg.solve(calmatrix, probability_noise)
        else:  # method="square"
            p_noisy = np.asarray(probability_noise, dtype=np.float64).reshape(-1)
            if self.local is not False:
                qubits = (
                    self.use_qubits if self.use_qubits is not None else self.cal_qubits
                )
                lip = 1.0
                for q in qubits:  # type: ignore[attr-defined]
                    lip *= float(np.linalg.norm(self.single_qubit_cals[q], 2)) ** 2  # type: ignore[index]

                def apply_c(v: Any) -> Any:
                    return self._apply_local_cals(v, transpose=False)

                def apply_ct(r: Any) -> Any:
                    return self._apply_local_cals(r, transpose=True)

            else:
                calmatrix = np.asarray(self.get_matrix(), dtype=np.float64)
                lip = float(np.linalg.norm(calmatrix, 2) ** 2)

                def apply_c(v: Any) -> Any:
                    return calmatrix @ v

                def apply_ct(r: Any) -> Any:
                    return calmatrix.T @ r

            probability_cali = self._solve_square(p_noisy, apply_c, apply_ct, lip)
        return probability_cali

    def apply_readout_mitigation(
        self, raw_count: ct, method: str = "inverse"
    ) -> Dict[str, float]:
        """
        Main readout mitigation program for method="inverse" or "square"

        :param raw_count: the raw count
        :type raw_count: ct
        :param method: mitigation method, defaults to "inverse"
        :type method: str, optional
        :return: mitigated quasi-counts (mitigated probabilities × shots);
            values can be non-integer and negative
        :rtype: Dict[str, float]
        """
        probability = count2vec(raw_count)
        shots = sum([v for k, v in raw_count.items()])
        probability = self.mitigate_probability(probability, method=method)
        probability = probability * shots
        return vec2count(probability, prune=True)  # type: ignore[return-value]

    def mapping_preprocess(
        self,
        counts: ct,
        qubits: Sequence[int],
        positional_logical_mapping: Optional[Dict[int, int]] = None,
        logical_physical_mapping: Optional[Dict[int, int]] = None,
    ) -> ct:
        """
        Preprocessing to deal with qubit mapping, including positional_logical_mapping and
        logical_physical_mapping. Return self.use_qubits(physical) and corresponding counts.

        :param counts: raw_counts on positional_qubits
        :type counts: ct
        :param qubits: user-defined logical qubits to show final mitted results
        :type qubits: Sequence[int]
        :param positional_logical_mapping: positional_logical_mapping, defaults to None.
        :type positional_logical_mapping: Optional[Dict[int, int]], optional
        :param logical_physical_mapping: logical_physical_mapping, defaults to None
        :type logical_physical_mapping: Optional[Dict[int, int]], optional
        :return: counts on self.use_qubit(physical)
        :rtype: ct
        """
        # counts [0,1,2] / logic_qubit(circuit,meas) [3,4,6] / physic_qubit [2,8,6]
        # / use_logic_qubits [4,3] / cal_qubits[0-8]
        # input: counts [0,1,2], use_logical_qubits [4,3],  logic_physic_mapping {3:2,4:8,6:6},
        # input: position_logical_mapping{0:3,1:4,2:6}
        # self.use_qubits(physic)[8,2]
        # use_position_qubits [1,0]
        # counts = marginal_count(counts[0,1,2], [1,0])  corresponds to self.use_qubits(physic)

        if not is_sequence(qubits):
            qubits = list(range(qubits))  # type: ignore

        if positional_logical_mapping is None:
            use_position_qubits = qubits
        else:
            logical_positional_mapping = {
                v: k for k, v in positional_logical_mapping.items()
            }
            if len(logical_positional_mapping) < len(positional_logical_mapping):
                raise ValueError(
                    "Readout mitigation does not support a qubit measured more than "
                    "once, got positional_logical_mapping %s"
                    % positional_logical_mapping
                )
            use_position_qubits = [logical_positional_mapping[lq] for lq in qubits]

        if logical_physical_mapping is None:
            self.use_qubits = qubits  # type: ignore
        else:
            self.use_qubits = [logical_physical_mapping[lq] for lq in qubits]  # type: ignore

        counts = marginal_count(counts, use_position_qubits)

        if not set(self.use_qubits).issubset(set(self.cal_qubits)):  # type: ignore
            missing = sorted(set(self.use_qubits) - set(self.cal_qubits))  # type: ignore
            raise ValueError(
                f"The qubit list used in calculation must be included in the "
                f"calibration qubit list: missing qubits {missing}, "
                f"calibration qubits={sorted(set(self.cal_qubits))}."  # type: ignore
            )

        return counts

    def apply_correction(
        self,
        counts: ct,
        qubits: Sequence[int],
        positional_logical_mapping: Optional[Dict[int, int]] = None,
        logical_physical_mapping: Optional[Dict[int, int]] = None,
        distance: Optional[int] = None,
        method: str = "constrained_least_square",
        max_iter: int = 25,
        tol: float = 1e-5,
        return_mitigation_overhead: bool = False,
        details: bool = False,
    ) -> ct:
        """
        Main readout mitigation program for all methods.

        :param counts: raw count
        :type counts: ct
        :param qubits: user-defined logical qubits to show final mitted results
        :type qubits: Sequence[int]
        :param positional_logical_mapping: positional_logical_mapping, defaults to None.
        :type positional_logical_mapping: Optional[Dict[int, int]], optional
        :param logical_physical_mapping: logical_physical_mapping, defaults to None
        :type logical_physical_mapping: Optional[Dict[int, int]], optional
        :param distance:  defaults to None
        :type distance: int, optional
        :param method: mitigation method, defaults to "square"
        :type method: str, optional
        :param max_iter: defaults to 25
        :type max_iter: int, optional
        :param tol:  defaults to 1e-5
        :type tol: float, optional
        :param return_mitigation_overhead:defaults to False
        :type return_mitigation_overhead: bool, optional
        :param details: defaults to False
        :type details: bool, optional
        :return: mitigated count
        :rtype: ct
        """
        counts = self.mapping_preprocess(
            counts=counts,
            qubits=qubits,
            positional_logical_mapping=positional_logical_mapping,
            logical_physical_mapping=logical_physical_mapping,
        )

        qubits = self.use_qubits  # type: ignore

        shots = sum([v for _, v in counts.items()])
        # methods for small system, "global" calibration only fit for those methods.
        if method in ["inverse", "pseudo_inverse"]:
            mitcounts = self.apply_readout_mitigation(counts, method="inverse")
            return sort_count(mitcounts)  # type: ignore[arg-type]
        elif method in ["square", "constrained_least_square"]:
            mitcounts = self.apply_readout_mitigation(counts, method="square")
            return sort_count(mitcounts)  # type: ignore[arg-type]
        if mthree_installed is False:
            raise ImportError(
                "To use [scalable-] related methods, please pip install mthree."
            )

        if len(counts) == 0:
            raise M3Error("Input counts is any empty dict.")
        given_list = False
        if isinstance(counts, (list, np.ndarray)):
            given_list = True
        if not given_list:
            counts = [counts]  # type: ignore

        if isinstance(qubits, dict):
            # If a mapping was given for qubits
            qubits = [list(qubits)]  # type: ignore
        elif not any(isinstance(qq, (list, tuple, np.ndarray, dict)) for qq in qubits):
            qubits = [qubits] * len(counts)  # type: ignore
        else:
            if isinstance(qubits[0], dict):
                # assuming passed a list of mappings
                qubits = [list(qu) for qu in qubits]  # type: ignore

        if len(qubits) != len(counts):
            raise M3Error("Length of counts does not match length of qubits.")

        quasi_out = []
        for idx, cnts in enumerate(counts):
            quasi_out.append(
                self._apply_correction(
                    cnts,
                    qubits=qubits[idx],
                    distance=distance,
                    method=method,
                    max_iter=max_iter,
                    tol=tol,
                    return_mitigation_overhead=return_mitigation_overhead,
                    details=details,
                )
            )

        if not given_list:
            r = quasi_out[0]
            r = sort_count(r)
            r = {k: v * shots for k, v in r.items()}
            return sort_count(r)
        mitcounts = QuasiCollection(quasi_out)
        return sort_count(mitcounts.nearest_probability_distribution())  # type: ignore

    def _apply_correction(  # type: ignore
        self,
        counts,
        qubits,
        distance=None,
        method="auto",
        max_iter=25,
        tol=1e-5,
        return_mitigation_overhead=False,
        details=False,
    ):
        if self.local is False:
            raise ValueError("M3 methods need local calibration")

        # This is needed because counts is a Counts object in Qiskit not a dict.
        counts = dict(counts)
        shots = sum(counts.values())

        # If distance is None, then assume max distance.
        num_bits = len(qubits)
        num_elems = len(counts)
        if distance is None:
            distance = num_bits

        # check if len of bitstrings does not equal number of qubits passed.
        bitstring_len = len(next(iter(counts)))
        if bitstring_len != num_bits:
            raise M3Error(
                "Bitstring length ({}) does not match".format(bitstring_len)
                + " number of qubits ({})".format(num_bits)
            )

        # Check if no cals done yet
        if self.single_qubit_cals is None:
            warnings.warn("No calibration data. Calibrating: {}".format(qubits))
            self._grab_additional_cals(qubits, method=self.cal_method)  # type: ignore

        # Check if one or more new qubits need to be calibrated.
        missing_qubits = [qq for qq in qubits if self.single_qubit_cals[qq] is None]  # type: ignore
        if any(missing_qubits):
            warnings.warn(
                "Computing missing calibrations for qubits: {}".format(missing_qubits)
            )
            self._grab_additional_cals(missing_qubits, method=self.cal_method)  # type: ignore

        if method == "M3_auto":
            import psutil

            current_free_mem = psutil.virtual_memory().available / 1024**3
            # First check if direct method can be run
            if num_elems <= self.iter_threshold and (
                (num_elems**2 + num_elems) * 8 / 1024**3 < current_free_mem / 2
            ):
                method = "M3_direct"
            else:
                method = "M3_iterative"

        if method == "M3_direct":
            st = perf_counter()
            mit_counts, col_norms, gamma = self._direct_solver(
                counts, qubits, distance, return_mitigation_overhead
            )
            dur = perf_counter() - st
            mit_counts.shots = shots
            if gamma is not None:
                mit_counts.mitigation_overhead = gamma * gamma
            if details:
                info = {"method": "direct", "time": dur, "dimension": num_elems}
                info["col_norms"] = col_norms
                return mit_counts, info
            return mit_counts

        elif method == "M3_iterative":
            iter_count = np.zeros(1, dtype=int)

            def callback(_):  # type: ignore
                iter_count[0] += 1

            if details:
                st = perf_counter()
                mit_counts, col_norms, gamma = self._matvec_solver(
                    counts,
                    qubits,
                    distance,
                    tol,
                    max_iter,
                    1,
                    callback,
                    return_mitigation_overhead,
                )
                dur = perf_counter() - st
                mit_counts.shots = shots
                if gamma is not None:
                    mit_counts.mitigation_overhead = gamma * gamma
                info = {"method": "iterative", "time": dur, "dimension": num_elems}
                info["iterations"] = iter_count[0]
                info["col_norms"] = col_norms
                return mit_counts, info
            # pylint: disable=unbalanced-tuple-unpacking
            mit_counts, gamma = self._matvec_solver(
                counts,
                qubits,
                distance,
                tol,
                max_iter,
                0,
                None,
                return_mitigation_overhead,
            )
            mit_counts.shots = shots
            if gamma is not None:
                mit_counts.mitigation_overhead = gamma * gamma
            return mit_counts

        else:
            raise M3Error("Invalid method: {}".format(method))

    def reduced_cal_matrix(self, counts, qubits, distance=None):  # type: ignore
        counts = dict(counts)
        # If distance is None, then assume max distance.
        num_bits = len(qubits)
        if distance is None:
            distance = num_bits

        # check if len of bitstrings does not equal number of qubits passed.
        bitstring_len = len(next(iter(counts)))
        if bitstring_len != num_bits:
            raise M3Error(
                "Bitstring length ({}) does not match".format(bitstring_len)
                + " number of qubits ({})".format(num_bits)
            )

        cals = self._form_cals(qubits)
        A, counts, _ = _reduced_cal_matrix(counts, cals, num_bits, distance)
        return A, counts

    def _direct_solver(  # type: ignore
        self, counts, qubits, distance=None, return_mitigation_overhead=False
    ):
        cals = self._form_cals(qubits)
        num_bits = len(qubits)
        A, sorted_counts, col_norms = _reduced_cal_matrix(
            counts, cals, num_bits, distance
        )
        vec = counts_to_vector(sorted_counts)
        LU = la.lu_factor(A, check_finite=False)
        x = la.lu_solve(LU, vec, check_finite=False)
        gamma = None
        if return_mitigation_overhead:
            gamma = ainv_onenorm_est_lu(A, LU)
        out = vector_to_quasiprobs(x, sorted_counts)
        return out, col_norms, gamma

    def _matvec_solver(  # type: ignore
        self,
        counts,
        qubits,
        distance,
        tol=1e-5,
        max_iter=25,
        details=0,
        callback=None,
        return_mitigation_overhead=False,
    ):
        cals = self._form_cals(qubits)
        M = M3MatVec(dict(counts), cals, distance)
        L = spla.LinearOperator(
            (M.num_elems, M.num_elems),
            matvec=M.matvec,
            rmatvec=M.rmatvec,
            dtype=np.float64,
        )
        diags = M.get_diagonal()

        def precond_matvec(x):  # type: ignore
            out = x / diags
            return out

        P = spla.LinearOperator((M.num_elems, M.num_elems), precond_matvec)
        vec = counts_to_vector(M.sorted_counts)
        if int(scipy.__version__.split(".")[1]) >= 14:
            # API change since scipy 1.14
            out, error = spla.gmres(
                L, vec, rtol=tol, atol=tol, maxiter=max_iter, M=P, callback=callback
            )
        else:
            out, error = spla.gmres(
                L, vec, tol=tol, atol=tol, maxiter=max_iter, M=P, callback=callback
            )
        if error:
            raise M3Error("GMRES did not converge: {}".format(error))

        gamma = None
        if return_mitigation_overhead:
            gamma = ainv_onenorm_est_iter(M, tol=tol, max_iter=max_iter)

        quasi = vector_to_quasiprobs(out, M.sorted_counts)
        if details:
            return quasi, M.get_col_norms(), gamma
        return quasi, gamma

    def expectation(
        self,
        counts: ct,
        z: Optional[Sequence[int]] = None,
        diagonal_op: Optional[Tensor] = None,
        positional_logical_mapping: Optional[Dict[int, int]] = None,
        logical_physical_mapping: Optional[Dict[int, int]] = None,
        method: str = "constrained_least_square",
    ) -> float:
        """
        Calculate expectation value after readout error mitigation

        :param counts: raw counts
        :type counts: ct
        :param z: if defaults as None, then ``diagonal_op`` must be set
            a list of qubit that we measure Z op on
        :type z: Optional[Sequence[int]]
        :param diagonal_op: shape [n, 2], explicitly indicate the diagonal op on each qubit
            eg. [1, -1] for z [1, 1] for I, etc.
        :type diagonal_op: Tensor
        :param positional_logical_mapping: positional_logical_mapping, defaults to None.
        :type positional_logical_mapping: Optional[Dict[int, int]], optional
        :param logical_physical_mapping: logical_physical_mapping, defaults to None
        :type logical_physical_mapping: Optional[Dict[int, int]], optional
        :param method: readout mitigation method, defaults to "constrained_least_square"
        :type method: str, optional
        :return: expectation value after readout error mitigation
        :rtype: float
        """
        # https://arxiv.org/pdf/2006.14044.pdf

        # count[0,1,2], logical[3,4,5], physic[6,7,8], z=[4,5](logical)
        # z1=[1,2](position), z=[7,8] (physic)
        # diagonal_op [i6 z7 z8 ]

        n = len(list(counts.keys())[0])

        if positional_logical_mapping is None:
            logical_qubits = list(range(n))
        else:
            logical_qubits = [positional_logical_mapping[pq] for pq in range(n)]
        if logical_physical_mapping is None:
            physical_qubits = logical_qubits
        else:
            physical_qubits = [logical_physical_mapping[i] for i in logical_qubits]

        if z is None:
            z1 = None
            if diagonal_op is None:
                raise ValueError("One of `z` and `diagonal_op` must be set")
        else:
            z1 = [logical_qubits.index(i) for i in z]

        if self.local is True:
            inv_single_qubit_cals = []
            for i in physical_qubits:
                inv_single_qubit_cals.append(np.linalg.pinv(self.single_qubit_cals[i]))

            if z is None:
                diagonal_op = [
                    diagonal_op[i] @ inv_single_qubit_cals[i] for i in range(n)
                ]
            else:
                diagonal_op = [
                    (
                        [1, -1] @ inv_single_qubit_cals[i]
                        if i in z1
                        else [1, 1] @ inv_single_qubit_cals[i]
                    )
                    for i in range(n)
                ]

            mit_value = expectation(counts, diagonal_op=diagonal_op)

        else:
            mit_count = self.apply_correction(
                counts,
                qubits=logical_qubits,
                positional_logical_mapping=positional_logical_mapping,
                logical_physical_mapping=logical_physical_mapping,
                method=method,
            )

            mit_value = expectation(mit_count, z1, diagonal_op)

        return mit_value
