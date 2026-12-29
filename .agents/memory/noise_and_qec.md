# Noise and QEC

Use this file for noise APIs, detector sampling, and stabilizer/QEC workflows.

## Noise API rules

- `circuit_with_noise(...)` applies gate noise but not readout error automatically; pass `readout_error=noise_conf.readout_error` when sampling if readout confusion is part of the experiment.
- `NoiseConf.add_noise("readout", ...)` expects per-qubit probabilities of the form `[p(0|0), p(1|1)]`, not a full confusion matrix.
- Prefer `Circuit.expectation(..., noise_conf=..., nmc=...)` when the noisy expectation API already covers the use case.
- `thermalrelaxationchannel` is a single-qubit channel. Do not attach it directly to multi-qubit gates without building a compatible multi-qubit noise model.

## Stabilizer and detector sampling

- For repeated noisy QEC trials, embed stochastic channels in the circuit and call `sample_detectors(shots=N)` once.
- Do not emulate repeated trials by rebuilding circuits with explicit sampled Pauli gates; that produces one deterministic error pattern copied across shots.
- Detector sampling on dense `Circuit` uses trajectory semantics (`allow_state=False`): each shot consumes its own randomness in circuit order. Do not substitute averaged `DMCircuit` evolution when detector statistics depend on per-shot stochastic history.
- If the same measurement record feeds multiple detectors, the detector tensor network must insert an explicit classical fan-out `CopyNode`. A single `tn.Edge` cannot be connected into multiple detector parity branches directly.
- In dense detector tensor-network semantics, `measure_instruction` is a 5-leg copy tensor (ket/bra in, ket/bra out, record): the line is dephased and stays open, so later gates, noise and measurements act on the measured state without `reset_instruction`; the trajectory path collapses with `cond_measurement` and goes on likewise.
- `detector_instruction(...)` and `observable_instruction(...)` index the absolute measurement record with zero-based positions, not Stim-style negative `rec(...)` offsets.
- In dense simulation, measurement records are numbered by the order of the measurement instructions in every sampling path; `record_index` is the classical bit for export (`to_qiskit`, cloud results) and may be permuted or sparse after `from_qiskit`, so never use it as the simulator record id.
- `measure_instruction(..., p=...)` is a readout flip of the record only (a 2x2 confusion node on the record leg, or an extra status draw right after the measurement in trajectories). With measure-without-reset semantics an X error before the measurement is not equivalent, since the flipped state keeps evolving.
- Keep the `nonlocal` record counter in `_build_detector_tn_from_qir`: TensorFlow autograph skips such a function with all its calls, otherwise the first `jit` of detector probabilities takes about 20% longer.
- Use `sample_measurements` for raw readout and `sample_detectors` when the QIR includes detector or observable annotations.

## Channels in the QIR of a trajectory

- An entry of a noise channel in `Circuit` has the same fields as in `DMCircuit`, i.e. only the definition of the channel. The gate drawn from it is only in the tensor network, since its probabilities depend on the state: `copy`, `append`, JSON, detector sampling and `circuit_with_noise` draw the channel again by `_apply_channel`.
- `general_kraus`, `unitary_kraus` and `cond_measurement` called directly on `Circuit` return the outcome, which later gates may depend on, and are recorded as the drawn gate. Replaying it after a channel that is drawn differently can give an unnormalized or zero state.

## Leakage

- `leakage=True` is a qubit circuit with one more level, while `dim=3` is a qutrit circuit: `h` is the qubit gate in the former. Qubit gates and channels are embedded so that they act trivially when any of their qubits is leaked; operators given on three levels are applied as they are.
- Qubit observables are padded with 0 on the leaked level, not with 1 as gates are: leaked qubits contribute 0 to expectations, also in `sample_expectation_ps`.
- Exact detector probabilities use 5 instead of 9 components for each qubit, which is exact only without coherence between the leaked and the qubit levels. A new operation that keeps this property must be allowed in `_build_leakage_tn`, any other operation falls back to the full network.
- Do not reuse ancilla qubits by hand to save memory: a reset ends the line of the qubit in the network. This is lost with nonzero `leaked` in `reset_instruction`, which connects the qubit before and after the reset.
- In trajectories with leakage the line is cut after each measurement and reset, where the level is known. `status` takes one number for each measurement, reset and channel, and one more for a noisy readout.

## Post-selection workflow

- Run the full syndrome and decode pipeline for all shots, then post-select with a detector mask afterward.
- For CSS-style deterministic reference circuits, raw detector samples are usually already the signal of interest and do not need extra reference-sample correction.
