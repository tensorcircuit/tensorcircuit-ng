# Change Log

## Unreleased

### Added

- Add `tc.backends.register_backend` to register external backends and their tensor modules without mutating internal registries.

- Add `tc.cloud.apis.set_compiler` to compile cloud tasks with an external compiler instead of qiskit, for now on LQCloud.

- Add the backend method `sparse_dense_trace` for the trace of a sparse matrix times a dense matrix.

- Add backend methods `unstack` and `unstack_scalars`; splitting parameters once with `unstack_scalars` instead of indexing them at every gate can accelerate JAX jit compilation.

- Add the opt-in `diagonal_method="walsh"` to `tc.quantum.PauliStringSum2MVP` for building the Z/I diagonal.

- `torch_interface` now supports `torch.func` transforms (`grad`, `vmap`, `jacrev`, `jacfwd`, `hessian`, ...), higher-order derivatives and pytree arguments. It requires PyTorch 2.0 or above, and 2.4 or above for forward mode.

- Add `leakage=True` to `Circuit` and `DMCircuit` for qubits with an extra leaked level, with the channels `leakage`, `pairleakage` and `leakedphase` and the option `leaked` of `measure_instruction` and `reset_instruction`.

- Readout error `p` of `measure_instruction` can be two numbers for the outcomes 0 and 1 and a traced tensor, and is differentiable in `detector_probabilities` and `outcome_probability`.

- `NoiseConf.add_noise` accepts `"measure"` and `"reset"` to add noise after these instructions.

### Changed

- `tc.cite()` and the docs now cite the published TensorCircuit-NG whitepaper, Quantum Sci. Technol. 11, 0450h4 (2026).

- Readout mitigation with `method="square"` now uses a projected least-squares solver and warns if the iteration limit is reached before its simplex optimality criterion.

- `copy`, `append`, `prepend` and JSON of `Circuit` now keep noise channels, which were dropped, and draw them again. The QIR of `Circuit` has only the channel, as that of `DMCircuit`, without the drawn gate.

- `simple_compile`, `qiskit_compile` and the error mitigation methods now raise an error for noise channels and `leakage=True`, which are only for simulation. Noise channels were silently dropped.

### Fixed

- `count2vec` now adds counts for qudit labels that differ only in case.

- `sample_detector` and `sample_measurements` of `Circuit` now draw every noise channel independently for each shot and control it by `seed` and `status`. Non-Pauli channels such as `amplitudedamping` shared one draw in a batch or raised an error with JAX; `status` now takes one number for each channel.

- `circuit_with_noise` now keeps measurements, resets, detectors and existing noise channels of the circuit, and works with `diagonal`, `rzm` and `cmz`. `NoiseConf.channel_count` and `status` include the existing channels.

- `expectation_noisfy` and `sample_expectation_ps_noisfy` no longer ignore the noise of a `NoiseConf` that only uses `add_noise_by_condition`.

- Detector probabilities with TensorFlow no longer fail when a two-qubit channel is followed by another gate and a measurement.

- Detector probabilities and samples that are rebuilt from the recorded operations raise an error after `post_select` and `apply_superoperator`, which were silently dropped.

- `general_kraus` and `cond_measurement` of `DMCircuit` are now recorded, so that `copy`, `append` and detector probabilities no longer drop them.

- Handle dense-first `trace_product` calls with JAX BCSR and TensorFlow SparseTensor operands for floating-point and complex products.

- `xygate`, `yxgate`, `yzgate` and `zygate` in `tensorcircuit.applications.layers` (and their layers) now rotate by exp(-iθP/2) like the other two-qubit Pauli gates; they used the opposite angle.

- `tc.quantum.heisenberg_hamiltonian` now scales bond couplings by the graph edge `weight`, as `heisenberg_measurements` does.

- `heisenberg_measurements` now defaults missing edge weights to 1.

- `tc.experimental.parameter_shift_grad` and `parameter_shift_grad_v2` now work when `argnums` does not start at 0 or is not in increasing order, such as `argnums=1`; they raised `IndexError` or differentiated the wrong argument.

- Fixed Qiskit import for `CCZ`, open-control `CU`, and composite gates like `custom`.

- `torch_interface` with the TensorFlow backend no longer fails on `float64` scalar outputs, or aborts on sliced inputs with `enable_dlpack=True`.

- Speed up JAX jit compilation of circuits with many rotation gates, whose real angles are no longer evaluated by complex functions.

- Readout mitigation with the M3 methods supports mthree 2.8 and later.

- Parameter expressions of Qiskit 2 circuits can be translated under `jit` of the TensorFlow backend.

## v1.11.0

### Changed

- **Migration:** cloud `set_token` keeps tokens in the current process unless `cached=True`. Tokens are looked up from `set_token`, then `TC_TOKEN_<PROVIDER>`, then the auth file; the generic `TC_TOKEN` is no longer read.

- **Migration:** paid cloud submissions are sent once instead of retried, raising `tc.cloud.utils.SubmissionUnknown` if the tasks may have been accepted and `SubmissionRejected` if rejected.

- **Migration:** the `local` cloud provider returns only the measured bits, like hardware providers.

- **Migration:** cloud provider modules are imported on first use, so use `import tensorcircuit.cloud.tencent` before `tc.cloud.tencent`. Provider APIs that are not implemented raise `NotImplementedError`.

- **Migration:** `cloud.wrapper.batch_expectation_ps` mitigates readout errors with the device properties of the measured qubits by default; `readout_cals="system"` runs the calibration circuits on each call instead of caching them on the device.

- `cloud.wrapper.batch_expectation_ps` greedily groups qubit-wise commuting Pauli strings and measures each group with one circuit, e.g. two circuits instead of one per term for an Ising Hamiltonian; `shots` now counts per group.

- Compute pure-state entanglement entropy, mutual information and anti-flatness on the smaller subsystem, which slightly changes entropy values.

- `aslinearoperator` keeps JAX sparse matrices as BCOO on accelerators.

- Mark `tensorcircuit.results.qem` and the CuPy backend as experimental with `tc.utils.ExperimentalWarning`.

- Generic `jacfwd`, `jacrev` and `hessian` differentiate only the selected arguments; TensorFlow `jvp` returns zero tangents instead of `None` for disconnected outputs.

### Added

- Add `DMCircuit2.apply_superoperator` to apply a channel given as a superoperator.

- Add `tc.timeevol.mesolve` for differentiable Lindblad evolution of dense density matrices on JAX with diffrax, including Hermitian `LinearOperator` Hamiltonians and user-defined vectorized generators through `mode="raw"`. Add `tc.quantum.Lindblad2PauliStringSum` to translate Pauli Hamiltonians and jumps, each represented as `(structures, weights)`, for use with `PauliStringSum2MVP`. The diffrax ODE solvers also accept `dtmax` to bound the internal step size and `jump_ts` for known discontinuities.

- Add `delay_instruction(*index, duration, unit="ns")` for idling qubits, stored in nanoseconds, with no effect on simulation. `to_qiskit` and `from_qiskit` convert it from and to the qiskit `Delay` in SI units; a `Delay` in `dt` is skipped with a warning. `to_openqasm` raises on delays, since OpenQASM 2 cannot hold their unit. The `lqcloud` provider sends it as the native `delay`, and `properties_to_target` supports it.

- `to_qir(enable_instruction=True)` returns the gates and instructions in time order, which `from_qir`, `append_from_qir` and `qir2qiskit` accept.

- Add the LQCloud (逻辑比特) cloud provider `lqcloud`, compiling circuits locally to native gates, with native batch submission and `batch_expectation_ps`; install the `lqcloud` SDK separately.

- Add the Qboson (玻色量子) cloud provider `qboson`, running Ising problems `source=J` or `source={"J": J, "h": h}` on the coherent Ising machine `qboson::cim` and returning low energy spin configurations as bitstrings; install the `kaiwu` SDK separately.

- Add noise aware layout by default for the `lqcloud` provider and `batch_expectation_ps`, via `compiler.qiskit_compiler.properties_to_target` and `DefaultCompiler(properties=...)`; qubits and couplers of unknown errors are not used.

- Add mid-circuit and repeated measurements and resets to the `lqcloud` provider, each measurement to its own classical bit, the measured qubit going on without reset unless a `reset_instruction` is given, with `x21` added after the two-state readout; pass other SDK options, e.g. `dynamic_decoupling`, by `run_options`.

- Add `qiskit_compile` and `DefaultCompiler` of a `SymbolCircuit` with free symbols into a `SymbolCircuit` on the compiled qubits, the symbols kept in the compiled gates, so that a variational circuit is compiled once, e.g. with the noise aware `target` of a device, and each binding by `to_circuit` is submitted with `compiling=False` on the same qubits.

- Add `params` and `info` to `cloud.wrapper.batch_expectation_ps`: a `SymbolCircuit` is compiled once and bound by each of `params`, all submitted together, e.g. for the parameter shift gradient, and a circuit compiled beforehand with its `info` is not compiled again, keeping its layout over the iterations of a variational algorithm. `qiskit2tc` binds qiskit parameters to sympy symbols with `circuit_constructor=SymbolCircuit`, and `properties_to_target` compiles to the `native_gates` of the properties by default. See `examples/cloud_parameter_shift_vqe.py`.

- Add `variants` to `cloud.wrapper.batch_expectation_ps`, expanding each measurement circuit into variants submitted in one batch, with the results on the last axes; with `device=None` and the compiled circuit's `info`, the same variants are simulated exactly. Add the error mitigation methods `Twirl`, `CDR`, `Fold` and `Chain` in `results.qem.mitigators` for it, each with `expand` and `combine(values, ideal)`, e.g. twirling and rescaling each Pauli string by training circuits with perturbed `rz` angles. `rc_circuit` accepts a seeded `rng`.

- Add `Circuit.sample_measurements` and `DMCircuit.sample_measurements` for the records of all measurement instructions. `sample_detector`, `detector_probabilities` and `sample_measurements` support gates, noise and measurements after a `measure_instruction` without reset, the measured qubit staying in the measured state. Measurement records follow the order of the measurement instructions in all sampling modes, not the classical bits `record_index` from `from_qiskit`.

- Add the readout flip probability `p` of `measure_instruction` and `mr_instruction` in detector and measurement sampling, flipping only the record; `stim2tc` keeps the flip probabilities of stim measurements, e.g. `M(0.01)`, which were dropped.

- Add the opt-in local cloud task store `tc.cloud.store.TaskStore`, recording each submission from intent to result and recovering uncertain submissions by `bind`.

- Add provider-independent cloud metadata in `task.details()["tensorcircuit"]`, including the `positional_logical_mapping` to physical qubits for `ReadoutMit`.

- Add JAX-native TNALG MPS gate programs, sharing JIT executables across structures, batched by `stack_gate_programs` and exported to `MPSCircuit`.

- Add `compiler.linear_route` for permutation-aware routing on a qubit chain, and the `remove_barriers` option of `qiskit_compile`.

- Add `MPSCircuit.get_fidelity()` for the weight retained by MPS truncations.

- Add `tc.templates.diagonal` for differentiable, JIT/vmap-friendly Pauli and Z-polynomial diagonals.

- Add `U1Operator.mvp` for matrix-free Pauli string sums in a U(1) subspace.

- Add backend `gather` and `csr_sparse_matrix`, and `PauliStringSum2CSR`.

- Support qudit density-matrix simulation with `tc.DMCircuit(n, dim=d)`.

- Add `cache_size` and `clear_cache()` to the contraction path cache of `OMEOptimizer`.

### Fixed

- `PyTorchBackend.dtype` spells the dtype via `str(a.dtype)` instead of `a.dtype.__str__()`, so reading the backend dtype no longer graph-breaks `torch.compile` rounds.

- Depolarizing and thermal relaxation channels work under jit and autodiff with tensor parameters.

- `thermalrelaxationchannel(..., "ByChoi")` keeps small nonzero excited-state populations.

- `DMCircuit2` channels on negative qubit indices act correctly.

- QR/RQ gradients are no longer suppressed when a diagonal entry of R is below the regularization threshold, which also fixes affected MPS gradients. The threshold is now `1e-6` in single precision and stays `1e-8` in double precision.

- `qem.rc_circuit` keeps measurement instructions, and its circuits export to qiskit >= 1.0.

- Measurement, reset and barrier instructions are kept in order by `copy`, `append`, `prepend`, `initial_mapping` and `qem` rebuilds, with the measurements of an appended circuit recorded after the existing classical bits and absolute detector indices shifted accordingly; this also fixes measurements lost by `from_qiskit` with composite gates. Detector lookbacks count the preceding measurements rather than classical bits, and `circuit_to_zx` orders the instructions of a `Circuit` as elsewhere.

- `cloud.wrapper.batch_expectation_ps` returns a real weighted sum for exact simulation with `ws`, as on a device, instead of a complex one.

- `qiskit_compile` keeps the `inputs` state.

- `Circuit.from_qiskit` preserves qubit order when importing a `HamiltonianGate` with an asymmetric generator.

- `SymbolCircuit.to_circuit` and `bind` keep the measure, reset and barrier instructions, which `SymbolCircuit.to_qiskit(enable_instruction=True)` now exports; `to_qiskit(enable_inputs=True)` raises for an `inputs` state instead of dropping it.

- `Circuit.from_qiskit` binds parameter expressions of named `Parameter`s, e.g. `rz(2 * a + 0.3)`, which raised `AttributeError`, also on qiskit 2.

- `Circuit.detector_probabilities` and detector sampling with `allow_state=True` keep the `inputs` state when the circuit has mid-circuit or repeated measurements, resets, noise or readout flips.

- The `local` cloud provider returns counts from mid-circuit measurements on qubit `Circuit` inputs, including resets and readout flips. Unwritten classical bits are zero, repeated writes use the last result, and batch submissions honor per-circuit shot counts.

- `Circuit.to_json` / `from_json` keep noise channels, diagonal and custom-named gates, measure / reset / barrier instructions and the circuit size; the JSON layout changes accordingly.

- `Circuit.from_qsim_file` interprets the mixing angle of `fs` and `fsim` gates in radians.

- Hide proxy credentials in cloud debug logs; Tencent `resubmit_task` returns a task bound to its device.

- Result bits follow the `record_index` (classical bit) of measure instructions instead of their order, in `get_positional_logical_mapping`, `qiskit_compile` and the qiskit / OpenQASM translation.

- `Circuit.from_openqasm(..., keep_measure_order=True)` preserves measurements between gates and raises `ValueError` if two measurements write to the same classical bit.

- Fix MPS truncation fidelity estimates, per-gate split overrides and `max_truncation_err`, and underflow in MPS measurement.

- Fix biased `probability_sample` for large float32 distributions (about 30% total variation at 24 qubits); external `status` may have shape `[shots, 2]` for the new two-level sampling.

- Fix correlated TensorFlow random streams for adjacent integer seeds.

- Fix finite-shot `count_vector` on JAX with `jittable=True`, `sample_bin` for int64 on TensorFlow and qudits on PyTorch, and `count_dict_bin` keys for large systems; result format conversions now share one implementation (ideas from #232, #237, #238 and #242).

- Fix contracting hyperedge networks with several open legs or no tensor, e.g., `Circuit.matrix()` with an idle qubit.

- Fix generic `jacfwd`, `jacrev` and `hessian` for negative `argnums`, and `jacrev` for outputs of different sizes.

- Fix PyTorch Jacobian and Hessian transforms, entropy gradients, complex SVD, int32 scatter indices under vmap, `PauliStringSum2COO`, `PauliStringSum2MVP` and 1D `sparse_dense_matmul`.

- Fix `experimental.qng(..., mode="rev")` on TensorFlow and PyTorch.

- Recognize traced JAX arrays in backend `is_tensor`.

- TensorFlow backend `grad` and its variants return dense tensors instead of `IndexedSlices`.

- NumPy backend `to_dense` and `PauliStringSum2Dense(..., numpy=True)` return `ndarray` instead of `matrix`; NumPy one-hot vectors respect the configured dtype.

- Pauli propagation uses the gate matrices recorded in the circuit, so renamed and inverted gates propagate correctly, and `apply_gate` accepts aliases such as `cx`.

- Preserve two-qubit depolarizing noise when sampling Stim detector trajectories.

- The ZX converter maps X to Y and Y to X for Stim's `H_XY` gate.

- Compute fidelity reliably for positive semidefinite states; `sqrtmh` always clips negative eigenvalues.

- Preserve double precision of Python scalar inputs in `time_correlation`, `resolvent_bilinear`, `zero_temperature_greens_function` and PyTorch `convert_to_tensor`.

- Remove the bias of `shadows.renyi_entropy_2` by excluding same-shot pairs; `repeat >= 2` is now required.

- Fix `spectral.fft_spectrum` for single-precision time grids and inside `tf.function`.

- Reduce memory of Qiskit translation of initial states and controlled unitaries, readout error mitigation, MPS `QuVector` export, JAX SVD backward and Krylov time correlations by avoiding dense intermediates.

- Speed up MPS sampling, Pauli string sum matrices and `U1Circuit.expectation_pss`, Clifford gates in `SparsePauliPropagationEngine`, classical-shadow expectations and finite-shot correlations, truncated free energies and Rényi entropies, and `QuOperator` network checks.

## v1.10.0

### Added

- Add `tensorcircuit.tnalg`: fixed-shape JAX MPS TEBD, one-site TDVP, and one-site DMRG with dense and Abelian block-buffer PyTree states, pure tensor Pauli-string MPO builders, checkpoints, and legacy MPS interoperability.

- Add the matrix-function and spectral foundation for reusable Krylov/SLQ, Chebyshev/KPM, and fixed-schedule Taylor calculations, with shared `KrylovConfig`, `ChebyshevConfig`, and `TaylorConfig` controls, static multi-step Chebyshev exponential actions, physical DOS/thermal/response APIs, JIT/AD-compatible query reuse, accuracy diagnostics, and documented NumPy/JAX full support plus TensorFlow non-Bessel support.

### Changed

- Unify the public time-evolution entry points with the matrix-function implementation.

### Fixed

- Match the target framework's complex gradient convention when wrapping functions between JAX and PyTorch or TensorFlow in either direction, and support noncontiguous PyTorch tensors when transferring to JAX or TensorFlow via DLPack.

- Invalidate ZX probability and sampling caches when gates or instructions are added to a `StabilizerTCircuit`.

- Preserve logical observable indices and inverted measurement results when importing Stim circuits into the ZX simulator, and apply measurement-reset readout noise only once. Measurement readout noise now flips only the recorded result instead of the post-measurement state, and `MPP(p)` keeps its readout noise.

- Honor `AnalogCircuit(mps_inputs=...)` instead of overriding the supplied state with the default all-zero input; preserve explicit dense-input precedence.

- Preserve DMRG ground-state response gradients at Lanczos breakdown using an implicit matrix-free derivative.

- Key randomized-compiling candidates by concrete gate matrix and dtype to preserve equivalence for same-named gates with different parameters, and retain reusable entries in a bounded LRU cache.

- Preserve circuit type and initial state in randomized compiling, validate Pauli insertions in execution order, and tighten candidate equivalence tolerance.

- Return marginal outcome probabilities when measuring a subset of qubits in `U1Circuit`.

- Map digital and explicitly local analog blocks in `AnalogCircuit.append`; reject permutation or embedding of global analog blocks while preserving equal-width identity mappings.

- Fix `AnalogCircuit.append` when appending a circuit to itself, which previously duplicated the first digital block into the last one.

- Correct periodic `Line1D` bond weights and support tuple/array weights. Preserve reuse of the last weight when the closing-bond weight is omitted, and reject periodic chains with fewer than two sites while preserving open single-site chains and JIT/gradient support for tensor-weight sequences. Two-site periodic chains now sum both bonds; the default coupling changes from 1 to 2.

- Preserve TensorFlow JIT and gradients for tensor-valued graph weights by avoiding symbolic tensor iteration and casting spin-glass weights to the circuit dtype.

- Preserve custom initial states and tableau gate targets in stabilizer circuit replay. Exclude historical measurements from sampled Pauli expectations and from `sample()`, which now returns only the final `nqubits` columns.

- Correct `QAOA_ansatz_for_Ising` cost evolution by doubling ZZ rotation angles so Z and ZZ terms both use the supplied Hamiltonian weights; mixer angles are unchanged.

- Preserve custom initial states and circuit types when rebuilding circuits for DD and ZNE.

- Reject mid-circuit measurement/reset instructions in the simple compiler and preserve the input circuit when relocating terminal instructions.

- Preserve TensorCircuit R/RX/RY/RZ rotations and real radian angles, including zero-imaginary complex storage, during ZX conversion instead of treating them as reset instructions.

- Fix `StabilizerTCircuit` noisy expectations under complex128 and `outcome_probability` for noisy circuits with measurement-free components.

- Normalize low-probability general Kraus trajectories without dividing by zero for impossible outcomes.

- Use general trajectory sampling for Choi-reconstructed composed noise channels, preserving trajectory normalization.

- Preserve zero-strength gradients in the optimized FGS hopping and pairing evolutions.

- Correct the norm denominator in `MPSCircuit.expectation(normalize=True)` for unnormalized states and distinct bra/ket states.

- Preserve density-matrix noise channels in `copy()`, `append()`, and `prepend()`.

- Check gate matrices before cancelling adjoint-named pairs in the simple compiler.

- Fix time ordering in `AnalogCircuit.inverse()` for time-dependent Hamiltonians.

- Fix exact-diagonalization evolution for complex Hermitian Hamiltonians.

- Align ODE scalar-time and real-initial-state handling, and align the standard and scan-based Krylov implementations at the minimum subspace dimension.

- Support complex arguments in the JAX Bessel recurrence and use the absolute time magnitude when estimating the Chebyshev expansion order.

## v1.9.1

### Fixed

- Add SymPy as a default dependency because the symbolic compiler is imported through the default package import path.

## v1.9.0

### Added

- Add `tc.gates.batched_unitary` for backend-vectorized dense gate construction.

- Add `tc.quantum.stabilizer_renyi_entropy` for FWHT-based pure-state qubit stabilizer Rényi entropy, with exact evaluation, external-status Monte Carlo sampling, and optional Monte Carlo standard-error estimates.

- Add `tc.quantum.anti_flatness` and `tc.quantum.entanglement_anti_flatness` for computing entanglement-spectrum anti-flatness from density matrices and subsystem states.

- Add `SymbolCircuit.to_circuit` support for backend tensors.

- Add `tc.compiler.lightcone_compile` for compiling a `SymbolCircuit` to the causal cone induced by a final observable's qubit support while preserving symbol bindings and returning qubit and observable-support mappings.

- Add fixed-schedule Taylor exponential action via `expm_multiply_evol` and `estimate_expm_multiply_parameters` for JIT- and AD-compatible time evolution.

- Add Tianyan cloud provider.

### Fixed

- Stabilize JAX Bessel and Chebyshev time gradients at small rescaled times, including float32 Miller-recurrence rescaling.

- Add the missing logarithm operation to the PyTorch backend for entropy calculations.

- Fix pytorch backend `softmax` and align `axis=None` to global normalization.

- Fix numpy backend `popc` to use `np.bitwise_count` on NumPy 2.0+.

- Fix cupy backend `reshape` int32 overflow for large dims (n>=31) by passing a python tuple.

- Cache the `tf.function` in tensorflow backend `to_dense` so repeated calls reuse the same traced graph.

- Allocate `zeros`/`ones`/`eye` directly in the target dtype for numpy/jax/tf backends, avoiding the default-dtype + cast round trip.

- Avoid unnecessary copy in numpy backend `cast` via `astype(copy=False)`.

- Fix `sqrtmh` dtype mismatch on pytorch backend for complex inputs by casting eigenvalues to the eigenvector dtype.

- Fix interaction between random state and jit in `Circuit.sample` (`allow_state=False`, `batch` given) path.

- Improve the efficiency of `merge_single_gates`

- Fix `s` and `t` gate inverse.

- More stable entropy in fgs.py within grad and jit.

- Fix `StabilizerCircuit.measure` when `with_prob=True`.

- Unified the subsystem specification interface across methods, `subsystem_to_trace_out`, `subsystem_to_keep`.

- `StabilizerTCircuit` caching: Split measurement sampling and detector sampling into independent cache slots.

- pytorch_backend.imag returns 0 for real tensor.

### Removed

- remove the `tng` contractor which is deprecated long ago


## v1.8.0

### Added

- Add efficient `expectation_pss` method for `U1Circuit`.

- Support MVP mode for timeevol methods.

- Add `tc.set_contractor("omeco")` as a shortcut.

### Fixed

- Fix the nonjit path for sampling when status is provided.

- Fix the interplay of complex ODE and implict solver in diffrax backend.

## v1.7.0

### Added

- Add `lobpcg` method for backends.

- Add `zx` module and `zx.StabilizerTCircuit` for Clifford + T simulation (adopted from tsim).

- Add channel support in qir.

- Add detector support for `BaseCircuit`.

- Add `stim2tc` translation in translation.py.

- Add `SymbolCircuit` class.

- Add `strip_exponent` support for `set_contractor`.

- Add support for OMECO contraction path finder.

- Add pure-Python pytree utilities for the abstract backend.

### Changed

- Replace hardcoded `np.complex128`/`np.complex64` with `cons.npdtype`/`dtypestr` in gates and translation modules, making the codebase respect `tc.set_dtype()`.

### Fixed

- Fix `numpy_backend.cast()`, `jax_backend.cast()`, and `pytorch_backend.cast()` to correctly handle Python scalar inputs.

- Fix sparse Pauli propagation aggregation, initial truncation, multi-word bit-packing, and unsupported multi-qubit gate handling.

## v1.6.0

### Added

- Add support for both JAX PRNG keys and uniform random status tensors in `parameter_shift_grad_v2`.

- Add `bitwise_and`, `bitwise_xor` methods for backends.

- Add `tc.U1Circuit` for U(1) charge conservation circuits.

- Add hyper edge support for contractor infrastructure

- Add diagonal gate hyperedge support: `c.diagonal`, `c.rzm`, `c.cmz`.

- Add `reduced_density_matrix` method for `MPSCircuit`.

- Add `reduced_density_matrix` and `entanglement_entropy` methods for `U1Circuit`.

- Add `bitwise_or`, `any`, `all` methods for backends.

- Better lightcone cancellation.

### Fixed

- Fix pauli propagation sign error for Y operator.

- Fix jax backend QR gradient bug.

- Lazy import for tensorflow and torch.

## v1.5.0

### Added

- Add `from_cirq` method for `Circuit` and `DMCircuit` to support translation from Cirq.

- Add `tc.AnalogCircuit` for digital-analog hybrid simulation.

- Add sparse matrix related methods for pytorch backend.

- Add exp and expm for torch backend.

- Add `su4` as a generic parameterized two-qubit gates.

- Add multi controller jax support for distrubuted contraction.

- Add `pauli_propagation` function for efficient approximate simulation of Pauli operators in Heisenberg picture.

- Add `zeros_like`, `ones_like`, `repeat`, `popc`, `top_k`, `lexsort` method for backends.

- Add new way for expectation: `PauliStringSum2MVP`.

- Add `tensors` for inputs of `Circuit`.

### Fixed

- Fix the breaking logic change in jax from dlpack API, dlcapsule -> tensor.

- Better torch interface for dlpack translation.

- Fix `jax_interface` for scalar output shape.

- End-to-end differentiable PauliStringSum2COO on jax backend.

- Generalize `scatter` method for backends.

## v1.4.0

### Added

- Add new module `tc.timeevol` for different types of time evolution solvers.

- Add qudit circuit support with `tc.QuditCircuit` class.

- Add `special_jv` for numpy and jax backends.

- Add `jaxy_scan` for numpy and jax backends, contrasting to the tf style original backend scan method.

- Add `sparse_csr_from_coo` method for numpy and jax backends to convert COO format to CSR format, the latter is more efficient for `sparse_dense_matmul`.

- Add `krylov_evol` method for krylov evolution.

- Add `chebyshev_evol` method for chebyshev polynomial evolution.

- Add `ode_evol_local` and `ode_evol_global` methods for local and global ODE evolution.

- Introducing pyproject.toml finally

- Add `argsort` method for backends

- Add transformation method between tensornetwork, quimb, tenpy and QuOperator in tc-ng including `qop2tenpy`, `qop2quimb`, `qop2tn`, `tenpy2qop`, support both MPS and MPO formats.

- Make the lattice module backend agnostic, now the lattice follows `tc.set_backend`.

- Add diffrax backend for ode solver in timeevol module.

### Fixed

- Fixed `one_hot` in numpy backend.

- Fixed `scan` in tensorflow backend and numpy backend.

- Fix potential np.matrix return from `PaulistringSum2Dense`.

- `MPSCircuit` now will first try to transform `QuVector` input to tensors directly instead of evaluating it to dense wavefunction first.

- Fix to use `status` for `circuit.sample` when `allow_state=True`.

- Fix sample bug when number of qubit exceeding 32.

### Changed

- The order of arguments of `tc.timeevol.ed_evol` are changed for consistent interface with other evolution methods.

## v1.3.0

### Added

- Add `Lattice` module (`tensorcircuit.templates.lattice`) for creating and manipulating various lattice geometries, including `SquareLattice`, `HoneycombLattice`, and `CustomizeLattice`.

- Add `tc.templates.hamiltonians` for commom systems.

- Add `DistributedContractor` in experimental module with new examples for fast implementation of distribution circuit simulation on jax backend.

- Add `circuit.amplitude_before()` method to return the corresponding tensornetwork nodes.

- Add `with_prob` for `stabilizercircuit.measure()`.

- Add `tc.cons.function_nodes_capture` decorator and `tc.cons.runtime_nodes_capture` context manager for directly return nodes before real contraction.

### Fixed

- Fix the nodes order in contraction by giving each node a global `_stable_id_`.

- Fix `to_dlpack` for jax version >= 0.7.

- Fix large eps issue in entanglement calculation of FGS.

- Fix cmatrix non-refresh issue for `post_select` in FGS.

## v1.2.1

### Fixed

- Jax can be omited in the env

## v1.2.0

### Added

- Add initial draft on stabilizer simulation using stim backend

- Add `jax_interface`

- Add `merge_count` in `results` module

### Fixed

- Better contractor infrastructures with "breakpoint" contractor to simply get the networks

- Contractor and quantum operator codebase refactored: enable distributed computation power

## 1.1.0

### Added

- Add jax jitted function load/save utilities in experimental.py

- Add `circuit.to_openqasm_file` function for compatibility of qiskit>1

- Add `tc.cite()` to get citation information

- Add `u1_inds`, `u1_mask`, `u1_project`, and `u1_enlarge` functions in quantum.py as utilities in charged conservation systems

- Add `psd` boolean to `sqrtmh` method for backends

### Fixed

- Fix customized jax eigh operator by noting the return is a namedtuple

- Fix some issues in `jacfwd` and `jacrev` when integrated with vmap

## 1.0.2

### Added

- Add `jittable` option in `c.sample()` method, friendly to switch off for large scale sample

### Changed

- Downgrading some logger warning to info

### Fixed

- Fix quafu provider

- Raise ValueError for `FGSSimulator` when traced out sites correspond the full system

## 1.0.1

### Fixed

- Fix support for qiskit>1

- tf>=2.16.2 fix the complex input issue for keras

## 1.0.0

### Added

- Add support for parameter expression in qiskit translation

### Fixed

- Fix support for numpy>2

## 0.12.0

### Added

- Add translation of r gate from qiskit

- Add `det` method at backends

- Add fermion Gaussian state simulator in `fgs.py`

- Add `partial_transpose` and `entanglement_negativity` method in `quantum.py`

- Add `reduced_wavefunction` method in `quantum.py` to get reduced pure state

### Changed

- move ensemble module to applications/ai (breaking changes)

- tc2qiskit now record qiskit measure with incremental clbit from 0

### Fixed

- Support degenerate eigenvalue for jax backend `eigh` method when using AD

- Fixed `cu` gate translation from qiskit to avoid qiskit bug

- Fixed jax refactoring (0.4.24) where SVD and QR return a namedtuple instead of a tuple

- Fix qiskit<1.0 and tf<2.16

## 0.11.0

### Added

- Add multiple GPU VQE examples using jax pmap

- Add `with_prob` option to `general_kraus` so that the probability of each option can be returned together

- Add benchmark example showcasing new way of implementing matrix product using vmap

- Add keras3 example showcasing integration with tc

- Add circuit copy method that avoid shallow copy issue `Circuit.copy()`

- Add end to end infrastructures and methods for classical shadow in `shadows.py`

- Add classical shadow tutorial

- Add NN-VQE tutorial

### Fixed

- improve the `adaptive_vmap` to support internal jit and pytree output

- fix `pauli_gates` dtype unchange issue when set new dtype (not recommend to use this attr anymore)

- fix rem `apply_correction` bug when non-numpy backend is set

- fix tf warning for `cast` with higher version of tf

### Changed

- The static method `BaseCircuit.copy` is renamed as `BaseCircuit.copy_nodes` (breaking changes)

## 0.10.0

### Added

- `c.measure_instruction(*qubits)` now supports multiple ints specified at the same time

- `c.expectation_ps()` now also supports `ps` argument directly (pauli structures)

- Add tc version print in `tc.about()` method

- tc now supports fancy batch indexing for gates, e.g. `c.rxx([0, 1, 2], [1, 2, 3], theta=K.ones([3]))`

- Task management via group tag (when `submit_task` and `list_tasks`)

- `batch_expectation_ps` now supports local device without topology and thus unify the interface for numerical exact simulation, numerical simulation with measurement shots and QPU experiments

- introduce two stage compiling for `batch_expectation_ps` to save some compiling overhead

- Add experimental support for ODE backend pulse level control simulation/analog quantum computing

- make the pulse level control support differentiating the end time

- Add new qem module with qem methods: zne, dd and rc

### Fixed

- `tc.results.counts.plot_histogram` now can dispatch kws to corresponding qiskit method

- New implementation for `c.inverse()` to partially avoid unrecognized gate name issue

- Fixed bug for `batch_expectation_ps` for jax backend

- Partially fix the SVD numerical stability bug on tf backend when using `MPSCircuit`

- List syntax for gate now supports range

## 0.9.1

### Added

- Add `tc.TorchHardwarLayer` for shortcut layer construction of quantum hardware experiments

- Add cotengra contractor setup shortcut

- Add simplecompiler module to assite qiskit compile for better performance when targeting rz native basis

### Changed

- Add compiler and cloud namespace to the global tensorcircuit namespace

- Refactor composed compiler pipeline interface to include simple_compiler, using `DefaultCompiler` for now (breaking)

- Refactor `batch_submit_template` wrapper to make it a standard abstraction layer between tc cloud infras and `batch_expectation_ps` abstraction, providing another way to adpot other cloud providers with only `batch_submit_template` implemented

### Fixed

- `submit_task` return (list of dict vs dict) follows the data type of provided circuit instead of the number of circuits

- Fix qubit mapping related bug when using `batch_expectation_ps` or `simple_compile`

## 0.9.0

### Added

- Cloud module for Tencent QCloud is now merged into the master branch and ready to release

- Add `tc.about()` to print related software versions and configs

- Torch support is upgraded to 2.0, and now support native vmap and native functional grad, and thus `vvag`. Still jit support is conflict with these functional transformations and be turned off by default

- Add `torch_interfaces_kws` that support static keyword arguments when wrapping with the interface

- Add `gpu_memory_share` function and enable it by default

- Add `scan` methods for backends

- Add example demontrating how jax compiling time can be accelerated by `jax.lax.scan`

### Fixed

- Add tests and fixed some missing methods for cupy backend, cupy backend is now ready to use (though still not guaranteed)

- Fix adjoint gate numpy conversion for fixed gate case

- Sometime, tf just return IndexedSlice instead of tensor from gradient API, partially fix this in tc backend methods

### Changed

- Upgraded black and mypy==1.2.0 (breaking change for developers)

## 0.8.0

### Added

- Add `initial_mapping` circuit method to return a new circuit with given `logical_physical_mapping`

- Add `get_positional_logical_mapping` circuit method to return the mapping when only part of the qubits are measured

- `results.rem.ReadoutMit` class now support three layers of abstraction on qubits: positional, logical, and physical

- Add an example script demonstrating how tc can use external contraction path finder wirtten in Julia

- Add `cals_from_api` method for `ReadoutMit` class which can acquire the readout error information from the api

- Add experimental compiler module

- Make the compiler infra more ready for a pipeline compling

- When translating to qiskit, multicontrol gate is manipulated specifically instead of a general unitary

- Add qft blocks in template module

- Add Tensorcircuit MacOS (univerisal) installation guide

- Add KerasLayer without jit (quantum hardware compatible)

- Add regularizer support for KerasLayer

- Add methods in quantum module for translating ps list and xyz argument dict

- Add `templates.ensemble.bagging` module for bagging ensemble method

- The speed of Pauli string sum Hamiltonian generation is improved by a divide-and-conquer sum

### Fixed

- Circuit nosify in noise model now support all circuit attributes apart from qubit number

- Some string warnings are fixed by using r-string

- Fix bug in `tc.quantum.quimb2qop` when mps is the input

- Fix bug in translation.py when qiskit is not installed

- Rem results after `apply_correction` is now sorted

- Fix `KerasLayer` so that it supports null weights

- Fix tf optimizer bug and optimizer compatibility issue with tf2.11

## 0.7.0

### Added

- Add `c.probability()` method to return probability amplitude

- Add results module including funtionalities on count dict manipulation and readout error mitigation (local/global calibriation, scalable counts and expectation mitigation from research papers)

- Add `_extra_qir` to store information on hardware level measurement and reset

- Add `enable_instruction` option in `to_qiskit` method that enables measurements in qiskit export

- Add circuit method `measure_instruction`, `barrier_instruction` and `reset_instruction` for hardware level
  instruction flags

- Auto unroll composite qiskit instructions when translating to tc circuit

- Add `binding_parameters` argument for translating parameterized qiskit circuit to tc circuit

- Add `keep_measure_order` bool option to `from_openqasm` methods so that the measure instruction order is kept by qiskit

- Add Chinese translation for doc Sharpbit

- Add `circuit_constructor` argument for `qiskit2tc` method, so that we can support more circuit class than circuit and dmcircuit

### Fixed

- Fix adjoint possible bug with agnostic backend

- Fix `sigmoid` bug on pytorch backend

- Fix `relu` bug on pytorch backend

- Ignore ComplexWarning for `cast` method on numpy and jax backend

- Fix `vjp` method bug on tensorflow backend, where none is replaced with zeros

## 0.6.0

### Added

- Add native support for `rxx`, `ryy` and `rzz` gates for translation from qiskit

- Add `from_openqasm` and `from_openqasm_file` methods for `Circuit`

- Add `circuit_params` argument for translation from qiskit to make the interface universal and consistent with other `from_` methods

- Add `shifts` tuple parameter for `experimental.parameter_shift_grad` API so that we can also customize finite difference gradient from this method

- Add `std` method for backends

- Add `NoiseModel` class to programmably configure the global error model when simulating the quantum circuit

- Add `tc.channels.composedkraus` to compose the different Kraus operators as a new one

- Add direct support for noise model via `sample_expectation_ps` and `expectation` methods, both Monte Carlo trajectory and density matrix evolution approaches are supported

### Changed

- Improve the efficiency of `sample_expectation_ps` method by using cached state

### Fixed

- Fixed `unitary_kraus` of Circuit class support for multi-qubit kraus channels, previous implementation fails to reshape the multi-qubit kraus tensor as matrix

- Fixed `kraus_to_super_gate` bug when multi-qubit kraus channels are presented on tensorflow backend

## 0.5.0

### Added

- Finished quantum noise modeling and simulation development stage 1. Add more quantum channels and the differentiable transformation between different channel forms. Add readout error support for sample and sample_expectation_ps methods.

- Add new parameter shift gradient API that supports finite measurement shots and the corresponding example scripts

- Add openqasm format transformation method `c.to_openqasm()`

- Add native support for `phase` and `cphase` gates when transforming to qiskit

- Add native support for `rxx`, `ryy`, `rzz` and `u`, `cu` gates when transforming to qiskit

- Add native support for `u` gate when transforming from qiskit

- Add circuit `from_qsim_file` method to load Google random circuit structure

- Add `searchsorted` method for backend

- Add `probability_sample` method for backend as an alternative for `random_choice` since it supports `status` as external randomness format

- Add `status` support for `sample` and `sample_expection_ps` methods

### Changed

- The inner mechanism for `sample_expectation_ps` is changed to sample representation from count representation for a fast speed

### Fixed

- Fixed the breaking change introduced in jax 0.3.18, `jax._src` is no longer imported into the from the public jax namespace.

- `tc.quantum.correlation_from_samples` now fix the sign error with odd number of spins

- Updated to the latest version of mypy and get rid of lots of type: ignored

- Fix the dtype bug when float is pass to u gate or phase gate

- Fix to qiskit bug when parameterized gate has default nonset parameters

- Fix `iswap` gate translation to qiskit with support for parameters

## 0.4.1

### Added

- Add support for weighted graph QAOA in `tc.templates.blocks.QAOA_block`

- Add `AbstractCircuit` to and from json capability (experimental support, subject to change)

- Add alias for `sd` and `td` gate

- Add `phase` gate and `cphase` gate for the circuit

- Add U gate and CU gate following OpenQASM 3.0 convention

- Add `tc.gates.get_u_parameter` to solve the three Euler angle for the U gate given the matrix

- Add `GateVF.ided()` method to kron quantum gate with identity gate

- Add `batched_parameters_structures.py` example to demonstrate nested vmap and architecture search possibility

- Add `gate_count` method on `AbstractCircuit` to count gates of given type in the circuit

- Add `gate_summary` method on `AbstractCircuit` to count gate by type as a dict

- Add ccx as another alias for toffoli gate

### Changed

- Seperate channel auto register for circuit class with unitary and general case

- The old standalone depolarizing implementation can now be called via `c.depolarizing_reference`

### Fixed

- Move `iswap` gate to vgates list

- Fix possible bug when vmap is nested in different order (only affect tensorflow backend)

- Fix bug when multi input function accept the same variable in different args and gradient or jvp/vjp is required (only affect tensorflow backend)

- Fix the use of rev over rev jacobian for hessian method and back to the efficient solution of fwd over rev order due to the solution of nested vmap issue on tf backend

- Identify potential bug in `unitary_kraus2` implementation, change to `unitary_kraus` instead

## 0.4.0

### Added

- Add `sample_expectation_ps` method for `BaseCircuit`, which measure the Pauli string expectation considering measurement shots

- Add alias `expps` for `expectation_ps` and `sexpps` for `sampled_expectation_ps`

- Add `counts_d2s` and `counts_s2d` in quantum module to transform different representation of measurement shots results

- Add vmap enhanced `parameter_shift_grad` in experimental module (API subjects to change)

- Add `parameter_shift.py` script in examples showcasing how to use parameter shift grad wrapper

- Add `vmap_randomness.py` script in examples showcasing how to vmap external random generators

- Add `noise_sampling_jit.py` script showcasing how real device simulation with sample method is efficiently implemented with Monte Carlo and jit

- Add jit support and external random management for `tc.quantum.measurement_counts`

- Add MPO gate support for multiple qubit gates in `MPSCircuit` simulator

- Add the `expectation_ps` method to `MPSCircuit` (moving to `AbstractCircuit`)

- Add six format of measurement results support and their transformation in quantum module

- Add format option in `Circuit.sample` while maintain the backward compatibility

- Add `tc.utils.arg_alias` which is a decorator that adds alias argument for function with the doc fixed accordingly

- Add quantum channel auto resgisteration method in `Circuit` class

### Changed

- `rxx`, `ryy`, `rzz` gates now has 1/2 factor before theta consitent with `rx`, `ry`, `rz` gates. (breaking change)

- replace `status` arguments in `sample` method as `random_generator` (new convention: status for 0, 1 uniform randomness and random_generator for random key) (breaking change)

- Rewrite the expectation method of `MPSCircuit` to make it general

- Adjusted the initialization method for `MPSCircuit` (move the from_wavefunction method and allow QuVector input) (breaking change)

- `tc.quantum.measurement_counts` aliased as `tc.quantum.measurement_results` and change the function arguments (breaking change)

- Refactor backend to use multiple inheritance approach instead of reflection method

### Fixed

- Add jit support for `sample` method when `allow_state=True`

- Fix the bug that 128 type is converted to 64 value

- Fix `arg_alias` bug when the keyword arguments is None by design

- Fix `arg_alias` when the docstring for each argument is in multiple lines

- Noise channel apply methods in `DMCircuit` can also absorb `status` keyword (directly omitting it) for a consistent API with `Circuit`

## 0.3.1

### Added

- Add overload of plus sign for TensorFlow SparseTensor

- Add support of dict or list of tensors as the input for `tc.KerasLayer`

- Add support of multiple tensor inputs for `tc.TorchLayer`

- Both gate index and `expectation(_ps)` now support negative qubit index, eg. `c.H(-1)` with the same meaning as numpy indexing

- Add `tc.templates.measurements.parameterized_local_measurements` for local Pauli string evaluation

### Changed

- Change pytest xdist option in check_all.sh to `-n auto`

- Further refactor the circuit abstraction as AbstractCircuit and BaseCircuit

### Fixed

- Add `sgates`, `vgates`, `mpogates` and `gate_aliases` back to `BaseCircuit` for backward compatibility

- Add auto conversion of dtype for `unitary` gate

## 0.3.0

### Added

- Add `device` and `device_move` methods on backend with universal device string representation

- Add `to_qir`, `from_qir`, `to_circuit`, `inverse`, `from_qiskit`, `to_qiskit`, `sample`, `prepend`, `append`, `cond_measurment`, `select_gate` method for `DMCircuit` class

- Add `status` arguments as external randomness for `perfect_sampling` and `measure` methods

- `DMCircuit` now supports `mps_inputs` and `mpo_dminputs`

- Add decorator `tc.interfaces.args_to_tensor` to auto convert function inputs as tensor format

### Changed

- Refactor circuit and dmcircuit with common methods now in `basecircuit.py`, and merge dmcircuit.py and dmcircuit2.py, now `DMCircuit` supports MPO gate and qir representation

### Fixed

- Patially solve the issue with visualization on `cond_measure` (#50)

## 0.2.2

### Added

- PyTorch backend support multi pytrees version of `tree_map`

- Add `dtype` backend method which returns the dtype string

- Add TensorFlow interface

- Add `to_dlpack` and `from_dlpack` method on backends

- Add `enable_dlpack` option on interfaces and torchnn

- Add `inverse` method for Circuit (#26)

### Changed

- Refactor `interfaces` code as a submodule and add pytree support for args

- Change the way to register global setup internally, so that we can skip the list of all submodules

- Refactor the tensortrans code to a pytree perspective

### Fixed

- Fixed `numpy` method bug in pytorch backend when the input tensor requires grad (#24) and when the tensor is on GPU (#25)

- Fixed `TorchLayer` parameter list auto registeration

- Pytorch interface is now device aware (#25)

## 0.2.1

### Added

- Add `enable_lightcone` option in circuit `expectation` method, where only gates within casual lightcone of local observable is contracted.

- Add `benchmark` function into utils

### Fixed

- Fixed a vital bug on circuit expectation evaluation, a wrongly transposed operator connection is fixed.

- Name passed in gate application now works as Node name

## 0.2.0

### Added

- Add PyTorch nn Module wrapper in `torchnn`

- Add `reverse`, `mod`, `left_shift`, `right_shift`, `arange` methods on backend

- Brand new `sample` API with batch support and sampling from state support

- add more methods in global namespace, and add alias `KerasLayer`/`TorchLayer`

### Fixed

- Fixed bug in merge single gates when all gates are single-qubit ones

### Changed

- The default contractor enable preprocessing feature where single-qubit gates are merged firstly

## 0.1.3

### Added

- Add more type auto conversion for `tc.gates.Gate` as inputs

- Add `tree_flatten` and `tree_unflatten` method on backends

- Add torch optimizer to the backend agnostic optimizer abstraction

### Changed

- Refactor the tree utils, add native torch support for pytree utils

### Fixed

- grad in torch backend now support pytrees

- fix float parameter issue in translation to qiskit circuit (#19)

## 0.1.2

### Added

- Add `rxx`, `ryy` and `rzz` gate

### Fixed

- Fix installation issue with tensorflow requirements on MACOS with M1 chip

- Improve M1 macOS compatibility with unjit tensorflow ops

- Fixed SVD backprop bug on jax backend of wide matrix

- `mps_input` dtype auto correction enabled

## 0.1.1

### Added

- Add `quoperator` method to get `QuOperator` representation of the circuit unitary

- Add `coo_sparse_matrix_from_numpy` method on backend, where the scipy coo matrix is converted to sparse tensor in corresponding backend

- Add sparse tensor to scipy coo matrix implementation in `numpy` method

### Changed

- `tc.quantum.PauliStringSum2COO`, `tc.quantum.PauliStringSum2Dense`, and `tc.quantum.heisenberg_hamiltonian` now return the tensor in current backend format if `numpy` option sets to False. (Breaking change: previously, the return are fixed in TensorFlow format)

## 0.1.0

### Added

- `DMCircuit` also supports array instead of gate as the operator

### Fixed

- fix translation issue to qiskit when the input parameter is in numpy form

- type conversion in measure API when high precision is set

- fix bug in to_qiskit with new version qiskit

## 0.0.220509

### Added

- Add `eigvalsh` method on backend

### Changed

- `post_select` method return the measurement result int tensor now, consistent with `cond_measure`

- `Circuit.measure` now point to `measure_jit`

## 0.0.220413

### Added

- Add `expectation_ps` method for `DMCircuit`

- Add `measure` and `sample` for `DMCircuit`

### Fixed

- With `Circuit.vis_tex`, for the Circuit has customized input state, the default visualization is psi instead of all zeros now

- `general_kraus` is synced with `apply_general_kraus` for `DMCircuit`

- Fix dtype incompatible issue in kraus methods between status and prob

## 0.0.220402

### Added

- add `utils.append` to build function pipeline

- add `mean` method on backends

- add trigonometric methods on backends

- add `conditional_gate` to support quantum ops based on previous measurment results

- add `expectation_ps` as shortcut to get Pauli string expectation

- add `append` and `prepend` to compose circuits

- add `matrix` method to get the circuit unitary matrix

### Changed

- change the return information of `unitary_kraus` and `general_kraus` methods

- add alias for any gate as unitary

## 0.0.220328

### Added

- add QuOperator convert tools which can convert MPO in the form of TensorNetwork and Quimb into MPO in the form of QuOperator

### Changed

- quantum Hamiltonian generation now support the direct return of numpy form matrix

### Fixed

- unitary_kraus and general_kraus API now supports the mix input of array and Node as kraus list

## 0.0.220318

### Added

- add gradient free scipy interface for optimization

- add qiskit circuit to tensorcircuit circuit methods

- add draw method on circuit from qiskit transform pipeline

### Changed

- futher refactor VQNHE code in applications

- add alias `sample` for `perfect_sampling` method

- optimize VQNHE pipeline for a more stable training loop (breaking changes in some APIs)

### Fixed

- Circuit inputs will convert to tensor first

## 0.0.220311

### Added

- add sigmoid method on backends

- add MPO expectation template function for MPO evaluation on circuit

- add `operator_expectation` in templates.measurements for a unified expectation interface

- add `templates.chems` module for interface between tc and openfermion on quantum chemistry related tasks

- add tc.Circuit to Qiskit QuantumCircuit transformation

### Fixed

- fix the bug in QuOperator.from_local_tensor where the dtype should always be in numpy context

- fix MPO copy when apply MPO gate on the circuit

### Changed

- allow multi-qubit gate in multicontrol gate

## 0.0.220301

### Added

- new universal contraction analyse tools and pseudo contraction rehearsals for debug

- add `gather1d` method on backends for 1d tensor indexing

- add `dataset` module in template submodule for dataset preprocessing and embedding

- MPO format quantum gate is natively support now

- add multicontrol gates in MPO format

### Fixed

- fixed real operation on some methods in templates.measurements

### Changed

- add gatef key in circuit IR dict for the gate function, while replace gate key with the gate node or MPO (breaking change)

## 0.0.220126

### Added

- add `td` and `sd` gates for dagger version of T gate and S gate

- add `argmax` and `argmin` as backend methods

- add `expectation_before` methods for `tc.Circuit` for further manipulation on the tensornetwork

### Changed

- refined repr for `tc.gates.Gate`

- expectation API now supports int index besides list indexes

### Fixed

- make consistent `Gate` return for channels

- fixed bug on list optimizer for contraction

- stability for QR operator in terms of automatic differentiation

## 0.0.220118

### Added

- add `hessian` method on backends

- add further automatic pipelines for visualization by generating pdf or images

- add `reshape2` method on backends as a short cut to reshape a tensor with all legs 2-d

- add `reshapem` method on backends to reshape any tensor as a square matrix

- add `controlled` and `ocontrolled` API to generate more gates

- add `crx`, `cry`, `crz` gate on `Circuit`

- add `__repr__` and `__str__` for backend object

- `tc.expectation` now support ket arg as quvector form

### Fixed

- `sizen` correctly returns 1 for tensor of no shape

- fixed `convert_to_tensor` bug in numpy backend in TensorNetwork

- `any_gate` also support Gate format instead of matrix

- `matrix_for_gate` works now for backends more than numpy

### Changed

- `expectation` API now also accepts plain tensor instead of `tc.Gate`.

- `DMCircuit` and `DMCircuit2` are all pointing the efficent implementations (breaking changes)

## 0.0.220106

### Added

- add `solve` method on backends to solve linear equations

- add full quantum natural gradient examples and `qng` method in experimental module

- add `concat` method to backends

- add `stop_gradient` method to backends

- add `has_aux` arg on `vvag` method

- add `imag` method on backends

- add `Circuit.vis_tex` interface that returns the quantikz circuit latex

### Changed

- contractor, dtype and backend set are default to return objects, `with tc.runtime_backend("jax") as K` or `K = tc.set_backend("jax")` could work

- change `perfect_sampling` to use `measure_jit` behind the scene

- `anygate` automatically reshape the unitary input to 2-d leg for users' good

- `quantum.renyi_entropy` computation with correct prefactor

- `Circuit` gate can provided other names by name attr

- `example_block` support param auto reshape for users' good

### Fixed

- make four algorithms for quantum natural gradient consistent and correct

- torch `real` is now a real

## 0.0.211223

### Added

- add `quantum.heisenberg_hamiltonian` for hamiltonian generation shortcut

- add `has_aux` parameter in backend methods `grad` and `value_and_grad`, the semantic syntax is the same as jax

- add `optimizer` class on tensorflow and jax backend, so that a minimal and unified backend agnostic optimizer interface is provided

- add `quantum.mutual_information`, add support on mixed state for `quantum.reduced_density_matrix`

- add `jvp` methods for tensorflow, jax, torch backends, and ensure pytree support in `jvp` and `vjp` interfaces for tensorflow and jax backends; also ensure complex support for `jvp` and `vjp`

- add `jacfwd` and `jacrev` for backend methods (experimental API, may have bugs and subject to changes)

### Fixed

- fix `matmul` bug on tensornetwork tensorflow backend

### Changed

- delete `qcode` IR for `Circuit`, use `qir` instead (breaking changes)

- basic circuit running is ok on pytorch backend with some complex support fixing

## 0.0.211216

### Added

- add `get_random_state` and `random_split` methods to backends

- add qir representation of circuit, `c.to_qir()` and `Circuit.from_qir()` methods

- fine-grained control on backend, dtype and contractor setup: `tc.set_function_backend()` for function level decorator and `tc.runtime_backend()` as with context manager

- add `state_centric` decorator in `tc.templates.blocks` to transform circuit-to-circuit funtion to state-to-state function

- add `interfaces.scipy_optimize_interface` to transform quantum function into `scipy.optimize.minimize` campatible form

### Fixed

- avoid error on watch non `tf.Tensor` in tensorflow backend grad method

- circuit preprocessing simplification with only single qubit gates

- avoid the bug when random from jax backend with jitted function

- refresh the state cache in Circuit when new gate is applied

### Changed

- refactor `tc.gates` (breaking API on `rgate` -> `r_gate`, `iswapgate` -> `iswap_gate`)
