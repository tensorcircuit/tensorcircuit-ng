Jittor Backend Plugin
=====================

`jittor-tensorcircuit <https://github.com/Jittor/jittor-tensorcircuit>`_ is an externally maintained `Jittor <https://github.com/Jittor/jittor>`_ backend plugin for TensorCircuit-NG. It lets you run native TensorCircuit-NG circuits (``Circuit``, ``DMCircuit``, ``MPSCircuit``, and ``U1Circuit``) on CPU and NVIDIA CUDA without modifying your circuit code.

.. note::

   ``jittor-tensorcircuit`` is maintained independently outside TensorCircuit-NG core. Please check compatibility notes and report Jittor-specific issues in the `jittor-tensorcircuit repository <https://github.com/Jittor/jittor-tensorcircuit/issues>`_.

.. card-carousel:: 2

   .. card:: jittor-tensorcircuit on GitHub
      :link: https://github.com/Jittor/jittor-tensorcircuit
      :shadow: md

      Source code, releases, capability matrix, and issue tracker.

   .. card:: Usage Guide
      :link: https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/usage_en.md
      :shadow: md

      Detailed setup, execution modes, and troubleshooting.

Installation
------------

``jittor-tensorcircuit`` requires Python >= 3.9 (Linux recommended), a C++ compiler toolchain, and the pinned Jittor 2.0 dependency alongside TensorCircuit-NG. See the `jittor-tensorcircuit installation guide <https://github.com/Jittor/jittor-tensorcircuit/blob/main/README_en.md#installation>`_ for the currently pinned Jittor commit and CPU/CUDA toolchain setup, then install the plugin:

.. code-block:: bash

   pip install "git+https://github.com/Jittor/jittor-tensorcircuit.git"

Quick Start
-----------

Call ``jtc.enable()`` to register the Jittor backend and switch to it with ``tc.set_backend("jittor")``:

.. code-block:: python

   import numpy as np
   import jittor as jt
   import tensorcircuit as tc
   import jittor_tensorcircuit as jtc

   jt.flags.use_cuda = 0  # Set to 1 after configuring CUDA
   jtc.enable()
   K = tc.set_backend("jittor")


   def energy(params):
       c = tc.Circuit(4)
       for i in range(4):
           c.rx(i, theta=params[0, i])
       for i in range(3):
           c.cnot(i, i + 1)
       for i in range(4):
           c.rz(i, theta=params[1, i])
       return K.real(sum(c.expectation((tc.gates.z(), [i])) for i in range(4)))


   vag = K.value_and_grad(energy)
   params = K.convert_to_tensor(
       np.array(
           [[0.2, -0.4, 0.1, 0.3], [0.1, 0.3, -0.2, 0.4]], dtype=np.float32
       )
   )
   value, grad = vag(params)

   print("energy:", K.numpy(value))
   print("grad:\n", K.numpy(grad))

Whole-Graph Replay and Native Batching
--------------------------------------

For deterministic training steps where autodiff runs inside the step, wrap ``value_and_grad`` with ``K.capture_step`` to enable whole-graph replay (with CUDA Graph recording on CUDA), and call ``invalidate()`` when finished to release retained graph resources:

.. code-block:: python

   fast_vag = K.capture_step(vag, record=bool(jt.flags.use_cuda))
   try:
       for _ in range(100):
           value, grad = fast_vag(params)
           params = params - 0.05 * grad
   finally:
       fast_vag.invalidate()

For batched parameters or data, pass ``native=True`` to ``K.vmap`` or ``K.vvag`` to construct a single batched Jittor graph instead of the default pytree-complete Python loop:

.. code-block:: python

   batched_vag = K.vvag(energy, native=True)
   batch_params = K.convert_to_tensor(
       np.random.randn(64, 2, 4).astype(np.float32)
   )
   values, grads = batched_vag(batch_params)

See the `jittor-tensorcircuit GPU benchmark details <https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/benchmark_en.md>`_ and `feature support summary <https://github.com/Jittor/jittor-tensorcircuit/blob/main/README_en.md#feature-support>`_ for the full capability matrix and benchmark comparisons against JAX, TensorFlow, and PyTorch.

Known Limitations
-----------------

* **Precision**: ``complex64`` is the primary validated precision; ``complex128`` is partially supported and not yet systematically validated.
* **Devices and cold-start compilation**: Validated on CPU and NVIDIA CUDA. Compiling CUDA kernels for a new circuit structure on an empty ``JITTOR_HOME`` cache takes roughly 1--1.5 minutes once and is cached locally thereafter.
* **Memory and MPS workloads**: Peak backward autodiff memory is currently higher than JAX/PyTorch at large qubit counts, and ``MPSCircuit`` lags compiled JAX/TensorFlow backends in speed and tail latency. Prefer JAX or TensorFlow for performance-critical MPS or large-scale differentiation workloads.
* **Execution-mode boundaries**: ``K.jit`` is a pass-through (``jit_compile=True`` is not supported); use ``K.capture_step`` for graph replay. ``K.vmap(..., native=True)`` and ``K.vvag(..., native=True)`` are opt-in and raise on operations without native batching rules (such as sparse operators or stateful RNG).
* **Downstream libraries**: Targets ``tensorcircuit-ng`` core; downstream packages with backend-specific extensions (such as TenCirChem-NG or TenCirPauli native JAX callbacks) are not yet supported.
