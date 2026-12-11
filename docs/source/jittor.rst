Jittor Backend Plugin
=====================

`jittor-tensorcircuit <https://github.com/Jittor/jittor-tensorcircuit>`_ is an externally maintained `Jittor <https://github.com/Jittor/jittor>`_ backend plugin for TensorCircuit-NG. It lets you run native TensorCircuit-NG circuits (``Circuit``, ``DMCircuit``, ``MPSCircuit``, and ``U1Circuit``) on Jittor without modifying your circuit code.

.. note::

   ``jittor-tensorcircuit`` is maintained independently outside TensorCircuit-NG core. Please check compatibility notes and report Jittor-specific issues in the `jittor-tensorcircuit repository <https://github.com/Jittor/jittor-tensorcircuit/issues>`_.

.. card-carousel:: 2

   .. card:: jittor-tensorcircuit on GitHub
      :link: https://github.com/Jittor/jittor-tensorcircuit
      :shadow: md

      Source code, releases, feature support, and known limitations.

   .. card:: Usage Guide
      :link: https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/usage_en.md
      :shadow: md

      Environment setup, execution modes, and troubleshooting.

Installation
------------

See the plugin's `installation guide <https://github.com/Jittor/jittor-tensorcircuit/blob/main/README_en.md#installation>`_ and `environment setup documentation <https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/usage_en.md#1-environment-setup-and-device-initialization>`_ for version requirements and CPU/CUDA setup instructions.

Quick Start
-----------

Register the Jittor backend with ``jtc.enable()`` and switch to it with ``tc.set_backend("jittor")``:

.. code-block:: python

   import numpy as np
   import tensorcircuit as tc
   import jittor_tensorcircuit as jtc

   jtc.enable()
   K = tc.set_backend("jittor")


   def energy(params):
       c = tc.Circuit(2)
       c.rx(0, theta=params[0])
       c.ry(1, theta=params[1])
       c.cnot(0, 1)
       return K.real(0.7 * c.expectation_ps(z=[1]) - 0.3 * c.expectation_ps(x=[1]))


   vag = K.value_and_grad(energy)
   params = K.convert_to_tensor(np.array([0.4, -0.6], dtype=np.float32))
   value, grad = vag(params)

   print("energy:", K.numpy(value))
   print("grad:", K.numpy(grad))

Whole-Graph Replay and Native Batching
--------------------------------------

For deterministic training steps where autodiff runs inside the step, wrap ``value_and_grad`` with ``K.capture_step`` to enable whole-graph replay (with CUDA Graph recording on CUDA), and call ``invalidate()`` when finished to release retained graph resources:

.. code-block:: python

   import jittor as jt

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
   batch_params = K.convert_to_tensor(np.random.randn(64, 2).astype(np.float32))
   values, grads = batched_vag(batch_params)

See the `jittor-tensorcircuit usage guide <https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/usage_en.md>`_, `feature support & known limitations <https://github.com/Jittor/jittor-tensorcircuit/blob/main/README_en.md#feature-support>`_, and `GPU benchmark details <https://github.com/Jittor/jittor-tensorcircuit/blob/main/docs/benchmark_en.md>`_ for full details.
