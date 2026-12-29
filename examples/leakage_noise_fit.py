"""
Fit the noise of a repetition code with leaked qubits from sampled syndromes.

With ``leakage=True`` each qubit has an additional leaked level, which stays leaked over
several rounds and disturbs the neighboring checks. The syndrome probabilities are exact
and differentiable, so that the noise parameters can be fitted by maximum likelihood.
"""

import numpy as np
import optax
import tensorcircuit as tc

K = tc.set_backend("jax")
tc.set_dtype("complex128")

n_data, rounds = 3, 3


def repetition_code(circuit_class, params):
    p, ps, error, readout = [params[i] for i in range(4)]
    c = circuit_class(2 * n_data - 1, leakage=True)
    for r in range(rounds):
        for q in range(n_data):
            c.x(q)  # only |1> leaks; flipping all data qubits keeps the checks
            c.leakage(q, p=p, ps=ps)
            c.depolarizing(q, px=error, py=0.0, pz=0.0)
        for i in range(n_data - 1):
            ancilla = n_data + i
            c.h(ancilla)
            for q in (i, i + 1):
                c.cz(q, ancilla)
                c.leakedphase(q, ancilla, phi=np.pi / 2)
            c.h(ancilla)
            c.measure_instruction(ancilla, p=readout)
            c.reset_instruction(ancilla)
            record = r * (n_data - 1) + i
            # a change of the check between two rounds
            c.detector_instruction(
                [record] if r == 0 else [record - n_data + 1, record]
            )
    return c


def negative_log_likelihood(logits, counts):
    c = repetition_code(tc.DMCircuit, K.sigmoid(logits))
    probabilities = K.reshape(c.detector_probabilities(), [-1])
    return -K.sum(counts * K.log(probabilities)) / K.sum(counts)


if __name__ == "__main__":
    true_params = np.array([0.08, 0.2, 0.03, 0.02])
    n_detectors = rounds * (n_data - 1)
    samples = repetition_code(tc.Circuit, true_params).sample_detector(
        shots=50000, seed=42
    )
    labels = K.numpy(samples).astype(int) @ 2 ** np.arange(n_detectors)[::-1]
    counts = K.convert_to_tensor(np.bincount(labels, minlength=2**n_detectors) * 1.0)

    value_and_grad = K.jit(K.value_and_grad(negative_log_likelihood))
    logits = K.convert_to_tensor(np.log(np.full(4, 0.1) / 0.9))
    optimizer = K.optimizer(optax.adam(5e-2))
    for step in range(401):
        loss, grads = value_and_grad(logits, counts)
        if step % 100 == 0:
            print(f"step {step}: negative log likelihood {loss:.6f}")
        logits = optimizer.update(grads, logits)

    print("name     true   fitted")
    names = ["leak", "return", "X error", "readout"]
    for name, x, y in zip(names, true_params, K.numpy(K.sigmoid(logits))):
        print(f"{name:8s} {x:.3f}  {y:.3f}")
