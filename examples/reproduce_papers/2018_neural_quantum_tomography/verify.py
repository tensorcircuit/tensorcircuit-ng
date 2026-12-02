"""Verify measurement encoding, small-system training math and saved Figure 1 results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
import optax
from scipy.special import logsumexp

import measurements
import rbm
import tensorcircuit as tc

# Little-endian uint32 digests from the three-budget archive at 6fad107b.
# The later six-budget archives reuse both measurement streams for each seed.
MEASUREMENT_DIGESTS = (
    (
        "5bfa626a3fbf2f52a8a5eb3db5bc652acc8064e551900493abd4fb9322fe5730",
        "e3d3fa80a0272d566197c76d679983ec2bdb5b2f4b49da9340268efa5d65f360",
    ),
    (
        "b431f7e5470eec0c6e957e34cd96c157e6c31ac03b8544364140a9f1932eaeee",
        "94747359b36a54f643e11045ed416cfac079da94a9d7d2d64fff4857e971e77b",
    ),
    (
        "f27b4b417d1beffabca6516a05f0774623941baf1a17cc1d9dede52e18ec7698",
        "45107541e67c23b77212dd03a1fe0daf291f4600818896a2f1851f13eb621bf5",
    ),
)

POSITIVE_SHOTS = [50, 1000, 5000, 10000, 15000, 20000]
POSITIVE_SCHEDULE = {
    "window_size": 2_000,
    "metric": "recon",
    "gate_ratio_of_first_window": 0.25,
    "required_relative_improvement": 0.25,
    "patience_windows": 2,
    "learning_rates": [1.0, 0.3, 0.09],
    "max_updates": 60_000,
}


def reference_log_weight(parameters, bits):
    """Independent double-precision RBM marginal."""
    n = bits.shape[-1]
    parameters = np.asarray(parameters, dtype=np.float64)
    bias, hidden, weights = np.split(parameters, (n, 2 * n))
    fields = bits @ weights.reshape(n, n).T + hidden
    return bits @ bias + np.logaddexp(0.0, fields).sum(axis=-1)


def reference_rotation(n, site, use_y):
    """Dense small-system reference in the computational basis."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    second = np.array([[1, -1j], [1, 1j]]) / np.sqrt(2) if use_y else h
    return np.kron(
        np.kron(np.eye(2**site), np.kron(h, second)), np.eye(2 ** (n - site - 2))
    )


def verify_sampler():
    """Exercise the public sampler and its on-disk encoding at the target size."""
    K = tc.backend
    n = 20
    sampler = measurements.make_sampler()
    expected = np.eye(n, dtype=np.uint32)
    uniforms = 0.999 * expected + 0.001 * (1 - expected)
    tensors = measurements.w_tensors(np.zeros(n))
    circuit = tc.MPSCircuit(n, tensors=tensors, center_position=0)
    assert circuit.get_bond_dimensions() == [1] + [2] * (n - 1) + [1]
    bits = K.numpy(sampler(tensors, K.convert_to_tensor(uniforms.astype(np.float32))))
    assert np.array_equal(bits, expected)
    encoded = measurements.pack_bits(bits)
    assert encoded.dtype == np.uint32
    assert np.array_equal(encoded, 1 << np.arange(n - 1, -1, -1))

    rng = np.random.default_rng(8125)
    z = measurements.sample_basis(sampler, tensors, 20_000, rng)
    with TemporaryDirectory() as directory:
        archive = Path(directory) / "raw_data.npz"
        np.savez_compressed(archive, positive_z=z, singletons=encoded)
        with np.load(archive, allow_pickle=False) as saved:
            assert saved["singletons"].dtype == saved["positive_z"].dtype == np.uint32
            assert np.array_equal(
                measurements.unpack_bits(saved["singletons"], n), expected
            )
            assert np.array_equal(saved["positive_z"], z)
            singletons, counts = np.unique(saved["positive_z"], return_counts=True)
    assert np.array_equal(singletons, np.sort(encoded))
    np.testing.assert_allclose(counts / z.size, 1 / n, atol=0.008, rtol=0)

    phases = np.array([0.0, 0.9, -0.8])
    n = len(phases)
    shots = 32768
    samples = measurements.sample_bases(sampler, phases, shots, rng)
    psi = np.zeros(2**n, dtype=complex)
    psi[1 << np.arange(n - 1, -1, -1)] = np.exp(1j * phases) / np.sqrt(n)
    errors, moments = [], []
    for edge in range(n - 1):
        for axis in (0, 1):
            rotation = reference_rotation(n, edge, axis)
            probability = abs(rotation @ psi) ** 2
            row = samples[1 + 2 * edge + axis]
            empirical = np.bincount(row, minlength=2**n) / shots
            np.testing.assert_allclose(empirical, probability, atol=0.008, rtol=0)
            assert np.all(probability[row] > 1e-12)
            errors.append(float(np.max(abs(empirical - probability))))
            bits = measurements.unpack_bits(row, n).astype(int)
            focal = bits[:, edge : edge + 2]
            pair_only = bits.sum(axis=1) == focal.sum(axis=1)
            moment = float(np.mean((-1) ** focal[pair_only].sum(axis=1)))
            delta = phases[edge + 1] - phases[edge]
            reference = (np.cos(delta), np.sin(delta))[axis]
            np.testing.assert_allclose(moment, reference, atol=0.025, rtol=0)
            moments.append(moment)
    return {
        "singletons_round_tripped": 20,
        "z_shots": z.size,
        "z_counts_msb_first": counts[::-1].tolist(),
        "max_rotated_probability_error": max(errors),
        "xx_xy_parities": moments,
    }


def verify_phase_math():
    """Compare JAX scores and one update to full rotations and finite differences."""
    K = tc.backend
    rng = np.random.default_rng(518)
    n = 3
    size = n * (n + 2)
    amplitude, initial = rng.normal(0, 0.4, (2, size)).astype(np.float32)
    row = np.r_[np.arange(2**n, dtype=np.uint32), 0, 0, 1, 5].astype(np.uint32)
    streams = np.tile(row, (2 * n - 1, 1))
    terms, rotations, counts, _ = rbm.phase_data(streams, n)
    logits = rbm.log_weight(K.convert_to_tensor(amplitude), terms)
    components = rotations * K.exp((logits - K.max(logits, axis=1)[:, None]) / 2)
    phase = K.convert_to_tensor(initial)
    actual_scores = K.numpy(rbm.phase_scores(phase, terms, components))

    indices = np.arange(2**n)
    bits = (indices[:, None] >> np.arange(n - 1, -1, -1)) & 1
    operators = [
        reference_rotation(n, site, axis) for site in range(n - 1) for axis in (0, 1)
    ]
    scores, weights = [], []
    a = reference_log_weight(amplitude, bits)

    def loss(parameters, operator):
        wavefunction = np.exp((a + 1j * reference_log_weight(parameters, bits)) / 2)
        return -np.log(abs(operator @ wavefunction) ** 2)

    shift = 1e-5 * np.eye(size)
    for operator in operators:
        differences = [
            (loss(initial + step, operator) - loss(initial - step, operator)) / 2e-5
            for step in shift
        ]
        scores.append(np.stack(differences, axis=1))
        weights.extend(np.bincount(row, minlength=2**n))
    scores = np.concatenate(scores)
    weights = np.asarray(weights) / len(operators) / len(row)
    np.testing.assert_allclose(actual_scores, scores, atol=3e-4, rtol=3e-4)
    gradient = weights @ scores
    fisher = scores.T @ (weights[:, None] * scores)
    direction = np.linalg.solve(fisher + rbm.FISHER_DIAGONAL * np.eye(size), gradient)
    scale = rbm.PHASE_RATE / max(
        rbm.PHASE_RATE, np.sqrt(direction @ fisher @ direction)
    )
    expected = initial - scale * direction
    optimizer = optax.sgd(1.0)
    updated, _ = rbm.phase_step(
        phase, optimizer.init(phase), terms, components, counts, optimizer
    )
    native = K.numpy(updated)
    np.testing.assert_allclose(native, expected, atol=3e-4, rtol=3e-4)
    return {
        "phase_gradient_max_abs_error": float(np.max(abs(actual_scores - scores))),
        "phase_update_max_abs_error": float(np.max(abs(native - expected))),
    }


def verify_amplitude_schedule():
    """Drive the plateau schedule with synthetic window means and no SGD."""
    metrics = iter([1.0, 0.25, 0.24, 0.19, 0.17, 0.13, 0.14] + [0.14] * 4)
    rates = []

    def window(_, parameters, key, rate, size, track_reconstruction):
        assert size == 2_000 and track_reconstruction
        assert parameters == key == len(rates)
        rates.append(rate)
        return parameters + 1, key + 1, next(metrics) * size

    endpoint, updates, reason = rbm.fit_positive_amplitude(window, None, 0, 0)
    assert (endpoint, updates, reason) == (11, 22_000, "auto_stop")
    np.testing.assert_array_equal(
        rates, np.array([1.0] * 7 + [0.3, 0.3, 0.09, 0.09], dtype=np.float32)
    )

    def plateau(_, parameters, key, rate, size, track_reconstruction):
        assert rate == 1.0 and size == 2_000 and track_reconstruction
        return parameters + 1, key, float(size)

    assert rbm.fit_positive_amplitude(plateau, None, 0, 0) == (
        30,
        60_000,
        "max_updates",
    )


def preflight():
    """Run sampling, gradient and learning-rate schedule checks."""
    tc.set_backend("jax")
    verify_amplitude_schedule()
    result = verify_sampler()
    result.update(verify_phase_math())
    print(json.dumps(result, indent=2))


def direct_phases(rows, powers):
    """Infer phase differences from individual shots with zero outcomes off the pair."""
    differences = []
    for site, (xx, xy) in enumerate(rows.reshape(-1, 2, rows.shape[-1])):
        left, right = powers[site : site + 2]
        parity_means = []
        for shots in (xx, xy):
            pair = shots[(shots & ~(left | right)) == 0]
            odd = ((pair & left) != 0) ^ ((pair & right) != 0)
            parity_means.append(1 - 2 * odd.mean())
        differences.append(np.arctan2(parity_means[1], parity_means[0]))
    return np.r_[0.0, np.cumsum(differences)]


def phase_training_nll(seed, streams, powers, direct, amplitude, phase, log_partition):
    """Evaluate the normalized training loss before and after the phase fit."""
    n = len(powers)
    key = jax.random.split(jax.random.key(seed), 6)[1]
    initial = np.asarray(
        0.1 * jax.random.normal(key, phase.shape, dtype=np.float32)
    ).astype(float)
    initial[:n] = 0
    hidden = reference_log_weight(initial, np.eye(n))
    initial[:n] = 2 * direct - (hidden - hidden[0])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    rotations = (np.kron(h, h), np.kron(h, h @ np.diag([1, -1j])))
    loss = np.zeros(2)
    for setting, stream in enumerate(streams):
        site, axis = divmod(setting, 2)
        left, right = powers[site : site + 2]
        observed, counts = np.unique(stream.astype(np.int64), return_counts=True)
        outside = observed & ~(left | right)
        codes = outside[:, None] | np.array([0, right, left, left | right])
        bits = ((codes[:, :, None] & powers) != 0).astype(float)
        row = 2 * ((observed & left) != 0) + ((observed & right) != 0)
        log_amplitude = (reference_log_weight(amplitude, bits) - log_partition) / 2
        for i, parameters in enumerate((initial, phase)):
            angle = reference_log_weight(parameters, bits) / 2
            rotated = (rotations[axis][row] * np.exp(log_amplitude + 1j * angle)).sum(
                axis=1
            )
            loss[i] -= counts @ np.log(abs(rotated) ** 2)
    return loss / streams.size


def verify_protocol(protocol, records):
    """Check the registered budgets and per-seed adaptive stopping metadata."""
    expected = {
        "qubits": 20,
        "seeds": [0, 1, 2],
        "phase_bases": 39,
        "phase_shots_per_basis": 6400,
        "amplitude_batch": 128,
        "phase_steps": 48,
        "phase_trust_radius": 0.20,
        "fisher_diagonal": 0.01,
    }
    for name, value in expected.items():
        assert protocol.get(name) == value, f"Unexpected protocol value for {name}"
    shots = protocol["positive_shots"]
    adaptive = "positive_amplitude_schedule" in protocol
    assert shots in ([50, 1000, 20000], POSITIVE_SHOTS)
    if adaptive:
        assert shots == POSITIVE_SHOTS
        assert (
            protocol["positive_amplitude_schedule"] == POSITIVE_SCHEDULE
        ), "Unexpected positive amplitude schedule"
        assert (
            protocol["phase_state_amplitude_steps"] == 150_000
        ), "Unexpected random-phase amplitude update budget"
        assert (
            protocol["phase_state_amplitude_rate"] == 1.0
        ), "Unexpected random-phase amplitude learning rate"
        assert protocol["validation_z_shots"] == 6400, "Unexpected Z validation budget"
        assert {
            "amplitude_rate",
            "amplitude_epochs",
            "amplitude_steps",
            "positive_amplitude_steps",
        }.isdisjoint(protocol)
    elif "amplitude_epochs" in protocol:
        assert shots == POSITIVE_SHOTS and protocol["amplitude_epochs"] == 43_000
        assert protocol["amplitude_rate"] == 0.1
        assert "amplitude_steps" not in protocol
        assert "phase_state_amplitude_rate" not in protocol
        assert protocol["positive_amplitude_steps"] == [
            43_000,
            301_000,
            1_677_000,
            3_354_000,
            5_031_000,
            6_708_000,
        ]
        assert protocol["phase_state_amplitude_steps"] == 2_150_000
    else:
        assert protocol["amplitude_steps"] == 200_000
        assert protocol["amplitude_rate"] == 0.1
        assert "positive_amplitude_steps" not in protocol
        assert "phase_state_amplitude_steps" not in protocol
        assert "phase_state_amplitude_rate" not in protocol
    assert [record["seed"] for record in records] == protocol["seeds"]
    window = POSITIVE_SCHEDULE["window_size"]
    cap = POSITIVE_SCHEDULE["max_updates"]
    # One window sets the reference and one opens the gate. Each rate
    # then needs at least one full patience period before stopping.
    earliest_stop = window * (
        2
        + POSITIVE_SCHEDULE["patience_windows"]
        * len(POSITIVE_SCHEDULE["learning_rates"])
    )
    for record in records:
        assert [row["shots"] for row in record["positive"]] == shots
        if not adaptive:
            continue
        for row in record["positive"]:
            updates = row["amplitude_updates"]
            stop = row["stop_reason"]
            context = f"seed {record['seed']}, {row['shots']} shots"
            assert (
                type(updates) is int and updates % window == 0
            ), f"Unexpected amplitude update count for {context}"
            assert (stop == "auto_stop" and earliest_stop <= updates <= cap) or (
                stop == "max_updates" and updates == cap
            ), f"Unexpected stop metadata for {context}"


def verify_saved(output):
    """Recompute probabilities, overlaps, relative phases and likelihoods."""
    if not __debug__:
        raise RuntimeError(
            "Archive verification requires Python assertions. Run without -O."
        )
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    protocol, records = metrics["protocol"], metrics["records"]
    verify_protocol(protocol, records)
    n = protocol["qubits"]
    positive_count = len(protocol["positive_shots"])
    count = len(protocol["seeds"])
    size = n * (n + 2)
    powers = 1 << np.arange(n - 1, -1, -1)
    singleton = np.eye(n)
    with np.load(output / "raw_data.npz", allow_pickle=False) as raw:
        positive, phased = raw["positive_z"], raw["phased_bases"]
        amplitude, phase = raw["amplitude_parameters"], raw["phase_parameters"]
    assert positive.shape == (count, 20000) and phased.shape == (count, 39, 6400)
    assert positive.dtype == phased.dtype == np.uint32
    assert amplitude.shape == (count, positive_count + 1, size) and phase.shape == (
        count,
        size,
    )
    assert np.isfinite(amplitude).all() and np.isfinite(phase).all()
    for seed, (positive_digest, phased_digest) in enumerate(MEASUREMENT_DIGESTS):
        for name, shots, digest in (
            ("positive_z", positive[seed], positive_digest),
            ("phased_bases", phased[seed], phased_digest),
        ):
            actual = sha256(shots.astype("<u4", copy=False).tobytes()).hexdigest()
            assert actual == digest, f"Unexpected {name} stream for seed {seed}"
    for site in range(n - 1):
        mask = ((1 << n) - 1) ^ (int(powers[site]) | int(powers[site + 1]))
        outcomes = phased[:, 1 + 2 * site : 3 + 2 * site]
        assert (outcomes < 2**n).all()
        assert np.isin(outcomes & mask, np.r_[0, powers]).all()

    partitions = np.full(amplitude.shape[:2], -np.inf)
    block = 32768
    for start in range(0, 2**n, block):
        states = np.arange(start, start + block)
        bits = ((states[:, None] & powers) != 0).astype(float)
        for index in np.ndindex(partitions.shape):
            total = logsumexp(reference_log_weight(amplitude[index], bits))
            partitions[index] = np.logaddexp(partitions[index], total)

    def compare(actual, expected):
        np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=1e-5)

    for run, record in enumerate(records):
        for fit, row in enumerate([*record["positive"], record["complex"]]):
            log_probability = (
                reference_log_weight(amplitude[run, fit], singleton)
                - partitions[run, fit]
            )
            probability = np.exp(log_probability)
            compare(row["populations"], probability)
            compare(row["single_excitation_mass"], probability.sum())
            coefficients = np.sqrt(probability / n)
            if fit < positive_count:
                compare(row["overlap"], coefficients.sum())
                continue
            seed = record["seed"]
            if "positive_amplitude_schedule" in protocol:
                validation_shots = protocol["validation_z_shots"]
                rng = np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence([0x57414C32, seed]))
                )
                counts = np.bincount(
                    rng.integers(n, size=validation_shots), minlength=n
                )
                np.testing.assert_array_equal(
                    row["validation_z_counts"],
                    counts,
                    err_msg=f"Unexpected held-out Z counts for seed {seed}",
                )
                nll = -(counts @ log_probability) / validation_shots
                compare(row["validation_z_nll"], nll)
                print(f"Seed {seed}: held-out Z NLL {nll:.6f} nats per shot")
            target_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
            target = target_rng.uniform(-np.pi, np.pi, n)
            target = np.angle(np.exp(1j * (target - target[0])))
            learned = reference_log_weight(phase[run], singleton) / 2
            learned = np.angle(np.exp(1j * (learned - learned[0])))
            error = np.angle(np.exp(1j * (learned - target)))
            compare(row["target_relative_phase"], target)
            compare(row["learned_relative_phase"], learned)
            compare(row["phase_rms_radians"], np.sqrt(np.mean(error**2)))
            compare(row["overlap"], abs(coefficients @ np.exp(1j * error)))
            direct = direct_phases(phased[run, 1:], powers)
            if positive_count == 6 or "direct_phase_overlap" in row:
                compare(
                    row["direct_phase_overlap"],
                    abs(coefficients @ np.exp(1j * (direct - target))),
                )
            compare(row["z_only_overlap"], abs(coefficients @ np.exp(-1j * target)))
            before, after = phase_training_nll(
                seed,
                phased[run, 1:],
                powers,
                direct,
                amplitude[run, fit],
                phase[run],
                partitions[run, fit],
            )
            assert np.isfinite([before, after]).all() and after < before, (
                f"Seed {seed}: expected finite and decreasing XX/XY training NLL, "
                f"got {before} -> {after}"
            )
            print(
                f"Seed {seed}: XX/XY training NLL {before:.6f} -> {after:.6f} nats per shot"
            )
    print(
        f"Verified encoding, populations, overlaps and relative phases for {count} seeds."
    )


def main():
    """Select independent published-output verification or numerical preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "outputs"
    )
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        verify_saved(args.output)


if __name__ == "__main__":
    main()
