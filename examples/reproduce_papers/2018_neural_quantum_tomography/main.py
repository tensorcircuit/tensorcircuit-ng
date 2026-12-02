"""
Reproduction of "Neural-network quantum state tomography"
Link: https://arxiv.org/abs/1703.05334
Description:
Reproduce the 20-qubit W-state tomography experiments in Figure 1 using
TensorCircuit-NG, JAX and Optax. Projective measurements come from a bond-two
TensorCircuit MPS. Positive-state CD-1 updates use an adaptive learning rate.
Random-phase training uses fixed-rate CD-1 amplitude updates followed by a local
natural gradient for the phase. Exact normalization is used for evaluation.
"""

import argparse
import json
from pathlib import Path

import jax
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from measurements import (
    make_sampler,
    sample_bases,
    sample_basis,
    unpack_bits,
    w_tensors,
)
from rbm import (
    AMPLITUDE_BATCH,
    FISHER_DIAGONAL,
    PHASE_RATE,
    PHASE_STATE_AMPLITUDE_RATE,
    PHASE_STATE_AMPLITUDE_STEPS,
    PHASE_STEPS,
    POSITIVE_AMPLITUDE_SCHEDULE,
    fit_phase,
    fit_positive_amplitude,
    log_weight,
    make_amplitude_runner,
    phase_data,
)
import tensorcircuit as tc

N = 20
SEEDS = (0, 1, 2)
POPULATION_SHOTS = (50, 1000, 20000)
SHOTS = (50, 1000, 5000, 10000, 15000, 20000)
PHASE_SHOTS = 6400
VALIDATION_Z_SHOTS = 6400


def validation_z_counts(seed):
    """Sample the uniform W-state Z distribution in an independent RNG stream."""
    sequence = np.random.SeedSequence([0x57414C32, seed])
    rng = np.random.Generator(np.random.PCG64(sequence))
    return np.bincount(rng.integers(N, size=VALIDATION_Z_SHOTS), minlength=N)


def singleton_probabilities(parameters):
    """Normalize in blocks after training, then evaluate W-component probabilities."""
    K = tc.backend
    block_size = 8192

    @K.jit
    def block_partition(params, bits):
        return jax.scipy.special.logsumexp(
            log_weight(params, K.cast(bits, tc.rdtypestr))
        )

    block_totals = []
    for start in range(0, 2**N, block_size):
        bits = unpack_bits(np.arange(start, start + block_size, dtype=np.uint32), N)
        block_totals.append(block_partition(parameters, K.convert_to_tensor(bits)))
    log_partition = logsumexp(np.asarray(block_totals, dtype=np.float64))
    logits = K.numpy(log_weight(parameters, K.eye(N, dtype=tc.rdtypestr)))
    return np.exp(logits.astype(np.float64) - log_partition)


def overlap(probability, phase_difference):
    """Return the magnitude of the inner product, as in Figure 1."""
    return float(abs(np.mean(np.sqrt(N * probability) * np.exp(1j * phase_difference))))


def relative_phase(phase):
    """Reference all singleton phases to site one, using the principal angle."""
    return np.angle(np.exp(1j * (phase - phase[0])))


def run_seed(seed, sampler, run_updates):
    """Simulate the registered shot budgets and fit both experiments."""
    K = tc.backend
    positive_rng, phase_rng, target_rng = [
        np.random.default_rng(stream)
        for stream in np.random.SeedSequence(seed).spawn(3)
    ]
    positive = sample_basis(sampler, w_tensors(np.zeros(N)), SHOTS[-1], positive_rng)
    target = target_rng.uniform(-np.pi, np.pi, N)
    phased = sample_bases(sampler, target, PHASE_SHOTS, phase_rng)
    init_key, phase_init_key, key_50, key_1000, key_20000, phase_amplitude_key = (
        jax.random.split(jax.random.key(seed), 6)
    )
    fit_keys = dict(zip(POPULATION_SHOTS, (key_50, key_1000, key_20000)))
    for shots in SHOTS:
        if shots not in fit_keys:
            fit_keys[shots] = jax.random.fold_in(key_20000, shots)
    initial = 0.1 * jax.random.normal(init_key, (N * (N + 2),), dtype=np.float32)
    initial = initial.at[: 2 * N].set(0)
    phase_init = 0.1 * jax.random.normal(
        phase_init_key, initial.shape, dtype=np.float32
    )

    positive_fits = [
        fit_positive_amplitude(
            run_updates,
            K.cast(K.convert_to_tensor(unpack_bits(positive[:shots], N)), tc.rdtypestr),
            initial,
            fit_keys[shots],
        )
        for shots in SHOTS
    ]
    phase_amplitude, _, _ = run_updates(
        K.cast(K.convert_to_tensor(unpack_bits(phased[0], N)), tc.rdtypestr),
        initial,
        phase_amplitude_key,
        np.float32(PHASE_STATE_AMPLITUDE_RATE),
        np.int32(PHASE_STATE_AMPLITUDE_STEPS),
        False,
    )
    amplitudes = [parameters for parameters, _, _ in positive_fits] + [phase_amplitude]
    terms, coefficients, counts, angles = phase_data(phased, N)
    phase = fit_phase(phase_amplitude, phase_init, terms, coefficients, counts, angles)
    probabilities = np.stack([singleton_probabilities(p) for p in amplitudes])
    learned = relative_phase(
        0.5 * K.numpy(log_weight(phase, K.eye(N, dtype=tc.rdtypestr)))
    )
    target = relative_phase(target)
    phase_probability = probabilities[-1]
    validation_counts = validation_z_counts(seed)
    record = {
        "seed": seed,
        "positive": [
            {
                "shots": shots,
                "amplitude_updates": updates,
                "stop_reason": reason,
                "overlap": overlap(p, 0),
                "single_excitation_mass": float(p.sum()),
                "populations": p.tolist(),
            }
            for shots, (_, updates, reason), p in zip(
                SHOTS, positive_fits, probabilities[:-1]
            )
        ],
        "complex": {
            "validation_z_counts": validation_counts.tolist(),
            "validation_z_nll": -float(validation_counts @ np.log(phase_probability))
            / VALIDATION_Z_SHOTS,
            "overlap": overlap(phase_probability, learned - target),
            "z_only_overlap": overlap(phase_probability, -target),
            "direct_phase_overlap": overlap(
                phase_probability, K.numpy(angles) - target
            ),
            "single_excitation_mass": float(phase_probability.sum()),
            "phase_rms_radians": float(
                np.sqrt(np.mean(np.angle(np.exp(1j * (learned - target))) ** 2))
            ),
            "target_relative_phase": target.tolist(),
            "learned_relative_phase": learned.tolist(),
            "populations": phase_probability.tolist(),
        },
    }
    raw = {
        "positive_z": positive,
        "phased_bases": phased,
        "amplitude_parameters": np.stack([K.numpy(p) for p in amplitudes]),
        "phase_parameters": K.numpy(phase),
    }
    return record, raw


def plot_results(records, output):
    """Plot the effect of shot count and the information from rotated bases."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    values = np.array([[r["overlap"] for r in row["positive"]] for row in records])
    markers = ("o", "s", "^")
    shot_labels = ["50", "1k", "5k", "10k", "15k", "20k"]
    for row, overlaps, marker in zip(records, values, markers):
        axes[0].plot(
            shot_labels,
            overlaps,
            marker=marker,
            linewidth=1,
            label=f"Seed {row['seed']}",
        )
    axes[0].plot(
        shot_labels, values.mean(axis=0), "D--", color="#b8b8b8", zorder=1, label="Mean"
    )
    axes[0].set(
        xlabel="Z training shots (equally spaced budgets)",
        ylabel="Overlap",
        title="Positive W · adaptive amplitude learning rate",
    )
    detail = axes[0].inset_axes([0.45, 0.33, 0.50, 0.32])
    for overlaps, marker in zip(values, markers):
        detail.plot(
            shot_labels[1:], overlaps[1:], marker=marker, linewidth=1, markersize=3
        )
    detail.plot(
        shot_labels[1:],
        values.mean(axis=0)[1:],
        "D--",
        color="#b8b8b8",
        markersize=3,
        zorder=1,
    )
    detail.tick_params(labelsize=8)
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)
    sites = np.arange(1, N + 1)
    for shots in POPULATION_SHOTS:
        index = SHOTS.index(shots)
        populations = [row["positive"][index]["populations"] for row in records]
        axes[1].plot(
            sites, np.mean(populations, axis=0), ".-", label=f"{shots:,} shots"
        )
    axes[1].axhline(1 / N, color="0.3", linestyle=":", label="Exact")
    axes[1].margins(y=0.30)
    axes[1].set(
        xlabel="Excited site",
        xticks=[1, 5, 10, 15, 20],
        ylabel="Unconditional probability",
        title="Single-excitation populations\nArithmetic mean over three seeds",
        ylim=(0, None),
    )
    axes[1].legend(loc="upper center", ncol=2, fontsize=8)
    zoom = axes[2].inset_axes([0.55, 0.16, 0.40, 0.35])
    for row, marker in zip(records, markers):
        phase = row["complex"]
        paired = [
            phase["z_only_overlap"],
            phase["direct_phase_overlap"],
            phase["overlap"],
        ]
        (line,) = axes[2].plot(
            range(3), paired, marker=marker, label=f"Seed {row['seed']}"
        )
        zoom.plot([1, 2], paired[1:], marker=marker, color=line.get_color())
    zoom.set(xticks=[1, 2], xticklabels=["Direct", "48 steps"])
    zoom.tick_params(labelsize=8)
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].set(
        xticks=[0, 1, 2],
        xticklabels=["Z only", "Direct XX/XY", f"{PHASE_STEPS} phase updates"],
        ylim=(0, 1.04),
        ylabel="Overlap",
        title=f"Random-phase W\n{PHASE_SHOTS:,} shots per basis · {2 * N - 1} bases",
    )
    fig.suptitle("W-state tomography at 20 qubits · three seeds")
    fig.savefig(output / "result.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, len(SEEDS), figsize=(12, 3.7), layout="constrained", sharey=True
    )
    for ax, row in zip(axes, records):
        values = row["complex"]
        ax.plot(sites, values["target_relative_phase"], "o", color="0.2", label="Exact")
        ax.plot(
            sites,
            values["learned_relative_phase"],
            "x",
            color="#c84e36",
            label="Learned",
        )
        ax.set(
            xlabel="Excited site",
            ylim=(-3.4, 3.4),
            title=f"Seed {row['seed']} · overlap {values['overlap']:.3f}",
        )
    axes[0].set_ylabel("Phase relative to site 1 (rad)")
    axes[0].legend()
    fig.suptitle("Random-phase W · 6,400 training shots per basis")
    fig.savefig(output / "phases.png", dpi=160)
    plt.close(fig)


def save_results(records, samples, output):
    """Write the protocol, measurements, fitted parameters and both figures."""
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "protocol": {
            "qubits": N,
            "seeds": SEEDS,
            "positive_shots": SHOTS,
            "phase_shots_per_basis": PHASE_SHOTS,
            "phase_bases": 2 * N - 1,
            "validation_z_shots": VALIDATION_Z_SHOTS,
            "positive_amplitude_schedule": POSITIVE_AMPLITUDE_SCHEDULE,
            "phase_state_amplitude_steps": PHASE_STATE_AMPLITUDE_STEPS,
            "phase_state_amplitude_rate": PHASE_STATE_AMPLITUDE_RATE,
            "amplitude_batch": AMPLITUDE_BATCH,
            "phase_steps": PHASE_STEPS,
            "phase_trust_radius": PHASE_RATE,
            "fisher_diagonal": FISHER_DIAGONAL,
        },
        "records": records,
    }
    np.savez_compressed(
        output / "raw_data.npz",
        **{key: np.stack([row[key] for row in samples]) for key in samples[0]},
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(records, output)


def main():
    """Run the registered experiment and save its figure data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "outputs"
    )
    output = parser.parse_args().output
    matplotlib.use("Agg")
    tc.set_backend("jax")
    sampler = make_sampler()
    run_updates = make_amplitude_runner()
    records, samples = zip(*(run_seed(seed, sampler, run_updates) for seed in SEEDS))
    save_results(records, samples, output)


if __name__ == "__main__":
    main()
