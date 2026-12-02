# W-state tomography with restricted Boltzmann machines

This example reproduces the 20-qubit W-state experiments in Figure 1 of [Torlai et al.](https://arxiv.org/abs/1703.05334). The positive-state experiment measures how shot count affects the learned populations and overlap. The random-phase experiment compares three phase estimates at fixed fitted amplitudes: zero relative phases (Z only), a direct estimate from adjacent XX/XY measurements, and the estimate after 48 natural-gradient updates.

## Run and verify

Use TensorCircuit-NG from this checkout with JAX, Optax, NumPy, SciPy, and Matplotlib. From the repository root, after installing the project in your environment, run

```sh
example=examples/reproduce_papers/2018_neural_quantum_tomography
export PYTHONPATH=.
export JAX_PLATFORMS=cpu
export JAX_ENABLE_COMPILATION_CACHE=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python "$example/verify.py" --preflight
python "$example/main.py" --output rerun
python "$example/verify.py" --output rerun
```

On PowerShell, set the same environment variables with `$env:NAME = 'value'` and set `$example = 'examples/reproduce_papers/2018_neural_quantum_tomography'`. Omit `--output` to use this example's `outputs/` directory. Run `python "$example/verify.py"` to check the supplied archive. The verifier checks the registered protocol and a SHA-256 digest of the positive and random-phase measurement streams for each seed before recomputing the reported metrics. Exact stream identity refers to the registered seeds and sampler. The preflight exercises the positive schedule's gate, rate changes and stopping conditions. It also checks all 20 encoded singleton outcomes through the sampler and NPZ round trip, 20,000 additional Z draws, small-system XX/XY probabilities and signs, and a phase gradient and natural-gradient update against dense NumPy references.

## Measurement and training

- The positive experiment uses nested prefixes of the same Z measurement stream for each seed. We use the paper's 50, 1,000, and 20,000-shot population budgets and add 5,000, 10,000, and 15,000 shots to resolve the overlap trend. Each fit starts from the same per-seed initial parameters with its own training random key. For the phase-augmented state, the 39 settings are Z followed by XX and XY on each of the 19 neighboring pairs. Each setting has 6,400 shots (249,600 total per seed). Target angles are sampled uniformly on $[-\pi,\pi)$. The targets generate the measurements and enter the final evaluation. The fit uses the saved shot streams.
- A bond-two MPS generates each measurement with TensorCircuit's single-shot sampler. JIT and vmap share the dynamic MPS tensors across fixed-size shot blocks. TensorCircuit's H and S-dagger gates implement the basis changes. Saved outcomes are uint32, with site one at the most significant used bit.
- Each RBM has 20 visible and 20 hidden units and models the full bit space. The amplitude parameters start with zero biases and normal weights of standard deviation 0.1. Each Optax SGD update draws 128 Z observations with replacement. Starting each chain at an observed bit string, we take one block Gibbs step (CD-1).
- The positive-W fit uses the same training-based learning-rate rule at all six shot budgets. It starts at 1.0 and averages the CD-1 reconstruction cross-entropy over windows of 2,000 updates. The first window below 25% of the initial window mean opens the gate and sets the reference. A decrease of more than 25% from the current reference sets a new reference and resets the patience counter. After two consecutive windows without such a decrease the fit switches to 0.3, then to 0.09, resetting the reference and patience at each switch. The next plateau at 0.09 ends training. Each fit also has a 60,000-update cap. All stopping decisions use training minibatches.
- The random-phase amplitude fit uses a constant learning rate of 1.0 and 150,000 updates. We chose this budget in a separate comparison using 6,400 additional independent Z shots per seed. In this W state the exact Z measurement is uniform over the 20 single-excitation outcomes. To replicate the validation draw we use `Generator(PCG64(SeedSequence([0x57414C32, seed])))` and draw 6,400 integers from 0 through 19 in site order. The default run evaluates the fixed budget and saves the validation counts and mean negative log-likelihood (NLL, in nats per shot). These extra samples are used only for scoring.
- The phase RBM starts with normal hidden biases and weights of standard deviation 0.1. Its visible biases encode a direct estimate that uses the W state's single-excitation structure. Conditioning on zero outcomes at every site outside the measured pair leaves the excitation on one of those two sites. For this equal-amplitude target, the conditional XX and XY parities estimate the cosine and sine of the adjacent phase difference. Taking the angle and summing the differences along the chain gives phases relative to site one. These same shots are used for training. With the amplitude frozen, each observed outcome has four local computational-basis configurations. Duplicate outcomes are grouped per setting and weighted by their shot counts in the gradient and uncentered empirical Fisher. Each phase step uses all 38 rotated settings. The phase fit takes 48 JAX natural-gradient steps with diagonal damping 0.01 and a Fisher trust radius of 0.20. The fixed schedule reports the final iterate for every seed.
- The Z-only control uses the same learned amplitudes and sets every phase to zero. The fits use the stated training budgets. Both targets enter final overlap evaluation. Blocked $2^{20}$-state normalization runs after training, for evaluation. The overlap is $O=\lvert\langle\Psi_W\mid\psi\rangle\rvert$, in the paper's convention. In the middle panel, each curve is one of the paper's three shot budgets. At each site we take the arithmetic mean, over seeds 0, 1, and 2, of the fitted probability that only that site is excited. Summing over sites gives the mean probability of exactly one excitation, which can be below one.

## Selecting the random-phase amplitude budget

We scored the same saved checkpoints on the training and validation Z samples. The original candidate budgets, in thousands of updates, were 0, 25, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1,000, 1,500 and 2,150. For each scoring set we first found the checkpoint with the lowest three-seed mean NLL. For every candidate we then computed its paired NLL differences from that checkpoint across seeds and chose the earliest candidate whose mean difference was at most one standard error of those differences.

| Constant learning rate | Updates selected by training NLL | Updates selected by held-out NLL |
| ---: | ---: | ---: |
| 0.1 | 500,000 | 1,000,000 |
| 1.0 | 50,000 | 150,000 |

With the held-out data and rule fixed, raising the learning rate reduced the selected budget by 85%. The 150,000-update fit also had the lowest mean held-out NLL on a finer grid of 22 checkpoints, where 35,000 updates was the earliest point within the paired threshold. Selection used the recorded trajectories retrospectively. A default run trains directly to 150,000 updates.

## CPU results

The positive-W panel shows the absolute overlap of each fit. The update counts are listed in seed order (0, 1, 2). All 18 fits met the training stopping criterion.

| Z shots | Updates by seed | Seed 0 | Seed 1 | Seed 2 | Mean overlap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 50 | 34k, 30k, 38k | 0.92373 | 0.92245 | 0.85191 | 0.89936 |
| 1,000 | 38k, 36k, 34k | 0.99429 | 0.99550 | 0.99467 | 0.99482 |
| 5,000 | 36k, 32k, 38k | 0.99254 | 0.99430 | 0.99161 | 0.99281 |
| 10,000 | 36k, 36k, 36k | 0.99429 | 0.99423 | 0.99309 | 0.99387 |
| 15,000 | 36k, 36k, 40k | 0.99411 | 0.99392 | 0.99458 | 0.99420 |
| 20,000 | 36k, 32k, 38k | 0.99515 | 0.99414 | 0.99454 | 0.99461 |

The gray curve is the three-seed arithmetic mean. The high-shot means range from 0.99281 to 0.99482 across 1,000–20,000 shots. For comparison, constant-rate SGD at 1.0 for 30,000 updates gave mean overlaps of 0.89628, 0.99108 and 0.99122 at 50, 1,000 and 20,000 shots. With the constant-rate controls run to each adaptive fit's actual stop, the adaptive fit improved all nine paired overlaps.

The random-phase panel holds the fitted amplitudes fixed within each seed. The Z validation NLL is measured after amplitude training, and the last three columns give complete-state overlaps.

| Seed | Held-out Z NLL | Z only | Direct XX/XY | After 48 phase updates |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3.023151 | 0.135989 | 0.989521 | 0.991479 |
| 1 | 3.011275 | 0.159858 | 0.994842 | 0.994635 |
| 2 | 3.029632 | 0.280309 | 0.986627 | 0.987183 |

After 48 phase updates, mean overlap is 0.99110, compared with the paper's reported 0.997. The rotated-basis training NLL decreases for all three seeds. Overlap increases for seeds 0 and 2 and decreases slightly for seed 1. Relative to the previous 2,150,000-update default, the 150,000-update amplitude fit uses 93% fewer updates and gives a similar mean complete-state overlap (previously 0.99096).

A fresh serial run on an Intel Core i7-13700HX CPU under Windows took **177.4 s** from Python process launch to exit and reached a **782.8 MiB** peak working set. The measurement includes sampling, 18 positive and three random-phase amplitude fits, three 48-step phase fits, final scoring and writing both figures and data files. The process peak working set was read every 50 ms. The JAX persistent compilation cache was disabled. The separate checkpoint-selection experiments and verification commands are separate from this measurement. The gallery lists 4 GB as a suggested memory budget. The measured environment used Python 3.11.16, JAX 0.7.0, Optax 0.2.8, NumPy 2.2.6, SciPy 1.17.1 and Matplotlib 3.11.0.

## Outputs

- [Overview](outputs/result.png) shows positive-state overlap for each seed and their arithmetic mean at six measured shot budgets (left), single-excitation probabilities at the three original budgets, with an arithmetic mean over the three seeds at each site (middle), and the three paired phase overlaps for each seed (right).
- [Relative phases](outputs/phases.png) shows target and learned phases relative to site one for every seed.
- [Metrics](outputs/metrics.json) contains the learning-rate schedules, realized per-fit update counts and stop reasons, the random-phase validation Z counts and NLL, and each seed's overlaps, single-excitation mass, populations, and relative-phase errors.
- [Archive](outputs/raw_data.npz) stores all measurement outcomes and final RBM parameters. Its leading axis is ordered by seed (0, 1, 2). `amplitude_parameters` stores the six positive budgets in ascending shot order followed by the shared random-phase/Z-only amplitude fit. The parameter order is visible biases, hidden biases, then the row-major hidden-by-visible weights.
