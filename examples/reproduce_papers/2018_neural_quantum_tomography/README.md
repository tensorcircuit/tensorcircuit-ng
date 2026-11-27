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

On PowerShell, set the same environment variables with `$env:NAME = 'value'` and set `$example = 'examples/reproduce_papers/2018_neural_quantum_tomography'`. Omit `--output` to use this example's `outputs/` directory. Run `python "$example/verify.py"` to check the supplied archive. The preflight checks all 20 encoded singleton outcomes through the sampler and NPZ round trip, 20,000 additional Z draws, small-system XX/XY probabilities and signs, and a phase gradient and natural-gradient update against dense NumPy references.

## Measurement and training

- The positive experiment uses nested prefixes of the same Z measurement stream for each seed. We use the paper's 50, 1,000, and 20,000-shot population budgets and add 5,000, 10,000, and 15,000 shots to resolve the overlap trend. Each fit starts from the same per-seed initial parameters with its own training random key. For the phase-augmented state, the 39 settings are Z followed by XX and XY on each of the 19 neighboring pairs. Each setting has 6,400 shots (249,600 total per seed). Target angles are sampled uniformly on $[-\pi,\pi)$. The targets generate the measurements and enter the final evaluation. The fit uses the saved shot streams.
- A bond-two MPS generates each measurement with TensorCircuit's single-shot sampler. JIT and vmap share the dynamic MPS tensors across fixed-size shot blocks. TensorCircuit's H and S-dagger gates implement the basis changes. Saved outcomes are uint32, with site one at the most significant used bit.
- Each RBM has 20 visible and 20 hidden units and models the full bit space. The amplitude model starts with zero biases and normal weights of standard deviation 0.1. It uses 200,000 SGD updates at rate 0.1, with 128 observations drawn with replacement from the assigned Z stream per update. Each chain starts at an observed bit string and takes one batched block Gibbs step to produce the model sample (CD-1).
- The phase RBM starts with normal hidden biases and weights of standard deviation 0.1. Its visible biases encode a direct estimate that uses the W state's single-excitation structure. Conditioning on zero outcomes at every site outside the measured pair leaves the excitation on one of those two sites. For this equal-amplitude target, the conditional XX and XY parities estimate the cosine and sine of the adjacent phase difference. Taking the angle and summing the differences along the chain gives phases relative to site one. These same shots are used for training. With the amplitude frozen, each observed outcome has four local computational-basis configurations. Duplicate outcomes are grouped per setting and weighted by their shot counts in the gradient and uncentered empirical Fisher. Each phase step uses all 38 rotated settings. The phase fit takes 48 JAX natural-gradient steps with diagonal damping 0.01 and a Fisher trust radius of 0.20. The fixed schedule reports the final iterate for every seed.
- The Z-only control uses the same learned amplitudes and sets every phase to zero. The fits and initialization use only the stated training budgets. Blocked $2^{20}$-state normalization runs after training, for evaluation. The overlap is $O=\lvert\langle\Psi_W\mid\psi\rangle\rvert$, in the paper's convention. In the middle panel, each curve is one of the paper's three shot budgets. At each site we take the arithmetic mean, over seeds 0, 1, and 2, of the fitted probability that only that site is excited. Summing over sites gives the mean probability of exactly one excitation, which can be below one.

## CPU results

Positive W state, absolute overlap by Z training budget.

| Shots | Seed 0 | Seed 1 | Seed 2 | Arithmetic mean |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.92382 | 0.91682 | 0.85211 | 0.89758 |
| 1,000 | 0.98641 | 0.99029 | 0.98989 | 0.98886 |
| 5,000 | 0.98551 | 0.98739 | 0.98722 | 0.98671 |
| 10,000 | 0.98683 | 0.98594 | 0.98481 | 0.98586 |
| 15,000 | 0.98370 | 0.98419 | 0.98455 | 0.98415 |
| 20,000 | 0.98665 | 0.98748 | 0.98808 | 0.98740 |

Across the measured budgets from 1,000 to 15,000 shots, mean overlap decreases. All three seeds then rise from 15,000 to 20,000 shots. The left panel and its inset space the shot budgets equally. Each colored line connects one seed’s measured overlaps, and light-gray diamonds joined by a dashed line show their arithmetic mean. The inset expands the 1,000–20,000-shot range.

Random-phase W state, absolute overlap at fixed fitted amplitudes.

| Seed | Z only | Direct XX/XY | After 48 phase steps |
| --- | ---: | ---: | ---: |
| 0 | 0.1290 | 0.9829 | 0.9475 |
| 1 | 0.1382 | 0.9869 | 0.9719 |
| 2 | 0.2595 | 0.9832 | 0.9625 |

All entries are absolute overlaps. Each seed uses one fitted amplitude model for all three phase columns. The direct estimate reaches 0.9829–0.9869. The 48 updates lower the training negative log-likelihood from 4.2845, 4.2863, and 4.2869 to 4.2832, 4.2857, and 4.2858 nats per observation for seeds 0, 1, and 2, respectively. A float64 replay of the initial and final schedules showed a decrease in normalized training NLL at each phase update. Overlap falls for every seed, ending at 0.9475–0.9719; the paper reports 0.997. With imperfect amplitudes held fixed, phase updates can partly compensate for amplitude errors in the rotated-basis probabilities. This can improve agreement with the measured counts while moving the reconstructed state farther from the target.

A first run of 100,000 amplitude updates gave 20,000-shot overlaps of 0.9437, 0.9466, and 0.9428 and all-bases phase overlaps of 0.8136, 0.7856, and 0.6163. For the original three budgets, doubling the updates lowered the measured training Z negative log-likelihood on the same observations. At 20,000 shots, it moved from 3.1141, 3.1110, and 3.1182 to 3.0270, 3.0316, and 3.0259 nats per observation. For the positive W state, the 20,000-shot models assign 0.9802–0.9854 probability to the single-excitation sector. Going from 1,000 to 20,000 shots slightly increases overlap for seed 0 and slightly decreases it for seeds 1 and 2.

The six-budget run took **585.7 s** and reached **788.3 MiB** peak resident memory on a Windows CPU (Intel Core i7-13700HX). Wall time runs from launching a fresh Python process through process exit, including imports, JAX compilation, sampling, training, synchronization, and saving the figures and data. Peak memory is the experiment process's Windows peak working set. The gallery's 4 GB figure is a conservative memory budget allowing for the Python environment and runtime variability; the minimum was not benchmarked. Preflight, independent verification, and gallery generation run separately. The measured environment used Python 3.11.16, JAX 0.7.0, Optax 0.2.8, NumPy 2.2.6, SciPy 1.17.1, and Matplotlib 3.11.0.

## Outputs

- [Overview](outputs/result.png) shows positive-state overlap for each seed and their arithmetic mean at six measured shot budgets (left), single-excitation probabilities at the three original budgets, with an arithmetic mean over the three seeds at each site (middle), and the three paired phase overlaps for each seed (right).
- [Relative phases](outputs/phases.png) shows target and learned phases relative to site one for every seed.
- [Metrics](outputs/metrics.json) contains each seed's overlaps, single-excitation mass, populations, and relative-phase errors.
- [Archive](outputs/raw_data.npz) stores all measurement outcomes and final RBM parameters. Its leading axis is ordered by seed (0, 1, 2). `amplitude_parameters` stores the six positive budgets in ascending shot order followed by the shared random-phase/Z-only amplitude fit. The parameter order is visible biases, hidden biases, then the row-major hidden-by-visible weights.
