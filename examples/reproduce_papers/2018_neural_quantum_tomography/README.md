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
- Each RBM has 20 visible and 20 hidden units and models the full bit space. Amplitude training starts with zero biases and normal weights of standard deviation 0.1. Each SGD update uses learning rate 0.1 and 128 Z observations drawn with replacement. Each chain starts at an observed bit string and takes one block Gibbs step (CD-1).
- Both experiments use 43,000 amplitude-training epochs. Following the [author’s training loop](https://github.com/GTorlai/nnqsr/blob/3c658b06a8b5cee7b62aa53fdcd80e69df201f08/qucumber/quantum_reconstruction.hpp), the number of minibatches per epoch is the integer part of the number of Z shots divided by the batch size. For 50 shots we use one minibatch per epoch so that the model can train. We chose 43,000 locally after testing 100,000 to 500,000 updates at 1,000 shots across three seeds. This gives 301,000 updates at 1,000 shots and 2,150,000 updates on the 6,400 Z shots of each random-phase experiment.
- The phase RBM starts with normal hidden biases and weights of standard deviation 0.1. Its visible biases encode a direct estimate that uses the W state's single-excitation structure. Conditioning on zero outcomes at every site outside the measured pair leaves the excitation on one of those two sites. For this equal-amplitude target, the conditional XX and XY parities estimate the cosine and sine of the adjacent phase difference. Taking the angle and summing the differences along the chain gives phases relative to site one. These same shots are used for training. With the amplitude frozen, each observed outcome has four local computational-basis configurations. Duplicate outcomes are grouped per setting and weighted by their shot counts in the gradient and uncentered empirical Fisher. Each phase step uses all 38 rotated settings. The phase fit takes 48 JAX natural-gradient steps with diagonal damping 0.01 and a Fisher trust radius of 0.20. The fixed schedule reports the final iterate for every seed.
- The Z-only control uses the same learned amplitudes and sets every phase to zero. The fits and initialization use only the stated training budgets. Blocked $2^{20}$-state normalization runs after training, for evaluation. The overlap is $O=\lvert\langle\Psi_W\mid\psi\rangle\rvert$, in the paper's convention. In the middle panel, each curve is one of the paper's three shot budgets. At each site we take the arithmetic mean, over seeds 0, 1, and 2, of the fitted probability that only that site is excited. Summing over sites gives the mean probability of exactly one excitation, which can be below one.

## CPU results

Positive W state, absolute overlap at the fixed 43,000-epoch endpoint. The last column gives the earlier fixed-update baseline for the same shots, initialization, and training random keys.

| Z shots | SGD updates | Seed 0 | Seed 1 | Seed 2 | Arithmetic mean | Previous mean at 200,000 updates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 43,000 | 0.70765 | 0.69580 | 0.74064 | 0.71470 | 0.89758 |
| 1,000 | 301,000 | 0.98988 | 0.99176 | 0.99196 | 0.99120 | 0.98886 |
| 5,000 | 1,677,000 | 0.99489 | 0.99007 | 0.99571 | 0.99356 | 0.98671 |
| 10,000 | 3,354,000 | 0.99391 | 0.98986 | 0.98633 | 0.99004 | 0.98586 |
| 15,000 | 5,031,000 | 0.98748 | 0.98731 | 0.99300 | 0.98927 | 0.98415 |
| 20,000 | 6,708,000 | 0.99135 | 0.99081 | 0.99557 | 0.99257 | 0.98740 |

At every budget from 1,000 to 20,000 shots, each seed improves over its own fixed-update baseline. At 50 shots the new schedule uses only 43,000 updates and all three overlaps fall. Across shot budgets the new mean peaks at 5,000, falls through 15,000 and rises again at 20,000. In the left panel each colored line connects one seed’s results. Light-gray diamonds show the arithmetic mean. The main panel and its 1,000–20,000-shot inset space the measured budgets equally.

Random-phase W state, absolute overlap at fixed fitted amplitudes.

| Seed | Z only | Direct XX/XY | After 48 phase steps |
| --- | ---: | ---: | ---: |
| 0 | 0.1600 | 0.9906 | 0.9934 |
| 1 | 0.1399 | 0.9915 | 0.9904 |
| 2 | 0.2759 | 0.9895 | 0.9891 |

With the same fitted amplitudes in each row, the 48 phase updates raise overlap for seed 0 and slightly lower it for seeds 1 and 2. Final overlaps range from 0.9891 to 0.9934. The paper reports 0.997. The independent verifier evaluates normalized training negative log-likelihood on the 38 rotated bases, in nats per shot. It falls from 4.304098 to 4.304070, from 4.312766 to 4.312737, and from 4.309456 to 4.309433 for seeds 0, 1, and 2. With amplitudes frozen, a phase adjustment can improve the fit to measured counts while lowering overlap with the exact state.

A separate phase-only diagnostic continued from the saved 48-step models using the same amplitudes and XX/XY shots. At 1,024 steps the absolute overlaps were 0.99305, 0.99027, and 0.98920 for seeds 0, 1, and 2. Their arithmetic mean was 0.99096 at 48 steps, 0.99100 at 96, 0.99095 at 384, and 0.99084 at 1,024. Training negative log-likelihood decreased for each seed at every measured checkpoint (0, 12, 24, 48, 96, 192, 384, 512, 768, and 1,024 steps). The main figure reports the original 48-step endpoint.

The released fits were produced in two stages on an Intel Core i7-13700HX CPU.

| Measured stage | Elapsed wall time | Peak working set |
| --- | ---: | ---: |
| Train 18 positive-W fits with up to two workers, from protocol registration to the last checkpoint, including checkpoint evaluations | 78.3 min | 425.8 MiB (largest individual worker) |
| Check regenerated measurements, reuse those 18 fits, train the three random-phase models, and write figures and data, from process launch to exit | 943.8 s | 632.9 MiB (single process) |

The measured stages total about 94.0 minutes. The combined peak memory of the parallel workers was not recorded. A fresh serial run of `main.py` trains all 21 amplitude models. Its end-to-end time and peak working set have not been measured for this schedule. The gallery’s 4 GB figure is a suggested memory budget. The measured environment used Python 3.11.16, JAX 0.7.0, Optax 0.2.8, NumPy 2.2.6, SciPy 1.17.1, and Matplotlib 3.11.0.

## Outputs

- [Overview](outputs/result.png) shows positive-state overlap for each seed and their arithmetic mean at six measured shot budgets (left), single-excitation probabilities at the three original budgets, with an arithmetic mean over the three seeds at each site (middle), and the three paired phase overlaps for each seed (right).
- [Relative phases](outputs/phases.png) shows target and learned phases relative to site one for every seed.
- [Metrics](outputs/metrics.json) contains the training epochs and update counts, plus each seed's overlaps, single-excitation mass, populations, and relative-phase errors.
- [Archive](outputs/raw_data.npz) stores all measurement outcomes and final RBM parameters. Its leading axis is ordered by seed (0, 1, 2). `amplitude_parameters` stores the six positive budgets in ascending shot order followed by the shared random-phase/Z-only amplitude fit. The parameter order is visible biases, hidden biases, then the row-major hidden-by-visible weights.
