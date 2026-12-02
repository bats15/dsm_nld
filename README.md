# Automated Denoising Score Matching for Nonlinear Diffusions

A from-scratch 1D implementation of **local denoising score matching (local-DSM)** from
[*What's the Score? Automated Denoising Score Matching for Nonlinear Diffusions*](https://proceedings.mlr.press/v235/singhal24a.html)
(Singhal, Goldstein & Ranganath, ICML 2024).

**Authors:** Mohammed Basit Warsi (2024UCS0101), Tanmay Sharma (2024UCS0113)

---

## Motivation

Denoising score matching (DSM) is the standard way to train diffusion models, but it needs the score of the
transition kernel `$∇ log q(y_t | y_0)$`. For **linear** SDEs this kernel is Gaussian, so the score is available in
closed form. For **nonlinear** SDEs it is not Gaussian, and getting it means solving the Fokker–Planck equation,
which is infeasible in high dimensions. The alternative, implicit score matching (ISM), needs the divergence of the
score network and relies on the noisy Hutchinson trace estimator.

The paper's fix, local-DSM, works in two steps:

1. Use short transitions `q(y_t | y_s)` with `s` close to `t`, instead of `q(y_t | y_0)`.
2. Linearize the drift around `y_s` with a first-order Taylor expansion. The short transition then becomes Gaussian,
   and its mean and variance come from simple ODEs, so the score is `−ε/σ`.

## What this repo does

We apply the method to a 1D nonlinear SDE with a double-well drift:

```
dy_t = (y_t − y_t³) dt + √2 dW_t
```

whose stationary distribution is non-Gaussian: `p∞(y) ∝ exp(y²/2 − y⁴/4)`.

The data distribution is a Gaussian mixture: `p_data = ½ N(−2, 0.5) + ½ N(2, 1)`.

The notebook walks through the full pipeline:

| Step | What happens |
|------|--------------|
| 1. SDE setup | Fokker–Planck equation, stationary density, analytical score `y − y³` |
| 2. Simulation | Euler–Maruyama simulation of 5000 paths, compared with the stationary density |
| 3. Local linearization | `f(y) ≈ c + A y` with `A = 1 − 3y_s²`, `c = 2y_s³` |
| 4. Gaussian transition | Closed-form mean `m_{t|s}` and variance `P_{t|s}`, giving the score `−(y_t − m)/P` |
| 5. Time schedule | `s(t)` chosen so that `∫ g² dτ = λ` (here `λ = 0.1`) |
| 6. Algorithm 1 | Simulate the true SDE to `s`, then take a Gaussian hop `s → t` and get the target score |
| 7. Algorithm 2 | Local-DSM loss and ELBO estimate |
| 8. Training | Small MLP score network with a residual `y − y³` term |
| 9. Generation | Reverse SDE started from the double-well prior, evaluated against `p_data` |

## Repository structure

```
.
├── non_linear.ipynb          # Full implementation and experiments
├── docs/
│   ├── Final_mfdm.pdf        # Project presentation slides
│   └── singhal24a.pdf        # Reference paper
└── README.md
```

## Getting started

```bash
git clone https://github.com/bats15/dsm_nld.git
cd dsm_nld
pip install numpy scipy matplotlib torch jupyter
jupyter notebook non_linear.ipynb
```

Run the cells top to bottom. Training uses 10,000 iterations with batch size 1024 and runs on CPU.

### Key hyperparameters

| Parameter | Value |
|-----------|-------|
| Horizon `T` | 5.0 |
| Generation step `dt` | 0.001 |
| Training step `train_dt` | 0.01 |
| Schedule constant `λ` | 0.1 |
| Batch size | 1024 |
| Iterations | 10,000 |
| Learning rate | 1e-3 (Adam) |

## Results

Samples from the reverse SDE, started from the analytical double-well prior, recover the bimodal structure of
`p_data` (modes near −2 and +2). See the notebook and slides for the histograms.

## Reference

```bibtex
@inproceedings{singhal2024score,
  title     = {What's the Score? Automated Denoising Score Matching for Nonlinear Diffusions},
  author    = {Singhal, Raghav and Goldstein, Mark and Ranganath, Rajesh},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  series    = {PMLR},
  volume    = {235},
  year      = {2024}
}
```

## Acknowledgements

All credit for the method goes to the original authors. This repository is a course project re-implementation in 1D.
