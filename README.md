# Automated Denoising Score Matching for Nonlinear Diffusions

A from-scratch 1D implementation of **local denoising score matching (local-DSM)** from
[*What's the Score? Automated Denoising Score Matching for Nonlinear Diffusions*](https://proceedings.mlr.press/v235/singhal24a.html)
(Singhal, Goldstein & Ranganath, ICML 2024).

**Authors:** Mohammed Basit Warsi (2024UCS0101), Tanmay Sharma (2024UCS0113)

---

## Motivation

Denoising score matching (DSM) is the standard way to train diffusion models, but it needs the score of the
transition kernel $\nabla_{y_t}\log q(y_t \mid y_0)$. For **linear** SDEs this kernel is Gaussian, so the score is
available in closed form. For **nonlinear** SDEs it is not Gaussian, and getting it means solving the Fokker–Planck
equation, which is infeasible in high dimensions. The alternative, implicit score matching (ISM), needs the divergence
of the score network and relies on the noisy Hutchinson trace estimator.

The paper's fix, local-DSM, works in two steps:

1. Use short transitions $q(y_t \mid y_s)$ with $s$ close to $t$, instead of $q(y_t \mid y_0)$.
2. Linearize the drift around $y_s$ with a first-order Taylor expansion. The short transition then becomes Gaussian,
   and its mean and variance come from simple ODEs, so the score is $-\varepsilon/\sigma$.

## What this repo does

We apply the method to a 1D nonlinear SDE with a double-well drift:

$$
dy_t = (y_t - y_t^3)\,dt + \sqrt{2}\,dW_t
$$

Its stationary distribution is non-Gaussian:

$$
p_\infty(y) = \frac{1}{Z}\exp\!\left(\frac{y^2}{2} - \frac{y^4}{4}\right), \qquad s_\infty(y) = \nabla_y \log p_\infty(y) = y - y^3 .
$$

The data distribution is a Gaussian mixture:

$$
p_{\text{data}} = \tfrac{1}{2}\,\mathcal{N}(-2,\,0.5^2) + \tfrac{1}{2}\,\mathcal{N}(2,\,1^2).
$$

## Method summary

**Local linearization.** Around a reference state $y_s$, the drift $f(y) = y - y^3$ is replaced by an affine function:

$$
f(y) \approx c + A\,y, \qquad A = 1 - 3y_s^2, \qquad c = 2y_s^3 .
$$

This gives a locally linear SDE, $dy_t = (c + A y_t)\,dt + \sqrt{2}\,dW_t$, with a Gaussian transition
$\hat q(y_t \mid y_s) = \mathcal{N}(m_{t|s}, P_{t|s})$. With $\Delta = t - s$:

$$
m_{t|s} = e^{A\Delta}\,y_s + c\,\frac{e^{A\Delta} - 1}{A}, \qquad
P_{t|s} = \frac{e^{2A\Delta} - 1}{A}.
$$

When $A \to 0$ the limits are $m_{t|s} = y_s + c\Delta$ and $P_{t|s} = 2\Delta$.

**Transition score.** Sampling $y_t = m_{t|s} + \sigma_{t|s}\,\varepsilon$ with $\sigma_{t|s} = \sqrt{P_{t|s}}$ and
$\varepsilon \sim \mathcal{N}(0, 1)$, the target score is

$$
\nabla_{y_t}\log \hat q(y_t \mid y_s) = -\frac{y_t - m_{t|s}}{P_{t|s}} = -\frac{\varepsilon}{\sigma_{t|s}} .
$$

**Time schedule.** The pair $(s, t)$ is chosen from the accumulated diffusion rather than a fixed gap:

$$
\int_{s(t)}^{t} g^2(\tau)\,d\tau = \lambda .
$$

Here $g^2 = 2$, so the gap is $t - s = \lambda/2$. We use $\lambda = 0.1$ and set $s(t) = \max(0,\, t - \lambda/2)$.

**Local-DSM loss.** For one sample, with $gg^\top = 2$ in 1D:

$$
\mathcal{L}(x,\theta) = \tfrac{1}{2}\big\|s_\theta(y_t,t) - \nabla\log\hat q\big\|_{gg^\top}^2
- \tfrac{1}{2}\big\|\nabla\log\hat q\big\|_{gg^\top}^2 - \nabla_y\!\cdot f(y_t,t),
$$

which simplifies to

$$
\mathcal{L}(x,\theta) = \big(s_\theta(y_t,t) - \nabla\log\hat q\big)^2 - \big(\nabla\log\hat q\big)^2 - (1 - 3y_t^2).
$$

**ELBO estimate.**

$$
\log p_\theta(x) \;\ge\; -T\,\mathcal{L}(x,\theta) + \log \pi_\theta(y_T).
$$

**Generation.** Starting from the double-well prior $\pi_\theta \propto \exp(y^2/2 - y^4/4)$, we integrate the reverse SDE
with Euler–Maruyama:

$$
dz_\tau = \big[\,2\,s_\theta(z_\tau, T-\tau) - (z_\tau - z_\tau^3)\,\big]\,d\tau + \sqrt{2}\,dW_\tau, \qquad \tau: 0 \to T .
$$

### Pipeline in the notebook

| Step | What happens |
|------|--------------|
| 1. SDE setup | Fokker–Planck equation, stationary density, analytical score |
| 2. Simulation | Euler–Maruyama simulation of 5000 paths, compared with the stationary density |
| 3. Local linearization | Affine drift $c + Ay$ around $y_s$ |
| 4. Gaussian transition | Closed-form $m_{t|s}$, $P_{t|s}$ and the score |
| 5. Time schedule | $s(t)$ from the accumulated-diffusion rule |
| 6. Algorithm 1 | Simulate the true SDE to $s$, take a Gaussian hop $s \to t$, get the target score |
| 7. Algorithm 2 | Local-DSM loss and ELBO estimate |
| 8. Training | Small MLP score network with a residual $y - y^3$ term |
| 9. Generation | Reverse SDE from the double-well prior, compared against $p_{\text{data}}$ |

## Repository structure

```
.
├── LICENSE
├── README.md
├── Slides.pdf                # Project presentation slides
└── non_linear.ipynb           # Full implementation and experiments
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
| Horizon $T$ | 5.0 |
| Generation step `dt` | 0.001 |
| Training step `train_dt` | 0.01 |
| Schedule constant $\lambda$ | 0.1 |
| Batch size | 1024 |
| Iterations | 10,000 |
| Learning rate | 1e-3 (Adam) |

## Results

Samples from the reverse SDE, started from the analytical double-well prior, recover the bimodal structure of
$p_{\text{data}}$ (modes near $-2$ and $+2$). See the notebook and slides for the histograms.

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

## License and Attribution

**Implementation.** The code, notebook, and accompanying notes in this
repository are original work by Mohammed Basit Warsi and Tanmay Sharma, and
are released under the [MIT License](LICENSE).

**Method.** The local denoising score matching (local-DSM) method implemented
here was developed by Raghav Singhal, Mark Goldstein, and Rajesh Ranganath in
[*What's the Score? Automated Denoising Score Matching for Nonlinear
Diffusions*](https://proceedings.mlr.press/v235/singhal24a.html) (ICML 2024).
All credit for the method, algorithms, and underlying ideas belongs to them.
This repository is an independent, from-scratch 1D re-implementation for a
course project and is not affiliated with or endorsed by the original authors.

The [MIT License](LICENSE) applies only to the code and materials we authored.
It does not apply to the original paper, which remains the property of its
authors and publisher. If you use this work, please cite the original paper:

    @inproceedings{singhal2024score,
      title     = {What's the Score? Automated Denoising Score Matching for Nonlinear Diffusions},
      author    = {Singhal, Raghav and Goldstein, Mark and Ranganath, Rajesh},
      booktitle = {Proceedings of the 41st International Conference on Machine Learning},
      series    = {PMLR},
      volume    = {235},
      year      = {2024}
    }
