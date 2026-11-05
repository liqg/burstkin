# Method

## The BP3 model

For a cell–gene pair, the promoter is either active or inactive.  The BP3
model represents the active fraction as a Beta-distributed latent variable and
the observed count as a Poisson draw:

$$
z \sim \mathrm{Beta}(k_{on}, k_{off}), \qquad
X \mid z \sim \mathrm{Poisson}\left(z\,k_{syn}\,\frac{\mathrm{lib}}{\mathrm{target\_sum}}\right).
$$

The three rates are `kon`, `koff` and `ksyn`.  The derived quantities are

$$
F = \frac{k_{on}k_{off}}{k_{on}+k_{off}}, \qquad
B = \frac{k_{syn}}{k_{off}}, \qquad
p_{on} = \frac{k_{on}}{k_{on}+k_{off}}, \qquad
\mu = F B = k_{syn}p_{on}.
$$

`F` is the composite burst frequency; it equals `kon` only when `p_on` is
small.  The package uses the composite form throughout.

## Kinetic-axis parameterisation (BP3K)

BP3K is the final model and the default for new training runs.  It keeps the
BP3 likelihood and parameterises the predictor directly on

$$
\mathrm{logit}\,p_{on}, \quad \log k_{on}, \quad \log k_{syn},
$$

with `k_off` derived as `k_on (1 - p_on) / p_on` and the physical rates
returned as `kon`, `koff` and `ksyn`.  Regularisation acts on these kinetic
axes.

## Direct-axis comparator (BP3D)

The BP3D comparator is the same BP3 likelihood parameterised on

$$
\log F, \quad \log B, \quad \mathrm{logit}\,p_{on},
$$

and reconstructs the physical rates analytically:

$$
k_{on} = \frac{F}{1-p_{on}}, \qquad
k_{off} = \frac{F}{p_{on}}, \qquad
k_{syn} = B k_{off}.
$$

This keeps the two interpretable axes separately represented during
regularisation.  The predictor still returns `kon`, `koff`, `ksyn`; existing
prediction layers and downstream code are unchanged.

## Features

The final feature set (V3) has 31 dimensions:

- 26 base features: neighbourhood mean and standard deviation, 10 quantiles,
  distance-weighted mean/standard deviation/quantiles, the z-score of log1p
  library size, and gene prevalence;
- five shape features: zero fraction, log1p Fano factor, log1p CV², signed
  log1p skewness, and signed log1p excess kurtosis.

V1 (26 features) is retained for legacy checkpoints.  Features are computed
from the raw count distribution across the cell's **exact 100-neighbour
graph** (brute-force kNN on 50 PCs, self excluded); `neighbor_means` and the
velocity/moments graph use the first 30 entries of the same exact neighbour
list.  They are not the HVG matrix.

## Model family

| Name | Likelihood | Axes |
| --- | --- | --- |
| BP3K | Beta–Poisson | `logit p_on`, `log k_on`, `log k_syn` |
| BP3D | Beta–Poisson | `log F`, `log B`, `logit p_on` |
| BP3R | Beta–Poisson | `log μ_norm`, `log r = log(F/B)`, `logit p_on` |
| NB2D | negative binomial | `log μ_norm`, `log r` |
| NB2R | negative binomial | `log μ_norm`, `log q = log(r/b)` |

The three BP3 variants share the same likelihood and physical outputs; only
the free parameterisation and regularisation axes differ.  The two NB2
variants likewise share the same likelihood and `[log r, log b]` head.
BP3K is the default for new training runs and the paper's formal kinetic
parameterisation; BP3D, BP3R, NB2D and NB2R are comparators.

## Training

The shared trunk is `31 → 32 (Softplus) → 32 (Softplus) → 32 (linear) → 3`.
Training maximises the BP3 likelihood, evaluated with 64-point Gauss–Legendre
integration.  The loss adds L2 and Jacobian smoothing on the direct axes;
Adam uses a cosine-annealed learning rate and early stopping.  Mini-batches
are stratified across genes and cells at different expression levels.  See
{doc}`api` and the source docstrings for all options.

## Identifiability

The rates are **effective, neighbourhood-smoothed** parameters, not
microscopic rate constants.  A single static count does not identify three
rates separately in absolute terms.  In independent simulations, `k_syn`,
burst size and the mean are robust; burst frequency and `p_on` are recoverable
at rank level when the truth lies on an expression-coupled manifold and, for
`p_on`, at full sequencing depth; `k_off` is not identifiable in absolute
scale.  Downstream analyses therefore report the effective axes and do not
claim absolute calibration.
