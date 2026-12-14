# Method

## NB2D: the current representation

For a cell–gene pair, BurstKin uses a two-parameter negative-binomial model.
The model mean is

$$
\mu = r\,b\,\frac{L}{T},
$$

where `r` is a dispersion parameter, `b` a scale parameter, `L` the cell's
library size and `T` the median library size. The variance is

$$
\mathrm{Var}(X) = \mu + \frac{\mu^2}{r}.
$$

At the median library size, `mu = r * b`. The package reports this model mean
as the denoised expression value on the normalized scale.

## Features

For each cell–gene pair, the predictor receives 31 features of the gene's
expression in the cell's exact 200-neighbour feature graph:

- 26 base features: neighbourhood mean and standard deviation, 10 quantiles,
  distance-weighted mean/standard deviation/quantiles, the z-score of log1p
  library size, and gene prevalence;
- five shape features: zero fraction, log1p Fano factor, log1p CV², signed
  log1p skewness, and signed log1p excess kurtosis.

Moments, the residual velocity and UMAP use an exact 30-neighbour velocity
graph. The two graphs are built from the same PCA space; the velocity graph is
not an HVG-only graph.

## Effective burst-like coordinates

NB2D is a local representation, not a molecular three-rate fit. The package
derives effective burst-like coordinates as

$$
k_{on}^{eff} = \sqrt{1+r}-1,\qquad
k_{off}^{eff} = 1,\qquad
p_{on} = \frac{k_{on}^{eff}}{k_{on}^{eff}+k_{off}^{eff}},
$$

$$
F^{eff} = \frac{k_{on}^{eff}k_{off}^{eff}}
{k_{on}^{eff}+k_{off}^{eff}},\qquad
B^{eff} = \frac{k_{syn}^{eff}}{k_{off}^{eff}},\qquad
k_{syn}^{eff} = \frac{r b}{p_{on}}.
$$

Their product is `r b`. These are effective, neighbourhood-smoothed
coordinates; they are not molecular rate estimates.

## Residual velocity

For each selected gene, BurstKin computes neighbourhood-smoothed spliced
(`Ms`) and unspliced (`Mu`) moments and

$$
\mathrm{ratio}_g = \frac{\sum Mu}{\sum Mu + \sum Ms}.
$$

The expected new RNA is

$$
ne = k_{syn}^{eff}\,p_{on}\,\frac{L}{T}\,\mathrm{ratio}_g,
$$

with variance

$$
\mathrm{Var}[new] = ne + \frac{ne^2\,k_{off}^{eff}}
{k_{on}^{eff}(k_{on}^{eff}+k_{off}^{eff}+1)},
$$

and velocity

$$
v = \frac{Mu-ne}{\sqrt{\mathrm{Var}[new]+1}}.
$$

The field is smoothed once as `0.5 v + 0.5 kNN mean`. The velocity graph is a
cosine graph over the smoothed field.

## State transitions

For a cluster pair `(a, b)`, let `M[a,b]` be the row-normalized transition mass
and `f_b` the fraction of cells in `b`. The enrichment is

$$
E[a,b] = \frac{M[a,b]}{f_b}.
$$

The default package rule marks an edge directed when
`max(E_ab, E_ba) / min(E_ab, E_ba) >= 1.3` and `|E_ab - E_ba| > 0.05`,
matching the manuscript. `min_enrichment` (default `0.0`) optionally adds a
`max(E_ab, E_ba) >= min_enrichment` floor; pass `delta=0.0` to use only the
ratio rule. A directed edge is `correct` when it agrees with the requested
orientation and `reverse` otherwise.

## Training

The shared trunk is `31 -> 32 (Softplus) -> 32 (Softplus) -> 32 (linear)`,
followed by a two-output head (`log r`, `log b`) for NB2D or a three-output
head for the BP3 family. Training runs a fixed budget of 600 steps with Adam
(learning rate `3e-3`), 200 genes and 200 cells per step, and stratified gene
sampling by expressing-cell fraction; there is no early stopping. The fit is
amortized across cells and genes: the same network is applied to every
cell–gene pair.

Velocity fits use 2,000 HVGs for PCA, 50 PCs, a 200-neighbour feature graph and
a 30-neighbour velocity graph. Denoising fits can use all filtered genes and a
different feature graph; see {doc}`api`.

## Legacy BP3 family

The BP3 parameterisations are retained for compatibility and comparator
analyses:

| Name | Likelihood | Axes |
| --- | --- | --- |
| NB2D | negative binomial | `log mu`, `log r` |
| NB2R | negative binomial | `log mu`, `log q = log(r/b)` |
| BP3R | Beta–Poisson | `log mu_norm`, `log r = log(F/B)`, `logit p_on` |
| BP3K | Beta–Poisson | `logit p_on`, `log k_on`, `log k_syn` |
| BP3D | Beta–Poisson | `log F`, `log B`, `logit p_on` |

`NB2D` is the current default. `BP3R` is accepted by the one-call velocity
pipeline for compatibility. The BP3 variants return `kon`, `koff` and `ksyn`
layers and are consumed by the legacy denoising/null helpers; see
{doc}`api`.

## Identifiability

The NB2D parameters are **effective, neighbourhood-smoothed** quantities. A
single cell–gene count is one draw, and the molecular `kon`, `koff` and `ksyn`
are not identifiable from that draw alone. The representation is useful because
it preserves local structure and supplies a residual velocity; it is not a
per-cell molecular parameter estimator. See {doc}`tutorials/nasc_seq2` for the
denoising and velocity readouts in practice.
