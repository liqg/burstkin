# BurstKin

**Per-cell transcriptional burst kinetics from single-cell RNA-seq.**

BurstKin is an amortised inference framework for the Beta–Poisson (BP3)
generative model of transcriptional bursting.  A shared neural network maps
local-neighbourhood expression features to per-cell kinetic parameters
(`kon`, `koff`, `ksyn`), from which burst frequency, burst size, a denoised
expression value and a synthesis-flux velocity follow.

```{toctree}
:maxdepth: 2

install
quickstart
method
velocity
api
howto
faq
```

## At a glance

- **Model:** BP3K, BP3D and BP3R Beta–Poisson parameterisations, with matched
  NB2D and NB2R negative-binomial comparators.
- **Input:** an AnnData object with raw counts (Cell Ranger H5, matrix market,
  or an existing AnnData).
- **Output:** per-cell `layers['kon']`, `layers['koff']`, `layers['ksyn']`.
- **Readouts:** denoised expression, burst frequency and size, and burst
  velocity with or without spliced/unspliced data.
- **Utilities:** null models, calibration/reconstruction metrics, kNN
  retention, and velocity/lineage metrics.

## Installation

```bash
pip install burstkin
```

See {doc}`install` for development installs and optional dependencies.

## Minimal example

```python
import burstkin

adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
adata = burstkin.preprocess_data(adata)          # PCA, kNN, UMAP, clustering
model = burstkin.train(adata, model_name="BP3K") # final kinetic-axis model
adata = burstkin.predict(adata, model)

den = burstkin.denoised_expression(adata)
F, B = burstkin.derived_parameters(adata)["F"], burstkin.derived_parameters(adata)["B"]
```

## Reproducibility

All random seeds are controlled through {func}`burstkin.set_global_seed`.
The package is tested with `pytest`; see the repository's `tests/` directory.
