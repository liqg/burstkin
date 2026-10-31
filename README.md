# BurstKin — per-cell transcriptional burst kinetics

Infer transcriptional burst parameters (`kon`, `koff`, `ksyn`) from scRNA-seq
data with a Beta–Poisson generative model.

Documentation: the `docs/` directory (Sphinx/MyST, configured for Read the
Docs in `.readthedocs.yaml`).

## Quick start

```python
import burstkin

adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
adata = burstkin.preprocess_data(adata)
model = burstkin.train(adata, model_name="BP3K")
adata = burstkin.predict(adata, model)   # fast block-wise path by default

# layers: kon, koff, ksyn
params = burstkin.derived_parameters(adata)   # F, B, pon, mu_norm
den = burstkin.denoised_expression(adata)     # mu_norm, mu_count, flux
```

`predict` uses the fast block-wise kernel for all five supported model names:
BP3K, BP3D, BP3R, NB2D and NB2R. `use_fast=False` selects the gene-parallel
reference path explicitly.

## Model

BP3: `X ~ Poisson(z * ksyn * lib / target_sum)`, `z ~ Beta(kon, koff)`.
BP3K is the final kinetic-axis parameterisation (`logit p_on`, `log k_on`,
`log k_syn`) and the default for new training runs; BP3D is a direct-axis
comparator (`log F`, `log B`, `logit p_on`).  Burst frequency and burst size
are derived quantities; see `docs/method.md`.

## Downstream API

- `derived_parameters`, `denoised_expression`
- `strict_null`, `count_shuffle`
- `calibration`, `reconstruction_error`, `knn_retention`, `gene_shuffle_curve`
- `compute_burst_velocity`, `velocity_coherence`
- `cross_boundary_correctness`, `inner_cluster_coh`, `velocity_consistency`
- `lineage_consistency`, `top_target_accuracy`
- `interweave_matrix`, `enrichment_matrix`, `orient_edges`

See `docs/api.md` and the docstrings for signatures.

## Development

```bash
pip install -e ".[dev]"
pytest
sphinx-build -b html docs docs/_build/html
```
