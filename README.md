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

### One-call HVG-only burst velocity

`burst_velo` selects HVGs, builds a lean HVG-only object, trains and predicts
only on those genes, and computes burst velocity:

```python
# AnnData with raw layers "spliced" / "unspliced"
adata_velo = burstkin.burst_velo(adata)

# Separate cells x genes count matrices (sparse or dense)
adata_velo, model = burstkin.burst_velo(
    spliced, unspliced, var_names=genes, obs_names=cells, return_model=True)
```

Defaults: `n_hvg=3000`, `n_pcs=50`, `min_shared_counts=20`,
`exclude_mt_ribo=True`, `model="NB2D"`, `max_genes=700`,
`libsize_correction=True`, `n_neighbors=100`, `velocity_n_neighbors=30`.
Neighbour graphs are built with an **exact brute-force kNN** on the PCA space:
an exact 100-NN graph feeds the 31-dimensional features, and the first 30
entries of the same list feed `neighbor_means`, moments, velocity, UMAP/Leiden
and PAGA.  Fuzzy connectivities for scanpy/scVelo are derived from the exact
30-NN edges, so no approximate neighbour search enters the model or velocity
graph. After gene selection, each selected gene's velocity is regressed on
standardized log library size and replaced by its residual, so downstream
directions are not dominated by sequencing depth
(`var['velocity_lib_r2']` records the depth share; pass
`libsize_correction=False` to disable). MT/ribo genes are removed before HVG selection;
`min_shared_counts` is applied later, in the `compute_burst_velocity` gene
gate, not during HVG selection. Library size is computed from the selected
HVG counts (the same depth reference used by training, the total-median
moments and the velocity null), and the returned object maps back to the
full gene space via `uns['burst_velo_hvg_mask']` and
`uns['burst_velo_full_var_names']`.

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
