# How-to guide

## Read Cell Ranger output

```python
adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
```

Three-file output is also supported:

```python
adata = burstkin.read_cellranger_3files("outs/", "filtered_feature_bc_matrix")
```

## Choose a model

The five supported model names are `BP3K` (kinetic axes, the paper's formal
model), `BP3D` (direct F/B axes), `BP3R` (mean/ratio axes), `NB2D` and
`NB2R`.  `BP3D` remains the default for new training runs; pass
`model_name="BP3K"` for the kinetic parameterisation.

## Control training cost

`n_genes`, `n_cells`, `max_epochs` and `batch_size` control the training
budget.  The paper's main runs use 200 gene groups × 200 cells and early
stopping.  For a quick check, reduce `n_genes`/`n_cells` and set
`max_epochs` to a small number.

## Predict without holding the full parameter matrix

`burstkin.predict(adata, model)` uses the fast block-wise path by default and
writes memory-mapped layers.  This covers all five supported model names
(BP3K, BP3D, BP3R, NB2D and NB2R) with V1 or V3 features.  For custom model
classes that are not supported by the fast path, the gene-parallel
implementation is used automatically.

## Denoising and correlations

Use `mu_norm = F * B` for depth-independent gene–gene structure.  If you need
count-scale values, use `mu_count = mu_norm * library_size / target_sum`.
Residualise depth in your own analysis if the correlation metric requires it;
`denoised_expression` does not bake in a residualisation step.

## Null models

- `strict_null` permutes each gene's `(kon, koff, ksyn)` across all cells and
  resamples BP3 counts with the real library sizes.  It is the primary global
  specificity control.
- `count_shuffle` permutes each gene's counts across cells.  It is a
  depth-specific diagnostic.

Both return a new AnnData object; they do not modify the input.

## Velocity with 4sU data

For new/old RNA, pass the layer names explicitly:

```python
adata = burstkin.compute_burst_velocity(
    adata, spliced_key="old", unspliced_key="new")
```

The 3′ end bias correction is part of the velocity computation.  For
spliced/unspliced data the default keys are `spliced` and `unspliced`.

## Metrics

`cross_boundary_correctness` and `inner_cluster_coh` expect a neighbor graph
and an embedding of the velocity field in `adata.obsm` (for example
`velocity_umap`).  `lineage_consistency` and `top_target_accuracy` operate on a
cluster × cluster transition/direction matrix and a lineage dictionary.

## R/Seurat

`burstkin.R` contains helpers for moving an AnnData object to Seurat.  See the
source file for the current interface.

## Reproducibility

```python
burstkin.set_global_seed(42)
```

Set the same seed before preprocessing/training and record the package version
and model configuration.  Multi-seed analyses should report the seed range,
not a single seed.
