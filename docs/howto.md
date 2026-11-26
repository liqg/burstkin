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

`NB2D` is the current default representation. `BP3R` is supported for
compatibility with legacy kinetic-layer workflows. `BP3K`, `BP3D` and `NB2R`
are legacy or comparator models.

```python
model = burstkin.train(adata, model_name="NB2D")
```

The one-call velocity pipeline accepts `model_name="NB2D"` or `"BP3R"`.

## Control training cost

`n_genes`, `n_cells`, `max_epochs` and `batch_size` control the training
budget. The paper's velocity runs use 200 genes × 200 cells and 600 steps.
For a quick check, reduce `max_epochs` and use `min_epochs=0`.

## Predict without holding the full parameter matrix

`burstkin.predict(adata, model)` uses the fast block-wise path by default and
writes memory-mapped layers. This covers all supported model names with V1 or
V3 features. For custom model classes that are not supported by the fast path,
the gene-parallel implementation is used automatically.

## Denoising

For NB2D, the model mean is directly available:

```python
mu = adata.layers["r"] * adata.layers["b"]
```

`mu` is on the normalized scale. For count-scale values, multiply by
`library_size / target_sum`. The `derived_parameters` and
`denoised_expression` helpers consume effective `kon`/`koff`/`ksyn` layers; see
{doc}`tutorials/nasc_seq2` for the NB2D-to-effective-layer conversion.

## Null models

- `strict_null` permutes each gene's effective `(kon, koff, ksyn)` across cells
  and resamples BP3 counts with the real library sizes. It requires
  `layers['kon'|'koff'|'ksyn']` and is a BP3-family null, not an NB2D null.
- `count_shuffle` permutes each gene's counts across cells. It is a
  depth-specific diagnostic.

Both return a new AnnData object; they do not modify the input.

## Velocity with 4sU data

For new/old RNA, use the pipeline's layer keys:

```python
adata = burstkin.run_velocity_pipeline(
    adata,
    spliced_key="old",
    unspliced_key="new",
    model_name="NB2D",
    max_epochs=600,
)
```

For conventional spliced/unspliced data the defaults are `spliced` and
`unspliced`.

## Metrics

`cross_boundary_correctness` and `inner_cluster_coh` expect a neighbour graph
and an embedding of the velocity field in `adata.obsm` (for example
`velocity_umap`). `lineage_consistency` and `top_target_accuracy` operate on a
cluster × cluster transition/direction matrix and a lineage dictionary.

## R/Seurat

`burstkin.R` contains helpers for moving an AnnData object to Seurat. See the
source file for the current interface.

## Reproducibility

```python
burstkin.set_global_seed(42)
```

Set the same seed before preprocessing/training and record the package version
and model configuration. Multi-seed analyses should report the seed range, not
a single seed.
