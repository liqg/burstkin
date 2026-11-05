# Quick start

## 1. Read and preprocess

```python
import burstkin

adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
# or: burstkin.read_cellranger_3files("outs/", "filtered_feature_bc_matrix")

adata = burstkin.preprocess_data(
    adata,
    n_neighbors=100,          # exact kNN used by the features
    n_pca=50,
    n_top_genes=3000,
    velocity_n_neighbors=30,  # exact kNN for moments/velocity/UMAP
)
```

`preprocess_data` builds an **exact** 100-NN feature graph (brute force on
`X_pca`, self excluded), an exact 30-NN graph for neighbour means, moments,
velocity, UMAP/Leiden and PAGA, and stores PCA, UMAP and multi-resolution
Leiden clusters in the AnnData object.  The fuzzy connectivities used by
scanpy/scVelo are derived from the exact 30-NN edges, not from an approximate
neighbour search.

## 2. Train

```python
model = burstkin.train(
    adata,
    model_name="BP3K",     # final model; BP3D is a comparator
    max_epochs=200,
    min_epochs=50,
    n_genes=200,
    n_cells=200,
)
```

The default training recipe uses a shared 31 → 32 → 32 → 32 → 3 network and a
stratified mini-batch over genes and expression levels.

## 3. Predict

```python
adata = burstkin.predict(adata, model)
```

The prediction is written into:

- `adata.layers['kon']`, `adata.layers['koff']`, `adata.layers['ksyn']`

`predict(..., use_fast=True)` is the default and uses a block-wise Numba path.

## 4. Derived quantities

```python
params = burstkin.derived_parameters(adata)
F, B, pon = params["F"], params["B"], params["pon"]

den = burstkin.denoised_expression(adata)
mu_norm = den["mu_norm"]    # F * B, depth-independent
mu_count = den["mu_count"]  # mu_norm * library_size / target_sum
flux = den["flux"]          # synthesis flux used by burst velocity
```

`target_sum` defaults to the median library size.  Both functions accept
`gene_idx=` (integer positions or a boolean mask) and dense or sparse layers.

## 5. Evaluation and nulls

```python
strict = burstkin.strict_null(adata, seed=111)
shuffle = burstkin.count_shuffle(adata, seed=111)

cal = burstkin.calibration(est_matrix, observed_matrix)
err = burstkin.reconstruction_error(pred_matrix, held_out_matrix)
ret = burstkin.knn_retention(adata, layer="kon", n_neighbors=30)
curve = burstkin.gene_shuffle_curve(adata, layer="counts", fractions=(0.5, 1.0))
```

## 6. Velocity

For spliced/unspliced data:

```python
adata = burstkin.compute_burst_velocity(adata)
```

For 4sU new/old RNA, set the layer names explicitly:

```python
adata = burstkin.compute_burst_velocity(
    adata, spliced_key="old", unspliced_key="new")
```
