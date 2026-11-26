# BurstKin

**Local burst-kinetic representation for single-cell RNA-seq.**

BurstKin fits a two-parameter negative-binomial model (NB2D) to each cell's
local expression neighbourhood. A shared amortised network returns per-cell-gene
`r` (dispersion) and `b` (scale); the model mean is `mu = r * b`. The same
representation supplies:

- a denoised expression value `mu = r * b`;
- a residual RNA velocity field;
- a velocity graph and cluster-level state transitions.

The parameters are **effective local quantities**, not molecular `kon`, `koff`
and `ksyn`. The package can also report burst-like effective coordinates derived
from the NB2D fit.

## At a glance

- **Model:** NB2D is the current default. BP3R is supported for compatibility
  with legacy kinetic-layer workflows. BP3K/BP3D/BP3R are legacy or comparator
  parameterisations.
- **Features:** 31 neighbourhood features per cell-gene pair.
- **Input:** an AnnData object with raw counts, or separate spliced/unspliced
  matrices.
- **Velocity output:** `layers['velocity']`, `var['velocity_genes']`,
  `uns['velocity_graph']` and `obsm['velocity_umap']`.
- **State transitions:** `burstkin.cluster_transitions`.
- **Utilities:** null models, calibration/reconstruction metrics, kNN
  retention, velocity/lineage metrics.

## Installation

```bash
pip install burstkin
```

See {doc}`install` for development installs and optional dependencies.

## Minimal example

```python
import burstkin

adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
adata = burstkin.run_velocity_pipeline(
    adata,
    model_name="NB2D",
    max_epochs=600,
    n_top_genes=2000,
    n_pca=50,
    feature_n_neighbors=200,
    velocity_n_neighbors=30,
)

# layers['r'], layers['b'], layers['velocity'],
# uns['velocity_graph'], obsm['velocity_umap']
```

For denoising only:

```python
adata = burstkin.preprocess_data(adata)
model = burstkin.train(adata, model_name="NB2D")
adata = burstkin.predict(adata, model)

# NB2D outputs
r = adata.layers["r"]
b = adata.layers["b"]
mu = r * b          # model mean; denoised expression on the normalized scale
```

## Tutorials

Three executed tutorials are included in the documentation:

- {doc}`tutorials/nasc_seq2`
- {doc}`tutorials/gastrulation_e75`
- {doc}`tutorials/arabidopsis_root`

See {doc}`tutorials/index` for data requirements, runtimes and summaries.

## Reproducibility

All random seeds are controlled through {func}`burstkin.set_global_seed`.
The package is tested with `pytest`; see the repository's `tests/` directory.

```{toctree}
:maxdepth: 2

install
quickstart
method
velocity
tutorials/index
api
howto
faq
```
