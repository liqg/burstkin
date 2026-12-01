# BurstKin — per-cell transcriptional burst kinetics

Infer transcriptional burst parameters (`kon`, `koff`, `ksyn`) from scRNA-seq
data with a Beta–Poisson generative model.

Documentation: the `docs/` directory (Sphinx/MyST, configured for Read the
Docs in `.readthedocs.yaml`).

## Tutorials

Three executed tutorials live in `docs/tutorials/` and are rendered by the
Sphinx/MyST documentation build:

- [NASC-seq2: denoising, velocity and state transitions](docs/tutorials/nasc_seq2.ipynb)
- [Mouse gastrulation E7.5: velocity and lineage edges](docs/tutorials/gastrulation_e75.ipynb)
- [Arabidopsis root: QC-niche and within-lineage directions](docs/tutorials/arabidopsis_root.ipynb)

See [`docs/tutorials/index.md`](docs/tutorials/index.md) for data requirements
and run summaries.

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

## Velocity API (0.2.0)

Velocity is modular: graph construction, training, prediction, velocity,
velocity graph/embedding and cluster transitions are separate steps.

For routine use, the one-call wrapper runs the whole chain:

```python
a = burstkin.run_velocity_pipeline(
    adata, model_name="NB2D", max_epochs=600,
    n_top_genes=2000, n_pca=50,
    feature_n_neighbors=200, velocity_n_neighbors=30,
    moment_norm="per_layer", min_shared_counts=20, max_genes=4000)
# layers['velocity'], var['velocity_genes'], uns['velocity_graph'],
# obsm['velocity_umap'], uns['burstkin_pipeline']
```

Matrix input is also supported: `run_velocity_pipeline(spliced, unspliced,
var_names=..., obs_names=...)`.

The modular form is:

```python
import numpy as np
import burstkin

# 1. preprocessing + feature/velocity graph (no clustering)
a = burstkin.build_graph(
    adata, method="exact", n_top_genes=2000, n_pca=50,
    feature_n_neighbors=200, velocity_n_neighbors=30)

# 2. train / predict
model = burstkin.train(a, model_name="NB2D", max_epochs=600)
a = burstkin.predict(a, model, all_genes=np.arange(a.n_vars))

# 3. velocity on the supplied graph (NB2D or BP3R)
a = burstkin.burst_velocity(
    a, model_family="NB2D", graph_key="connectivities",
    moment_norm="per_layer", min_shared_counts=20, max_genes=4000)

# 4. evaluation
G = burstkin.velocity_graph(a)
a.obsm["velocity_umap"] = burstkin.velocity_embedding(a)
tr = burstkin.cluster_transitions(
    a, labels=a.obs["clusters"], edges=truth_edges)
```

`burst_velocity` supports `NB2D` (`r`/`b`) and `BP3R` (`kon`/`koff`/`ksyn`),
works on any cell-cell graph, uses all shared≥20 genes as candidates and has
no gene cap by default. Cluster labels are an evaluation input and may come
from annotations or any external source; `burst_velocity` never runs Leiden.

### Aligning to an external PCA / graph / UMAP

Use `method="precomputed"` and pass the external embeddings directly:

```python
from burstkin.data import exact_knn

pca = scvelo_obj.obsm["X_pca"]
idx200, dist200 = exact_knn(pca, 200)

a = burstkin.build_graph(
    full_gene_adata,                 # all genes, raw S/U, same cells
    method="precomputed",
    connectivities=scvelo_obj.obsp["connectivities"],
    distances=scvelo_obj.obsp["distances"],
    feature_indices=idx200,
    feature_distances=dist200,
    x_pca=pca,
    x_umap=scvelo_obj.obsm["X_umap"],
    neighbors=scvelo_obj.uns["neighbors"],
    compute_umap=False,
)
```

With `x_pca`, HVG selection/PCA are skipped; with `x_umap`, UMAP is not
recomputed; `neighbors` is stored as supplied. Missing distance metadata is
computed from the supplied `x_pca`.

## Model

BP3: `X ~ Poisson(z * ksyn * lib / target_sum)`, `z ~ Beta(kon, koff)`.
BP3K is the final kinetic-axis parameterisation (`logit p_on`, `log k_on`,
`log k_syn`) and the default for new training runs; BP3D is a direct-axis
comparator (`log F`, `log B`, `logit p_on`).  Burst frequency and burst size
are derived quantities; see `docs/method.md`.

## Downstream API

- `build_graph`, `train`, `predict`, `burst_velocity`
- `velocity_graph`, `velocity_embedding`, `cluster_transitions`
- `velocity_coherence`, `cross_boundary_correctness`, `inner_cluster_coh`
- `velocity_consistency`, `lineage_consistency`, `top_target_accuracy`
- `derived_parameters`, `denoised_expression`
- `strict_null`, `count_shuffle`
- `calibration`, `reconstruction_error`, `knn_retention`, `gene_shuffle_curve`
- `interweave_matrix`, `enrichment_matrix`

See `docs/api.md` and the docstrings for signatures.

## Development

```bash
pip install -e ".[dev]"
pytest
sphinx-build -b html docs docs/_build/html
```
