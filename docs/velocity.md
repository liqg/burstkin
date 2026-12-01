# Velocity workflow

BurstKin velocity is modular.  Each step is independent, so the graph, model,
predictions and evaluation can be replaced or reused separately.

```text
build_graph
  -> train
  -> predict
  -> burst_velocity
  -> velocity_graph / velocity_embedding
  -> cluster_transitions / direction metrics
```

## One-call convenience pipeline

For routine use, `run_velocity_pipeline` wires the steps together:

```python
a = burstkin.run_velocity_pipeline(
    adata,                       # or (spliced, unspliced) matrices
    model_name="NB2D",           # or "BP3R"
    method="exact",
    n_top_genes=2000, n_pca=50,
    feature_n_neighbors=200, velocity_n_neighbors=30,
    max_epochs=600,
    moment_norm="per_layer",
    min_shared_counts=20,
    max_genes=4000,
)

# layers['velocity'], var['velocity_genes'],
# uns['velocity_graph'], obsm['velocity_umap'],
# uns['burstkin_pipeline']
```

It runs `build_graph -> train -> predict -> burst_velocity`, then optionally
builds the velocity graph and UMAP embedding.  It does not cluster or compute
evaluation metrics.  For matrix input, pass `(spliced, unspliced)` plus
`var_names=` / `obs_names=`; the matrix must be cells x genes.  The run
configuration is recorded in `uns['burstkin_pipeline']`.

For scVelo-aligned inputs, pass the precomputed graph/embedding arguments
(`connectivities`, `feature_indices`, `x_pca`, `x_umap`, `neighbors`) to the
same wrapper.

## 1. Graph construction

```python
import burstkin

a = burstkin.build_graph(
    adata,
    method="exact",              # "exact" | "scanpy" | "precomputed"
    n_top_genes=2000,            # HVG only for PCA
    n_pca=50,
    feature_n_neighbors=200,     # training features
    velocity_n_neighbors=30,     # moments / velocity / UMAP
)
```

`build_graph` performs normalization, HVG selection, PCA, feature kNN,
velocity kNN, `neighbor_means` and optional UMAP.  It does not run Leiden and
does not require cluster labels.

## 2. Train and predict

```python
model = burstkin.train(a, model_name="NB2D", max_epochs=600)
a = burstkin.predict(a, model, all_genes=np.arange(a.n_vars))
```

`predict` writes `layers['r']` / `layers['b']` for NB2D and
`layers['kon']` / `['koff']` / `['ksyn']` for BP3R.

## 3. Velocity on a supplied graph

```python
a = burstkin.burst_velocity(
    a,
    model_family="NB2D",             # or "BP3R"; None = infer
    graph_key="connectivities",
    moment_norm="per_layer",         # or "total_median"
    min_shared_counts=20,
    min_r2=0.01,
    min_gamma=0.01,
    max_genes=4000,                  # safety cap; None disables
)
```

`burst_velocity` only performs the candidate gate, moments and velocity field.
It does not build a graph, train, predict or cluster.  Any cell-cell graph can
be supplied through `graph_key` or `connectivities=`.

The `min_r2` gate is a cross-scale determinability check, not a conventional
fit R².  `ne` is on the absolute-count scale, whereas `Mu` is median-normalised;
`ne/Mu` is therefore proportional to the per-cell depth/unspliced-fraction
ratio `1/f_i`.  Genes with low or negative R² are excluded because their
residual is dominated by depth rather than cell state.  Retained genes use the
raw P0 residual.

`max_genes` is a safety cap (default 4000) applied to gate-passing genes by
cross-cell velocity std; `None` disables it.  `uns['burstkin_velocity']`
records `n_gate_pass` and `cap_bound` so a binding cap is never silent.

## 4. Evaluation

```python
G = burstkin.velocity_graph(a, graph_key="connectivities")
v_emb = burstkin.velocity_embedding(a, basis="umap")
tr = burstkin.cluster_transitions(
    a, labels=a.obs["clusters"], graph=G, edges=truth_edges)
```

`cluster_transitions` accepts labels from annotations, an external array or a
pandas Series; it never computes clusters.  It returns:

- `mass`, `M` (row-normalized), `E = M / frac`;
- `cluster_table` (counts, fractions, self-transition, entropy);
- `edges` (per-edge `M_ab/M_ba`, `E_ab/E_ba`, ratio, status, log ratio);
- `summary` (paired AUC and correct/reverse/undirected counts when `edges` is
  supplied).

## 5. Using scVelo's PCA, graph and UMAP

`method="precomputed"` reuses an external graph and embedding instead of
rebuilding them.  This is the supported way to train and infer velocity on top
of an scVelo run.

### Case A: the scVelo object still has all genes

Use it directly:

```python
a = burstkin.build_graph(
    scvelo_adata,
    method="precomputed",
    connectivities=scvelo_adata.obsp["connectivities"],
    distances=scvelo_adata.obsp["distances"],
    x_pca=scvelo_adata.obsm["X_pca"],
    x_umap=scvelo_adata.obsm["X_umap"],
    neighbors=scvelo_adata.uns["neighbors"],
    feature_indices=feature_knn,
    feature_distances=feature_distances,
    compute_umap=False,
)
```

### Case B: the scVelo object is HVG-subset (the usual scVelo tutorial)

BurstKin trains on all genes, so build a full-gene AnnData with the same cells
and the same raw `spliced` / `unspliced` layers, then attach the scVelo
embedding and graph:

```python
import numpy as np
from burstkin.data import exact_knn

pca = np.asarray(scvelo_adata.obsm["X_pca"])
# scVelo only builds 30-NN; BurstKin features use 200-NN on the same PCA.
feature_idx, feature_dist = exact_knn(pca, 200)

a = burstkin.build_graph(
    full_gene_adata,                       # all genes, raw S/U, same cells
    method="precomputed",
    connectivities=scvelo_adata.obsp["connectivities"],
    distances=scvelo_adata.obsp["distances"],
    feature_indices=feature_idx,
    feature_distances=feature_dist,
    x_pca=pca,                             # skip HVG/PCA
    x_umap=scvelo_adata.obsm["X_umap"],    # skip UMAP
    neighbors=scvelo_adata.uns["neighbors"],
    compute_umap=False,
)

model = burstkin.train(a, model_name="NB2D", max_epochs=600)
a = burstkin.predict(a, model, all_genes=np.arange(a.n_vars))
a = burstkin.burst_velocity(
    a, model_family="NB2D", graph_key="connectivities",
    moment_norm="per_layer")
```

### Precomputed parameter summary

| Parameter | Required | Meaning |
|---|---|---|
| `connectivities` | yes | cell x cell velocity / moments graph (scVelo 30-NN) |
| `feature_indices` | yes | training kNN, usually 200-NN on the same PCA |
| `feature_distances` | recommended | distances paired with `feature_indices`; computed from `x_pca` if omitted |
| `distances` | optional | velocity graph distances for metadata |
| `velocity_indices` / `velocity_distances` | optional | velocity kNN metadata |
| `x_pca` | recommended | external PCA; skips HVG/PCA and is used for distance fallbacks |
| `x_umap` | optional | external UMAP; skips UMAP recomputation |
| `neighbors` | optional | external `uns['neighbors']` metadata |

### Notes

- `feature_indices` and `connectivities` are different graphs: 200-NN for
  training features and 30-NN for moments / velocity.  They can come from
  different sources.
- BurstKin still computes its own normalization, `dense_expr`, `library_size`
  and `neighbor_means`; only the graph/PCA/UMAP inputs are reused.
- The full-gene object and the scVelo object must have identical cell names
  and order.
- Without `feature_distances`, distances are computed from `x_pca`; passing
  them explicitly avoids any ambiguity.
- `x_pca` skips HVG selection and PCA.  If it is not supplied, `build_graph`
  computes them from `n_top_genes` / `n_pca`.

## Memory behaviour

- `build_graph` stores `dense_expr` and `neighbor_means` as
  `n_cells x n_genes` float32 arrays for full-gene training.  This is the main
  fixed memory floor for large datasets.
- `burst_velocity` computes moments only for candidate genes and converts
  model parameters to dense arrays only for those columns.  Full-gene
  `r/b` or `kon/koff/ksyn` layers are never densified as float64.
- `velocity_graph`, `velocity_coherence` and the direction metrics slice
  `var['velocity_genes']` **before** densifying sparse velocity layers.
- `cluster_transitions` works on sparse cell-cell graphs and dense
  `n_cells x n_clusters` / `n_clusters x n_clusters` matrices.

For datasets far beyond the current benchmark size, the next step would be
chunking the moments/gate over cell blocks; the current implementation is
sized for the five standard datasets and the plant data.

## Removed legacy APIs

The legacy `burst_velo` and `compute_burst_velocity` entry points have been
removed. Use `run_velocity_pipeline` or the modular chain above.
