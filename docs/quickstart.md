# Quick start

## 1. Read data

```python
import burstkin

adata = burstkin.read_cellranger_h5("filtered_feature_bc_matrix.h5")
# or: burstkin.read_cellranger_3files("outs/", "filtered_feature_bc_matrix")
```

For velocity, the AnnData object must contain raw
`layers['spliced']` and `layers['unspliced']` counts. Separate
cells x genes matrices can be passed directly to `run_velocity_pipeline`.

## 2. Run the NB2D velocity pipeline

```python
adata = burstkin.run_velocity_pipeline(
    adata,
    model_name="NB2D",
    max_epochs=600,
    n_top_genes=2000,
    n_pca=50,
    feature_n_neighbors=200,
    velocity_n_neighbors=30,
    moment_norm="per_layer",
    min_shared_counts=20,
    max_genes=4000,
    n_threads=16,
    verbose=False,
)
```

This runs:

```text
build_graph -> train -> predict -> burst_velocity
            -> velocity_graph -> velocity_embedding
```

The main outputs are:

- `layers['r']`, `layers['b']` — per-cell-gene NB2D parameters;
- `layers['velocity']` — full-gene sparse residual velocity;
- `var['velocity_genes']` — selected velocity genes;
- `uns['velocity_graph']` — cosine velocity graph;
- `obsm['velocity_umap']` — projected velocity field;
- `uns['burstkin_pipeline']`, `uns['burstkin_velocity']` — run metadata.

## 3. Inspect the representation

```python
r = adata.layers["r"]
b = adata.layers["b"]
mu = r * b          # model mean on the normalized scale
```

`mu` is the denoised expression value. The NB2D model variance is
`mu + mu^2 / r`. These are effective local parameters, not molecular rates.

For burst-like effective coordinates, derive:

```python
import numpy as np

kon = np.sqrt(1.0 + r) - 1.0
koff = np.ones_like(kon)
pon = kon / (kon + koff)
ksyn = (r * b) / pon
```

The effective frequency is `kon * koff / (kon + koff)` and the effective size
is `ksyn / koff`.

## 4. State transitions

```python
tr = burstkin.cluster_transitions(
    adata,
    labels=adata.obs["cell_type"],   # any annotation or external label set
    graph_key="velocity_graph",
    edges=[("A", "B"), ("B", "C")],
)
print(tr.edges[["source", "target", "E_ab", "E_ba", "ratio", "status"]])
print(tr.summary)
```

`labels` are an evaluation input; they do not build the velocity graph.
For an edge `a -> b`, `M[a,b]` is the row-normalized transition mass,
`f_b` the fraction of cells in `b`, and `E[a,b] = M[a,b] / f_b`. By default an
edge is directed when `max(E_ab, E_ba) / min(E_ab, E_ba) >= 1.3` and
`|E_ab - E_ba| > 0.05`; `min_enrichment` (default `0.0`) optionally adds a
floor on `max(E_ab, E_ba)` and `delta` sets the absolute-difference threshold.

## 5. Modular workflow

```python
import numpy as np

a = burstkin.build_graph(
    adata, method="exact", n_top_genes=2000, n_pca=50,
    feature_n_neighbors=200, velocity_n_neighbors=30)
model = burstkin.train(a, model_name="NB2D", max_epochs=600)
a = burstkin.predict(a, model, all_genes=np.arange(a.n_vars))
a = burstkin.burst_velocity(
    a, model_family="NB2D", graph_key="connectivities",
    moment_norm="per_layer", min_shared_counts=20, max_genes=4000)
G = burstkin.velocity_graph(a)
a.obsm["velocity_umap"] = burstkin.velocity_embedding(a)
```

The modular form is useful when the graph, embeddings or labels come from an
external analysis; see {doc}`velocity` for `method="precomputed"`.

## 6. Reproducibility

```python
burstkin.set_global_seed(0)
```

The paper's velocity fits use `max_epochs=600`, 2,000 HVGs for PCA, 50 PCs,
a 200-neighbour feature graph and an exact 30-neighbour velocity graph.
