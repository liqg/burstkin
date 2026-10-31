# BurstKin P0/P1 implementation report

Date: 2026-10-24
Scope: `burstkin` inner package (version 0.1.0). No paper files, analysis
outputs, or model/training numerics were changed. Nothing was committed.

## Files added

| File | Purpose |
| --- | --- |
| `src/burstkin/denoise.py` | Derived burst quantities and burst-model denoised expression |
| `src/burstkin/nulls.py` | Design-A strict BP3 null and per-gene count shuffle |
| `src/burstkin/metrics.py` | Calibration, reconstruction error, kNN retention, gene-shuffle curve |
| `src/burstkin/velocity_metrics.py` | CBDir, ICCoh, velocity consistency, lineage direction scores |
| `src/burstkin/lineage.py` | Interweaving, transition enrichment, edge orientation |
| `tests/` | 33 pytest tests (conftest plus six test modules) |

## Files modified

| File | Change |
| --- | --- |
| `src/burstkin/data.py` | Public `extract_knn_arrays`; `_extract_knn_arrays` retained as an alias; preprocessing calls the public name |
| `src/burstkin/velocity.py` | Public `run_moments` / `smooth_velocity_field`; private aliases retained |
| `src/burstkin/__init__.py` | Module exports (`burstkin.denoise`, `.nulls`, `.metrics`, `.velocity_metrics`, `.lineage`) and top-level function exports |
| `README.md` | Short examples for denoise, nulls, metrics and velocity/lineage metrics |
| `pyproject.toml` | Pytest config (`testpaths`, `pythonpath = ["src"]`) |

## Public API

### P0

```python
burstkin.extract_knn_arrays(adata, n_neighbors)
burstkin.compute_neighbor_means(adata, neighbor_indices, n_neighbor=20)
burstkin.run_moments(adata, n_pcs=30, n_neighbors=30)
burstkin.smooth_velocity_field(v, adata, w=0.5)
```

Private aliases preserved: `data._extract_knn_arrays`, `velocity._run_moments`,
`velocity._smooth_velocity_field`.

```python
burstkin.derived_parameters(adata, gene_idx=None, include_mu_norm=True)
# -> {"F", "B", "pon", "mu_norm"}
# F = kon*koff/(kon+koff); B = ksyn/koff; pon = kon/(kon+koff); mu_norm = F*B

burstkin.denoised_expression(adata, target_sum=None,
                             library_size_key="library_size",
                             gene_idx=None, write_layers=False)
# -> {"mu_norm", "mu_count", "pon", "flux"}
# mu_norm  = F*B = ksyn*pon              (normalized scale, no depth)
# mu_count = mu_norm * lib/target_sum    (absolute count scale)
# flux     = ksyn*pon * lib/target_sum   (equals mu_count)
```

`target_sum` defaults to the median library size. Library size is read from
`obs[library_size_key]`, falling back to row sums of `layers['counts']`.
Layers may be dense or sparse. Non-finite or non-positive inputs raise
`ValueError`; no NaNs are silently produced. `write_layers=True` writes
`mu_norm`/`mu_count` and requires the full gene set.

### P1

```python
burstkin.strict_null(adata, gene_idx=None, seed=111,
                     library_size_key="library_size")
burstkin.count_shuffle(adata, gene_idx=None, seed=111)

burstkin.calibration(est, obs, min_value=0.01)
burstkin.reconstruction_error(pred, obs, mask=None, normalize=True)
burstkin.knn_retention(adata, layer, n_neighbors=30, n_top_genes=2000,
                       n_pcs=50, reference_layer=None)
burstkin.gene_shuffle_curve(adata, layer="counts",
                            fractions=(0.1, ..., 1.0), n_neighbors=30, seed=0)

burstkin.cross_boundary_correctness(adata, cluster_key, velocity_key, edges,
                                    embedding_key="X_umap",
                                    velocity_embedding_key=None,
                                    return_raw=False)
burstkin.inner_cluster_coh(adata, cluster_key, velocity_key, return_raw=False)
burstkin.velocity_consistency(adata, velocity_key="velocity",
                              scope_key="clusters")
burstkin.lineage_consistency(transition_matrix, lineage, weights=None,
                             index=None, columns=None)
burstkin.top_target_accuracy(transition_matrix, lineage, weights=None,
                             index=None, columns=None)

burstkin.interweave_matrix(connectivities, cluster_codes, n_clusters)
burstkin.enrichment_matrix(transition_matrix, source_weights,
                           cluster_names=None)
burstkin.orient_edges(edges, transition_matrix, ratio=1.3,
                      min_enrichment=1.0, cluster_names=None)
```

`strict_null` performs one full per-gene permutation of
`(kon, koff, ksyn)`, then draws `z ~ Beta(kon, koff)` and
`X ~ Poisson(z * ksyn * lib / median(lib))` with `numpy.random.default_rng`.
Real library sizes are preserved. `count_shuffle` applies one random full-cell
permutation to every gene column, preserving each gene's count multiset and
detection rate, and recomputes library sizes.

`calibration` returns `mean_slope`, `mean_r`, `var_slope`, `var_r`,
`median_ratio`, `n` (plus `n_mean`/`n_var`). Slopes are regressions of
observed on estimated values (`1.0` = perfect); variance metrics use
`log10` variances. Depth residualisation is deliberately not applied.

`reconstruction_error` returns per-gene and per-observation MSE and normalized
MSE (`MSE / mean(obs**2)`). It is a matrix reconstruction error, not the
molecular cross-validation split protocol; the caller must construct the
Poisson half-split.

`knn_retention` and `gene_shuffle_curve` use the paper pipeline: median
library-size normalization -> `log1p` -> 2,000 Seurat HVGs -> PCA(50, arpack)
-> kNN(30), with dimensions capped for small datasets. `gene_shuffle_curve`
reassigns the non-zero values of a seeded fraction of genes (paper
`permute_columns` logic), reports kNN overlap per fraction, and includes both a
`chance` row and a repeated `chance` column.

`cross_boundary_correctness` and `inner_cluster_coh` implement the unitvelo
formulas. Neighbours come from `uns['neighbors']['indices']`, falling back to
`obsp['distances']` or `obsp['connectivities']`; invalid/self/duplicate
neighbours are filtered. Velocity embeddings are located by explicit key,
`<velocity_key>_<basis>`, `velocity_embedding`, or a matching `obsm` prefix.

Lineage direction metrics accept a source x target `pandas.DataFrame` or an
array plus `index`/`columns` labels. Rows are normalized internally.
`lineage_consistency` is weighted by source weights (equal by default);
`top_target_accuracy` follows the paper and is unweighted, with weights used
only to drop zero-weight sources.

## Tests

Command (from the `burstkin` repo root):

```bash
docker exec -w /mnt/nfsp3/projects/liqg/02-sc/burstkin -e BURSTKIN_NTHREADS=8 \
  b9871cf6460f /root/.cache/uv/archive-v0/mwGHVUh9PR0dzvlpj0Uvg/bin/python3 \
  -m pytest -q
```

Result: **33 passed in about 20 s** (uv Python 3.11 environment).

Coverage includes: public aliases and exports; denoise formulas, shapes, sparse
layers, target-sum defaulting and validation; strict-null/count-shuffle
reproducibility, shapes, library sizes and count-multiset preservation;
calibration/reconstruction error on synthetic arrays; kNN retention and
gene-shuffle curve; CBDir/ICCoh/consistency on a synthetic AnnData with a
neighbour graph and velocity embedding; lineage and graph-scoring functions.

## Deferred P1 item

`reconstruct_lineage` (full PAGA permutation test + velocity/interweaving edge
union + node layout) was not implemented. It depends on analysis-specific
dataset paths, stage pies and plotting, and the PAGA permutation test is a
separate large piece. The reusable, non-plotting scoring and orientation
pieces are implemented in `burstkin.lineage` (`interweave_matrix`,
`enrichment_matrix`, `orient_edges`). Full graph reconstruction remains in the
analysis examples (`paper/scripts/graph_common.py`,
`paper/scripts/gastr_sub300_graph.py`, `scripts/lineage_graph.py`); no
placeholder reconstruction is provided.

## Compatibility notes

- No model, training, feature or prediction numerics were changed.
- `kon`/`koff`/`ksyn` remain the only mandatory layers; scvelo is still only
  imported lazily inside `run_moments`/velocity code.
- No new mandatory dependencies; no analysis-specific absolute paths were
  added to the package.
- Existing private helper names remain importable.
