# API reference

The public API is also visible in the source docstrings. All functions are
available from the top-level `burstkin` namespace unless noted.

## Data and preprocessing

```python
burstkin.read_cellranger_h5(path)
burstkin.read_cellranger_3files(path, prefix)
burstkin.preprocess_data(adata, n_neighbors=100, n_pca=50, n_top_genes=3000,
                         velocity_n_neighbors=30)
burstkin.subset_feature_neighbors(adata, n_neighbors)
burstkin.extract_knn_arrays(adata, n_neighbors)
burstkin.compute_neighbor_means(adata, neighbor_indices, n_neighbor=30)
burstkin.reclust(...)
```

## Training and prediction

```python
burstkin.train(adata, model_name="NB2D", feature_extractor="v3", ...)
burstkin.predict(adata, model, use_fast=True, ...)
burstkin.set_global_seed(seed)
burstkin.get_device(...)
```

`NB2D` is the current default representation. `BP3R` is supported for
compatibility; `BP3K`, `BP3D` and `NB2R` are legacy/comparator models.
`predict` writes `layers['r']` and `layers['b']` for NB2D, or
`layers['kon']`, `layers['koff']` and `layers['ksyn']` for BP3 variants.

## Models and features

```python
burstkin.PointFeatureExtractor
burstkin.PointFeatureExtractorV3
burstkin.get_feature_extractor(name="v3")
burstkin.NegativeBinomialPredictor2
burstkin.DirectNegativeBinomialPredictor2
burstkin.DirectBurstPredictor3
burstkin.DirectBetaPoissonNLL3
burstkin.sckModel
```

Model names: `NB2D`, `NB2R`, `BP3R`, `BP3K`, `BP3D`.

## Derived quantities and denoising

```python
# NB2D: the model mean is r * b
mu = adata.layers["r"] * adata.layers["b"]

# Legacy effective-kinetic helpers require kon/koff/ksyn layers
burstkin.derived_parameters(adata, gene_idx=None, include_mu_norm=True)
# -> {"F", "B", "pon", "mu_norm"}

burstkin.denoised_expression(adata, target_sum=None,
                             library_size_key="library_size",
                             gene_idx=None, write_layers=False)
# -> {"mu_norm", "mu_count", "pon", "flux"}
```

For an NB2D object, `layers['r']` and `layers['b']` are the native
representation. `derived_parameters` and `denoised_expression` consume
effective `kon`/`koff`/`ksyn` layers; see {doc}`tutorials/nasc_seq2` for the
conversion used in the tutorial.

## Null models

```python
burstkin.strict_null(adata, gene_idx=None, seed=111,
                     library_size_key="library_size")
burstkin.count_shuffle(adata, gene_idx=None, seed=111)
```

`strict_null` requires `layers['kon']`, `layers['koff']` and
`layers['ksyn']`; it is a BP3-family resampling null, not an NB2D null.
`count_shuffle` permutes observed counts across cells.

## Evaluation metrics

```python
burstkin.calibration(est, obs, min_value=0.01)
burstkin.reconstruction_error(pred, obs, mask=None, normalize=True)
burstkin.knn_retention(adata, layer, n_neighbors=30, n_top_genes=2000,
                       n_pcs=50, reference_layer=None)
burstkin.gene_shuffle_curve(adata, layer="counts", fractions=(0.1, ..., 1.0),
                            n_neighbors=30, seed=0)
```

## Velocity and lineage

```python
burstkin.run_velocity_pipeline(data, unspliced=None, model_name="NB2D", ...)
burstkin.build_graph(adata, method="exact", n_top_genes=2000, n_pca=50,
                     feature_n_neighbors=200, velocity_n_neighbors=30, ...)
burstkin.burst_velocity(adata, model_family="NB2D", graph_key="connectivities",
                        moment_norm="per_layer", min_shared_counts=20,
                        min_r2=0.01, min_gamma=0.01, max_genes=4000, ...)
burstkin.velocity_graph(adata, graph_key="connectivities", two_hop=True, ...)
burstkin.velocity_embedding(adata, basis="umap", ...)
burstkin.cluster_transitions(adata, labels=None, cluster_key=None,
                             graph_key="velocity_graph", edges=None, ...)

burstkin.velocity_coherence(adata, vkey="velocity")
burstkin.run_moments(adata, n_pcs=30, n_neighbors=30)
burstkin.smooth_velocity_field(v, adata, w=0.5)

burstkin.cross_boundary_correctness(adata, cluster_key, velocity_key, edges, ...)
burstkin.inner_cluster_coh(adata, cluster_key, velocity_key, ...)
burstkin.velocity_consistency(adata, velocity_key="velocity", scope_key="clusters")
burstkin.lineage_consistency(transition_matrix, lineage, ...)
burstkin.top_target_accuracy(transition_matrix, lineage, ...)

burstkin.interweave_matrix(connectivities, cluster_codes, n_clusters)
burstkin.enrichment_matrix(transition_matrix, source_weights, cluster_names=None)
burstkin.orient_edges(edges, transition_matrix, ratio=1.3, min_enrichment=1.0)
```

Deprecated: `burstkin.compute_burst_velocity` and `burstkin.burst_velo`.
New code should use `run_velocity_pipeline` or
`build_graph -> train -> predict -> burst_velocity`; see {doc}`velocity`.

## Moments, simulation and spatial analysis

```python
burstkin.compute_knn_mom(adata, layer="scale_counts", mode="NB")
burstkin.compute_global_mom(adata, layer="scale_counts", mode="NB")
burstkin.simulate_bp3(adata, target_sum=1e4, use_real_libsize=True)
burstkin.simulate_nb2(adata)
burstkin.calculate_moran_i(...)
```
