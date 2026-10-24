# -*- coding: utf-8 -*-
"""Public API aliases and module exports."""

import numpy as np
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

import burstkin
import burstkin.data as data
import burstkin.velocity as velocity


def test_data_public_function_and_private_alias():
    assert data._extract_knn_arrays is data.extract_knn_arrays
    assert burstkin.extract_knn_arrays is data.extract_knn_arrays
    assert burstkin.compute_neighbor_means is data.compute_neighbor_means
    assert burstkin.subset_feature_neighbors is data.subset_feature_neighbors


def test_velocity_public_aliases():
    assert velocity._run_moments is velocity.run_moments
    assert velocity._smooth_velocity_field is velocity.smooth_velocity_field
    assert burstkin.run_moments is velocity.run_moments
    assert burstkin.smooth_velocity_field is velocity.smooth_velocity_field


def test_top_level_exports():
    names = [
        "extract_knn_arrays", "compute_neighbor_means",
        "run_moments", "smooth_velocity_field",
        "derived_parameters", "denoised_expression",
        "strict_null", "count_shuffle",
        "calibration", "reconstruction_error", "knn_retention",
        "gene_shuffle_curve",
        "cross_boundary_correctness", "inner_cluster_coh",
        "velocity_consistency", "lineage_consistency", "top_target_accuracy",
        "interweave_matrix", "enrichment_matrix", "orient_edges",
    ]
    for name in names:
        assert hasattr(burstkin, name), name
    assert burstkin.velocity_metrics.cross_boundary_correctness is \
        burstkin.cross_boundary_correctness
    assert burstkin.metrics.calibration is burstkin.calibration


def test_extract_knn_arrays_orders_by_distance():
    n_cells = 5
    rows, cols, vals = [], [], []
    for i in range(n_cells):
        others = [j for j in range(n_cells) if j != i]
        for rank, j in enumerate(others):
            rows.append(i)
            cols.append(j)
            vals.append(float(rank + 1) / 10.0)
    D = csr_matrix((vals, (rows, cols)), shape=(n_cells, n_cells))
    adata = AnnData(X=np.zeros((n_cells, 2)))
    adata.obsp["distances"] = D

    idx, dist, idx_col = burstkin.extract_knn_arrays(adata, n_neighbors=2)
    # Row 0's nearest non-self cells are 1 (0.1) and 2 (0.2).
    assert idx[0].tolist() == [1, 2]
    assert np.allclose(dist[0], [0.1, 0.2])
    assert idx.shape == (n_cells, 2)
    assert idx_col.shape[0] == n_cells

    with pytest.raises(ValueError):
        burstkin.extract_knn_arrays(adata, n_neighbors=n_cells)
