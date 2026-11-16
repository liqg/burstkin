# -*- coding: utf-8 -*-
"""Graph construction for BurstKin velocity.

``build_graph`` performs the preprocessing and graph construction needed by
training and by a graph-agnostic velocity step:

1. raw spliced + unspliced counts -> ``X = S + U``;
2. ``library_size`` / ``counts`` / ``counts``-median normalisation + ``log1p``;
3. highly variable genes (used only for PCA);
4. PCA;
5. feature kNN (default exact 200-NN);
6. velocity graph (default exact 30-NN) and fuzzy connectivities;
7. ``neighbor_means`` for training;
8. optional UMAP from the velocity graph.

It never runs Leiden or any other clustering.  Cluster labels are an
evaluation input and are handled by :func:`burstkin.velocity.cluster_transitions`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData

from .data import (compute_neighbor_means, exact_knn,
                   fuzzy_connectivities_from_knn, knn_to_csr)

GRAPH_METHODS = ("exact", "scanpy", "precomputed")


def _sorted_knn(dist, k):
    """Distance-sorted kNN indices/distances from a scanpy CSR matrix."""
    D = dist.tocsr()
    n = D.shape[0]
    idx = np.empty((n, k), dtype=np.int64)
    dst = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        j = D.indices[lo:hi]
        d = D.data[lo:hi]
        # Ties are common for duplicate expression profiles; break by index
        # so the result is deterministic.
        order = np.lexsort((j, d))[:k]
        if order.size != k:
            raise RuntimeError(
                f"row {i} has {order.size} neighbours, expected {k}")
        idx[i] = j[order]
        dst[i] = d[order]
    return idx, dst


def _scanpy_knn(x_pca, k, n_pcs, random_state):
    """Return distance-sorted scanpy kNN arrays plus its graph.

    scanpy stores ``n_neighbors - 1`` non-self neighbours, so request ``k + 1``
    to obtain exactly ``k``.
    """
    tmp = AnnData(
        X=np.zeros((x_pca.shape[0], 1), dtype=np.float32),
        obsm={"X_pca": np.asarray(x_pca, dtype=np.float32)})
    sc.pp.neighbors(
        tmp, n_neighbors=int(k) + 1, n_pcs=int(n_pcs),
        use_rep="X_pca", random_state=int(random_state))
    idx, dst = _sorted_knn(tmp.obsp["distances"], int(k))
    conn = tmp.obsp["connectivities"].tocsr()
    dist = tmp.obsp["distances"].tocsr()
    neighbors = dict(tmp.uns["neighbors"])
    neighbors["params"] = dict(neighbors.get("params", {}))
    neighbors["params"]["n_neighbors"] = int(k)
    return idx, dst, conn, dist, neighbors


def _distances_from_indices(x_pca, indices):
    """Euclidean distances for precomputed neighbour indices."""
    x = np.asarray(x_pca, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.int64)
    diff = x[idx] - x[:, None, :]
    return np.linalg.norm(diff, axis=2).astype(np.float32)


def _external_array(name, array, n_cells):
    """Validate an external embedding matrix."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != int(n_cells):
        raise ValueError(
            f"{name} must have shape ({n_cells}, d); got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _sort_rows(indices, distances):
    """Sort each kNN row by distance (ties by index)."""
    idx = np.asarray(indices, dtype=np.int64).copy()
    dst = np.asarray(distances, dtype=np.float32).copy()
    if idx.ndim != 2:
        return idx, dst
    for i in range(idx.shape[0]):
        order = np.lexsort((idx[i], dst[i]))
        idx[i] = idx[i][order]
        dst[i] = dst[i][order]
    return idx, dst


def _validate_knn(indices, distances, n_cells, name):
    idx = np.asarray(indices, dtype=np.int64)
    dst = np.asarray(distances, dtype=np.float32)
    if idx.ndim != 2 or idx.shape[0] != n_cells:
        raise ValueError(
            f"{name} indices must have shape ({n_cells}, k); got {idx.shape}")
    if dst.shape != idx.shape:
        raise ValueError(
            f"{name} index/distance shape mismatch: "
            f"{idx.shape} vs {dst.shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= n_cells):
        raise IndexError(f"{name} indices out of range")
    if np.any(idx == np.arange(n_cells)[:, None]):
        raise ValueError(f"{name} contains self loops")
    if not np.all(np.diff(dst, axis=1) >= 0):
        raise ValueError(f"{name} distances are not sorted")
    return idx, dst


def build_graph(
    adata: AnnData,
    *,
    method: str = "exact",
    n_top_genes: Optional[int] = 2000,
    n_pca: int = 50,
    feature_n_neighbors: int = 200,
    velocity_n_neighbors: int = 30,
    connectivities=None,
    distances=None,
    feature_indices=None,
    feature_distances=None,
    velocity_indices=None,
    velocity_distances=None,
    x_pca=None,
    x_umap=None,
    neighbors=None,
    compute_umap: bool = True,
    random_state: int = 0,
    copy: bool = False,
    verbose: bool = False,
) -> AnnData:
    """Build the BurstKin preprocessing and graph object.

    Parameters
    ----------
    adata
        AnnData with raw ``layers['spliced']`` and ``layers['unspliced']``.
        All genes are kept.
    method
        ``"exact"`` (brute-force kNN), ``"scanpy"`` (approximate scanpy kNN),
        or ``"precomputed"`` (use the supplied ``connectivities`` and
        ``feature_indices``).
    n_top_genes
        Number of HVGs used for PCA.  Ignored when ``x_pca`` is supplied.
    n_pca
        Number of principal components.  Ignored when ``x_pca`` is supplied.
    feature_n_neighbors
        Number of non-self neighbours used by the training features.
    velocity_n_neighbors
        Number of non-self neighbours in the velocity / moments graph.
    connectivities
        Precomputed cell x cell connectivities (``method="precomputed"``).
    distances
        Optional precomputed cell x cell distances.
    feature_indices, feature_distances
        Required feature kNN for ``method="precomputed"``.  When
        ``feature_distances`` is omitted, distances are computed from
        ``x_pca`` (or the internally computed PCA).
    velocity_indices, velocity_distances
        Optional velocity kNN metadata for ``method="precomputed"``.
    x_pca
        Optional external cell x PC matrix (e.g. scVelo's ``X_pca``).  When
        supplied, HVG selection and PCA are skipped and this matrix is used
        for graph construction and distance fallbacks.
    x_umap
        Optional external UMAP (e.g. scVelo's ``X_umap``).  When supplied, it
        is attached and UMAP is not recomputed.
    neighbors
        Optional external ``uns['neighbors']`` metadata (e.g. scVelo's).
        When supplied, it is stored as-is; otherwise metadata is built from
        the graph parameters.
    compute_umap
        Compute ``obsm['X_umap']`` from the velocity graph when ``x_umap``
        is not supplied.
    random_state
        Seed for PCA / scanpy neighbours / UMAP.
    copy
        Return a copy instead of modifying ``adata``.
    verbose
        Print progress.

    Returns
    -------
    AnnData
        The same object with ``X`` log-normalised, ``layers['counts']``,
        ``layers['dense_expr']``, ``layers['neighbor_means']``,
        ``obsm['X_pca']`` / ``X_umap``, ``obsp['connectivities']`` /
        ``distances``, ``uns['neighbor_indices']`` /
        ``neighbor_distances`` (feature graph) and
        ``uns['velocity_neighbor_indices']`` / ``velocity_neighbor_distances``
        (velocity graph).

    Notes
    -----
    To reuse an scVelo PCA / graph / UMAP, pass
    ``method="precomputed"`` with scVelo's ``connectivities`` and a feature
    kNN built on its ``X_pca``, plus ``x_pca=``, ``x_umap=`` and
    ``neighbors=``.  ``feature_indices`` (200-NN for training) and
    ``connectivities`` (30-NN for moments/velocity) may come from different
    graphs.  See ``docs/velocity.md`` for a full example.
    """
    method = str(method).lower()
    if method not in GRAPH_METHODS:
        raise ValueError(
            f"method must be one of {GRAPH_METHODS}; got {method!r}")
    if feature_n_neighbors < 1 or velocity_n_neighbors < 1:
        raise ValueError("neighbour counts must be >= 1")
    if "spliced" not in adata.layers or "unspliced" not in adata.layers:
        raise ValueError(
            "build_graph requires raw layers['spliced'] and "
            "layers['unspliced']")
    if copy:
        adata = adata.copy()

    S = sp.csr_matrix(adata.layers["spliced"]).astype(np.float32)
    U = sp.csr_matrix(adata.layers["unspliced"]).astype(np.float32)
    if S.shape != U.shape:
        raise ValueError(f"S/U shape mismatch: {S.shape} vs {U.shape}")
    X = (S + U).tocsr().astype(np.float32)
    if X.shape[0] != adata.n_obs:
        raise ValueError("S/U cell count does not match adata")

    adata.X = X.copy()
    adata.layers["counts"] = X.astype(np.float64)
    library_size = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    if (library_size <= 0).any():
        raise ValueError("all-zero cells found (spliced + unspliced = 0)")
    adata.obs["library_size"] = library_size
    lib_log = np.log1p(library_size)
    adata.obs["library_size_logz"] = (
        lib_log - lib_log.mean()) / lib_log.std()

    sc.pp.normalize_total(adata, target_sum=float(np.median(library_size)))
    sc.pp.log1p(adata)
    adata.layers["dense_expr"] = np.asarray(adata.X.toarray()
                                            if hasattr(adata.X, "toarray")
                                            else adata.X,
                                            dtype=np.float32)
    # Keep X dense for neighbor_means / feature extraction; the raw counts
    # remain sparse in layers['counts'].
    adata.X = adata.layers["dense_expr"]

    if x_pca is not None:
        x_pca = _external_array("x_pca", x_pca, adata.n_obs)
        adata.obsm["X_pca"] = x_pca
        n_pcs_eff = int(x_pca.shape[1])
    else:
        if n_top_genes is not None:
            sc.pp.highly_variable_genes(
                adata, n_top_genes=int(n_top_genes), flavor="seurat")
        else:
            adata.var["highly_variable"] = True
        sc.tl.pca(adata, n_comps=int(n_pca), svd_solver="arpack",
                  random_state=int(random_state))
        x_pca = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
        n_pcs_eff = int(x_pca.shape[1])

    if method == "exact":
        k_exact = max(int(feature_n_neighbors), int(velocity_n_neighbors))
        idx_full, dist_full = exact_knn(x_pca, k_exact)
        feat_idx = idx_full[:, :int(feature_n_neighbors)]
        feat_dist = dist_full[:, :int(feature_n_neighbors)]
        vel_idx = idx_full[:, :int(velocity_n_neighbors)]
        vel_dist = dist_full[:, :int(velocity_n_neighbors)]
        vel_conn = fuzzy_connectivities_from_knn(
            vel_idx, vel_dist, n_obs=adata.n_obs)
        vel_dist_csr = knn_to_csr(vel_idx, vel_dist, n_obs=adata.n_obs)
        _neighbors_meta = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "indices": vel_idx,
            "params": {
                "n_neighbors": int(velocity_n_neighbors),
                "method": "umap",
                "metric": "euclidean",
                "n_pcs": int(n_pcs_eff),
                "use_rep": "X_pca",
                "graph_method": "exact_brute",
            },
        }
    elif method == "scanpy":
        feat_idx, feat_dist, _, _, _ = _scanpy_knn(
            x_pca, feature_n_neighbors, n_pcs_eff, random_state)
        vel_idx, vel_dist, vel_conn, vel_dist_csr, _neighbors_meta = _scanpy_knn(
            x_pca, velocity_n_neighbors, n_pcs_eff, random_state)
        _neighbors_meta["params"]["graph_method"] = "scanpy"
    else:
        if connectivities is None:
            raise ValueError(
                "method='precomputed' requires connectivities")
        if feature_indices is None:
            raise ValueError(
                "method='precomputed' requires feature_indices")
        vel_conn = sp.csr_matrix(connectivities, dtype=np.float32)
        if vel_conn.shape != (adata.n_obs, adata.n_obs):
            raise ValueError(
                "connectivities must be (n_cells, n_cells); got "
                f"{vel_conn.shape}")
        feat_idx = np.asarray(feature_indices, dtype=np.int64)
        feat_dist = (np.asarray(feature_distances, dtype=np.float32)
                     if feature_distances is not None
                     else _distances_from_indices(x_pca, feat_idx))
        feat_idx, feat_dist = _sort_rows(feat_idx, feat_dist)
        if velocity_indices is not None:
            vel_idx = np.asarray(velocity_indices, dtype=np.int64)
            vel_dist = (np.asarray(velocity_distances, dtype=np.float32)
                        if velocity_distances is not None
                        else _distances_from_indices(x_pca, vel_idx))
            vel_idx, vel_dist = _sort_rows(vel_idx, vel_dist)
        else:
            vel_idx = None
            vel_dist = None
        if distances is not None:
            vel_dist_csr = sp.csr_matrix(distances, dtype=np.float32)
        elif vel_idx is not None:
            vel_dist_csr = knn_to_csr(vel_idx, vel_dist, n_obs=adata.n_obs)
        else:
            vel_dist_csr = sp.csr_matrix(vel_conn.shape, dtype=np.float32)
        _neighbors_meta = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "params": {
                "n_neighbors": int(velocity_n_neighbors),
                "method": "precomputed",
                "metric": "euclidean",
                "n_pcs": int(n_pcs_eff),
                "use_rep": "X_pca",
                "graph_method": "precomputed",
            },
        }

    feat_idx, feat_dist = _validate_knn(
        feat_idx, feat_dist, adata.n_obs, "feature")
    if vel_idx is not None:
        vel_idx, vel_dist = _validate_knn(
            vel_idx, vel_dist, adata.n_obs, "velocity")
        adata.uns["velocity_neighbor_indices"] = vel_idx
        adata.uns["velocity_neighbor_distances"] = vel_dist

    adata.obsp["connectivities"] = vel_conn.tocsr()
    adata.obsp["distances"] = vel_dist_csr.tocsr()
    adata.uns["neighbors"] = (
        dict(neighbors) if neighbors is not None else _neighbors_meta)
    adata.uns["neighbor_indices"] = feat_idx
    adata.uns["neighbor_distances"] = feat_dist
    adata.uns["feature_n_neighbors"] = int(feat_idx.shape[1])
    adata.uns["feature_graph_n_neighbors"] = int(
        max(feat_idx.shape[1], velocity_n_neighbors))
    adata.uns["graph_method"] = str(method)

    compute_neighbor_means(
        adata, feat_idx,
        n_neighbor=int(min(30, feat_idx.shape[1])))

    Xd = np.asarray(adata.X)
    adata.var["expr_cell_pcnt"] = (Xd > 0).sum(axis=0) / adata.n_obs
    adata.obs["expr_gene_pcnt"] = (Xd > 0).sum(axis=1) / adata.n_vars

    if x_umap is not None:
        adata.obsm["X_umap"] = _external_array(
            "x_umap", x_umap, adata.n_obs)
    elif compute_umap:
        sc.tl.umap(adata, random_state=int(random_state))
    if verbose:
        n_hvg = (int(np.asarray(adata.var["highly_variable"]).sum())
                 if "highly_variable" in adata.var else 0)
        print(f"[build_graph] {method}: {adata.n_obs} cells x "
              f"{adata.n_vars} genes; feature k={feat_idx.shape[1]}; "
              f"velocity k={velocity_n_neighbors}; HVG={n_hvg}")
    return adata
