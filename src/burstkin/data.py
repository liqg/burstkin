# -*- coding: utf-8 -*-
import os
import gzip
import numpy as np
import scipy.sparse
import scanpy as sc
import pandas as pd
import h5py
from anndata import AnnData
from scipy.sparse import spmatrix
from typing import Optional, Sequence, Union

# -------------------- Data reading --------------------
def read_cellranger_h5(file_path):
    """Read a Cell Ranger 10x-format H5 file and return an AnnData object.

    Supports the Cell Ranger v3+ HDF5 format. In the H5 file the matrix is
    stored in CSC format (shape = n_genes × n_cells); it is transposed to CSR
    (n_cells × n_genes) before being stored in AnnData.

    Parameters
    ----------
    file_path : str
        Path to the filtered_feature_bc_matrix.h5 produced by Cell Ranger.

    Returns
    -------
    adata : AnnData
        AnnData object containing the counts matrix (X) and gene/cell annotations.
    """
    with h5py.File(file_path, "r") as f:
        genes = np.array([g.decode("utf-8") for g in f["matrix/features/name"]])
        barcodes = np.array([b.decode("utf-8") for b in f["matrix/barcodes"]])
        data = f["matrix/data"][()]
        indices = f["matrix/indices"][()]
        indptr = f["matrix/indptr"][()]
        shape = f["matrix/shape"][()]  # (n_genes, n_cells)

        csc_matrix = scipy.sparse.csc_matrix((data, indices, indptr), shape=shape)
        csr_matrix = csc_matrix.T.tocsr()  # → (n_cells, n_genes)

        return AnnData(
            X=csr_matrix,
            obs=pd.DataFrame(index=barcodes),
            var=pd.DataFrame(index=genes),
        )


def read_cellranger_3files(path, prefix):
    """Read the three files output by Cell Ranger (mtx + barcodes + genes).

    For the Cell Ranger mtx-format output. Files must be named with a specific prefix.

    Parameters
    ----------
    path : str
        Directory containing the files.
    prefix : str
        File prefix (e.g. "filtered_feature_bc_matrix_").

    Returns
    -------
    adata : AnnData
        AnnData object containing the counts matrix and annotations.
    """
    matrix_file = os.path.join(path, f"{prefix}matrix.mtx.gz")
    barcodes_file = os.path.join(path, f"{prefix}barcodes.tsv.gz")
    genes_file = os.path.join(path, f"{prefix}genes.tsv.gz")

    adata = sc.read_mtx(matrix_file, dtype="int32")
    adata = adata.T

    with gzip.open(barcodes_file, "rt", encoding="utf-8") as f:
        barcodes = [line.strip() for line in f]
    adata.obs_names = barcodes

    with gzip.open(genes_file, "rt", encoding="utf-8") as f:
        genes = [line.strip().split("\t")[0:2] for line in f]
    gene_ids, gene_symbols = zip(*genes)

    adata.var_names = gene_symbols
    adata.var["gene_ids"] = gene_ids

    return adata

# -------------------- Feature-graph helpers --------------------
def exact_knn(X, n_neighbors, chunk_size=4096, n_jobs=-1):
    """Exact k-nearest neighbours by brute force (self excluded).

    Parameters
    ----------
    X : array-like, shape (n_cells, n_features)
        Embedding used for the neighbour search (for example ``X_pca``).
    n_neighbors : int
        Number of non-self neighbours to return.
    chunk_size : int, default=4096
        Number of query cells per brute-force block.
    n_jobs : int, default=-1
        Threads passed to :class:`sklearn.neighbors.NearestNeighbors`.

    Returns
    -------
    indices : ndarray (n_cells, n_neighbors), int64
        Neighbour indices sorted by increasing distance.
    distances : ndarray (n_cells, n_neighbors), float32
        Corresponding Euclidean distances.
    """
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"exact_knn expects a 2-D array; got {X.shape}")
    n_cells = X.shape[0]
    k = int(n_neighbors)
    if k < 1:
        raise ValueError("n_neighbors must be >= 1")
    if k > n_cells - 1:
        raise ValueError(
            f"n_neighbors={k} exceeds n_cells-1={n_cells - 1}")
    nn = NearestNeighbors(
        n_neighbors=min(k + 1, n_cells), algorithm="brute", n_jobs=n_jobs)
    nn.fit(X)
    indices = np.empty((n_cells, k), dtype=np.int64)
    distances = np.empty((n_cells, k), dtype=np.float32)
    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        dist, idx = nn.kneighbors(
            X[start:stop], n_neighbors=min(k + 1, n_cells),
            return_distance=True)
        for row in range(stop - start):
            keep = idx[row] != (start + row)
            row_idx = idx[row][keep][:k]
            row_dist = dist[row][keep][:k]
            if row_idx.size < k:
                raise RuntimeError(
                    "exact_knn could not find enough non-self neighbours")
            indices[start + row] = row_idx
            distances[start + row] = row_dist
    return indices, distances


def knn_to_csr(indices, distances, n_obs=None):
    """Build a directed CSR distance matrix from kNN arrays."""
    indices = np.asarray(indices, dtype=np.int64)
    distances = np.asarray(distances, dtype=np.float32)
    if n_obs is None:
        n_obs = int(indices.max()) + 1 if indices.size else 0
    rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
    return scipy.sparse.csr_matrix(
        (distances.ravel(), (rows, indices.ravel())),
        shape=(int(n_obs), int(n_obs)))


def binary_connectivities_from_knn(indices, n_obs=None):
    """Symmetric binary union of kNN edges plus self, as a CSR matrix.

    This mirrors the reference ``E.binary_conn`` operator: edges are the union
    of the directed kNN edges, the diagonal is forced to one, and all weights
    are one.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if n_obs is None:
        n_obs = int(indices.max()) + 1 if indices.size else 0
    n_obs = int(n_obs)
    rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
    A = scipy.sparse.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, indices.ravel())),
        shape=(n_obs, n_obs))
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(1.0)
    return A.tocsr()


def fuzzy_connectivities_from_knn(indices, distances, n_obs=None):
    """UMAP fuzzy connectivities computed on the supplied exact kNN edges.

    Only the edge weights are fuzzy; the neighbour topology is the exact kNN
    graph passed in.  Uses scVelo's ``compute_connectivities_umap`` so scanpy
    UMAP/Leiden/PAGA and scVelo see the same exact edges.
    """
    from scvelo.preprocessing.neighbors import compute_connectivities_umap
    indices = np.asarray(indices, dtype=np.int64)
    distances = np.asarray(distances, dtype=np.float32)
    if n_obs is None:
        n_obs = int(indices.max()) + 1 if indices.size else 0
    n_neighbors = int(indices.shape[1])
    _, connectivities = compute_connectivities_umap(
        indices, distances, int(n_obs), n_neighbors)
    return connectivities.tocsr()


def extract_knn_arrays(adata: AnnData, n_neighbors: int):
    """Extract the nearest ``n_neighbors`` non-self neighbours from scanpy's graph.

    The distances matrix returned by :func:`scanpy.pp.neighbors` stores each
    row in sparse-CSR order (ascending column index), not in distance order.
    Feature statistics are invariant to that order, but truncating a graph by
    taking the first columns would not select the nearest cells.  This helper
    orders each row by distance and returns exactly ``n_neighbors`` entries.

    Returns
    -------
    indices : ndarray, shape (n_cells, n_neighbors)
        Neighbour cell indices, sorted by increasing distance.
    distances : ndarray, shape (n_cells, n_neighbors)
        Corresponding Euclidean distances.
    indices_col : ndarray, shape (n_cells, n_available)
        Non-self neighbours in sparse-CSR (column) order.  Legacy helper for
        scanpy-graph objects; the exact-kNN path uses :func:`exact_knn`
        instead and stores the exact order directly.
    """
    D = adata.obsp["distances"].tocsr()
    n_cells = adata.n_obs
    if n_neighbors > n_cells - 1:
        raise ValueError(f"n_neighbors={n_neighbors} exceeds n_cells-1={n_cells - 1}")

    # Rows may include the self entry plus an implementation-dependent extra
    # neighbour, so size the legacy array from the largest stored row.
    width = int(max(n_neighbors, int(np.diff(D.indptr).max())))
    indices = np.empty((n_cells, n_neighbors), dtype=np.int64)
    distances = np.empty((n_cells, n_neighbors), dtype=np.float32)
    indices_col = np.empty((n_cells, width), dtype=np.int64)

    for i in range(n_cells):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        cols = D.indices[lo:hi]
        vals = D.data[lo:hi]
        keep = cols != i
        cols, vals = cols[keep], vals[keep]
        if len(cols) < n_neighbors:
            raise ValueError(
                f"cell {i} has only {len(cols)} neighbours (< {n_neighbors})")
        # Legacy column-order list (pad by repeating the last entry).
        indices_col[i, :len(cols)] = cols
        if len(cols) < width:
            indices_col[i, len(cols):] = cols[-1]
        # Nearest k by distance (stable sort keeps ties deterministic).
        if len(cols) > n_neighbors:
            cand = np.argpartition(vals, n_neighbors - 1)[:n_neighbors]
        else:
            cand = np.arange(len(cols))
        order = cand[np.argsort(vals[cand], kind="stable")]
        indices[i] = cols[order]
        distances[i] = vals[order]
    return indices, distances, indices_col


# Backward-compatible private alias: the helper was internal in 0.1.0.
_extract_knn_arrays = extract_knn_arrays


def subset_feature_neighbors(adata: AnnData, n_neighbors: int) -> AnnData:
    """Replace the stored feature graph by its ``n_neighbors`` nearest cells.

    This is the reproducible way to change only the feature-neighbourhood size
    of an existing preprocessed object.  ``X_pca``, the exact 30-NN
    velocity/clustering graph, ``dense_expr``, ``counts`` and
    ``neighbor_means`` are left untouched, so paired feature-k comparisons
    differ only in the graph consumed by
    :class:`burstkin.features.PointFeatureExtractor`.

    Parameters
    ----------
    adata : AnnData
        Object produced by :func:`preprocess_data` (must contain
        ``uns['neighbor_indices']`` and ``uns['neighbor_distances']``).
    n_neighbors : int
        Number of nearest feature neighbours to retain.

    Returns
    -------
    adata : AnnData
        The same object, modified in place.
    """
    idx = np.asarray(adata.uns["neighbor_indices"])
    dist = np.asarray(adata.uns["neighbor_distances"], dtype=np.float32)
    if idx.ndim != 2 or dist.shape != idx.shape:
        raise ValueError("stored neighbour arrays are missing or mis-shaped")
    if n_neighbors > idx.shape[1]:
        raise ValueError(
            f"cannot expand {idx.shape[1]} stored neighbours to {n_neighbors}")
    out_idx = np.empty((idx.shape[0], n_neighbors), dtype=np.int64)
    out_dist = np.empty((idx.shape[0], n_neighbors), dtype=np.float32)
    for i in range(idx.shape[0]):
        order = np.argsort(dist[i], kind="stable")[:n_neighbors]
        out_idx[i] = idx[i, order]
        out_dist[i] = dist[i, order]
    adata.uns["neighbor_indices"] = out_idx
    adata.uns["neighbor_distances"] = out_dist
    adata.uns["feature_n_neighbors"] = int(n_neighbors)
    return adata


# -------------------- Neighbor mean computation --------------------
def compute_neighbor_means(adata: AnnData, neighbor_indices: np.ndarray,
                           n_neighbor=30) -> AnnData:
    """Compute the mean gene expression over each cell's neighbors (smoothed expression).

    For each cell, take its first n_neighbor KNN neighbors and compute their
    mean expression per gene (using expm1 to return to count space for the mean,
    then a log1p transform).

    The result is stored as adata.layers['neighbor_means'] and used during
    training as the basis for cutoff_sampling (selecting informative cells
    based on neighbor means).

    Parameters
    ----------
    adata : AnnData
        AnnData object being preprocessed.
    neighbor_indices : ndarray, shape (n_cells, n_neighbors)
        KNN neighbor index matrix.
    n_neighbor : int, default=30
        Number of neighbors to use (the first ``n_neighbor`` exact kNN
        neighbours).

    Returns
    -------
    adata : AnnData
        Object with adata.layers['neighbor_means'] added.
    """
    assert isinstance(neighbor_indices, np.ndarray)
    assert neighbor_indices.ndim == 2
    assert neighbor_indices.shape[0] == adata.n_obs
    assert n_neighbor <= neighbor_indices.shape[1]

    expr_matrix = adata.X.A if hasattr(adata.X, "A") else adata.X

    n_cells, n_genes = adata.n_obs, adata.n_vars
    neighbor_means = np.zeros((n_cells, n_genes), dtype=expr_matrix.dtype)

    for i in range(n_cells):
        neighbors = neighbor_indices[i][range(n_neighbor)]
        neighbor_expr = np.expm1(expr_matrix[neighbors])
        neighbor_means[i] = np.mean(neighbor_expr, axis=0)

    adata.layers["neighbor_means"] = np.log1p(neighbor_means)
    return adata

# -------------------- Data preprocessing --------------------
def preprocess_data(adata, n_neighbors=100, n_pca=50, n_top_genes=3000,
                    velocity_n_neighbors=30, graph_n_neighbors=None):
    """burstkin standard data preprocessing pipeline.

    Performs the following steps:
    1. Compute the raw library size (library_size) and its z-score (library_size_logz)
    2. Save the raw counts to adata.layers['counts']
    3. Normalization (normalize_total) + log1p transform
    4. Highly variable gene selection (Seurat flavor)
    5. PCA dimensionality reduction
    6. Exact kNN neighbour graph construction for the 26 features (100-NN)
    7. Exact 30-NN graph for UMAP/Leiden/PAGA, moments and velocity
    8. Compute neighbor mean expression (neighbor_means) over the first 30
       exact neighbours for sampling
    9. Compute gene-cell expression fractions (expr_cell_pcnt / expr_gene_pcnt)

    Parameters
    ----------
    adata : AnnData
        Raw counts matrix (not normalized).
    n_neighbors : int, default=100
        Number of neighbours used by the feature statistics.  The graph is an
        exact brute-force kNN graph on ``X_pca`` (self excluded).
    n_pca : int, default=50
        Number of PCA components.
    n_top_genes : int, default=3000
        Number of highly variable genes to select.
    velocity_n_neighbors : int, default=30
        Neighbours in the exact graph used for neighbour means, moments,
        velocity, UMAP/Leiden/PAGA and downstream metrics.  The first
        ``velocity_n_neighbors`` entries of the same exact kNN list are used.
    graph_n_neighbors : int, optional
        Size of the exact kNN search.  Defaults to
        ``max(n_neighbors, velocity_n_neighbors)``; the feature graph uses the
        first ``n_neighbors`` entries and the velocity graph the first
        ``velocity_n_neighbors`` entries.

    Returns
    -------
    adata : AnnData
        Preprocessed AnnData object, containing:
        - layers: counts, scale_counts, dense_expr, neighbor_means
        - obsm: X_pca, X_umap
        - uns: neighbor_indices, neighbor_distances (exact 100),
          burstkin_neighbor_indices, burstkin_neighbor_distances (exact 30),
          feature_n_neighbors, feature_graph_n_neighbors,
          neighbor_means_neighbors, graph_method, neighbors
        - obsp: connectivities (fuzzy weights on the exact 30 edges),
          distances (exact 30), burstkin_connectivities (binary exact 30)
        - obs: library_size, library_size_logz, expr_gene_pcnt, leiden
        - var: expr_cell_pcnt, highly_variable
    """
    adata.var_names_make_unique()

    # 1. Library size computation
    adata.obs['library_size'] = np.asarray(adata.X.sum(axis=1)).flatten()
    lib_log = np.log1p(adata.obs['library_size'])
    adata.obs['library_size_logz'] = (lib_log - lib_log.mean()) / lib_log.std()

    # 2. Save raw counts + normalization
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=np.median(adata.obs['library_size']))
    adata.layers['scale_counts'] = adata.X.toarray()
    sc.pp.log1p(adata)

    # 3. Highly variable genes + PCA
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    sc.tl.pca(adata, n_comps=n_pca, svd_solver='arpack')

    # 4. Exact kNN graph (feature 100-NN, velocity 30-NN from the same list)
    n_neighbors = int(n_neighbors)
    velocity_n_neighbors = int(velocity_n_neighbors)
    k_exact = max(n_neighbors, velocity_n_neighbors)
    if graph_n_neighbors is not None:
        k_exact = max(k_exact, int(graph_n_neighbors))
    k_exact = min(k_exact, int(adata.n_obs) - 1)
    if k_exact < 2:
        raise ValueError("preprocess_data needs at least 3 cells")
    indices_full, distances_full = exact_knn(adata.obsm['X_pca'], k_exact)
    n_neighbors_eff = int(min(n_neighbors, k_exact))
    n_velocity = int(min(velocity_n_neighbors, k_exact))
    n_means = int(min(30, n_neighbors_eff))
    indices = indices_full[:, :n_neighbors_eff]
    distances = distances_full[:, :n_neighbors_eff]
    idx_vel = indices_full[:, :n_velocity]
    dist_vel = distances_full[:, :n_velocity]

    # 5. Exact 30-NN graph for UMAP/Leiden/PAGA and scVelo; fuzzy weights are
    # only for the graph consumers, the topology is the exact kNN list.
    adata.obsp['connectivities'] = fuzzy_connectivities_from_knn(
        idx_vel, dist_vel, adata.n_obs)
    adata.obsp['distances'] = knn_to_csr(idx_vel, dist_vel, adata.n_obs)
    adata.obsp['burstkin_connectivities'] = binary_connectivities_from_knn(
        idx_vel, adata.n_obs)
    adata.uns['neighbors'] = {
        'connectivities_key': 'connectivities',
        'distances_key': 'distances',
        'indices': idx_vel,
        'params': {
            'n_neighbors': int(n_velocity),
            'method': 'umap',          # scanpy-compatible label
            'metric': 'euclidean',
            'n_pcs': int(n_pca),
            'use_rep': 'X_pca',
            'graph_method': 'exact_brute',
        },
    }
    adata.uns['burstkin_neighbor_indices'] = idx_vel
    adata.uns['burstkin_neighbor_distances'] = dist_vel
    adata.uns['neighbor_means_neighbors'] = n_means
    adata.uns['graph_method'] = 'exact_brute'

    # 6. UMAP + multi-resolution clustering on the exact-30 fuzzy graph
    sc.tl.umap(adata)
    for res in [0.3, 0.4, 0.5, 1.0, 1.5, 2.0]:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2,
                     resolution=res, key_added=f"leiden_res_{res}")
    adata.obs['leiden'] = adata.obs['leiden_res_1.0']

    # 7. Save preprocessing results
    adata.layers['dense_expr'] = adata.X.toarray()
    adata.var['expr_cell_pcnt'] = (adata.X > 0).toarray().sum(axis=0) / adata.n_obs
    adata.obs['expr_gene_pcnt'] = (adata.X > 0).toarray().sum(axis=1) / adata.n_vars
    adata = compute_neighbor_means(adata, indices, n_neighbor=n_means)

    adata.uns['neighbor_indices'] = indices
    adata.uns['neighbor_distances'] = distances
    adata.uns['feature_n_neighbors'] = int(n_neighbors_eff)
    adata.uns['feature_graph_n_neighbors'] = int(k_exact)

    # 7. Seurat compatibility: cast counts to float64
    adata.layers['counts'] = adata.layers['counts'].astype(np.float64)

    return adata

def reclust(
    matrix: Union[np.ndarray, spmatrix],
    obs_names: Optional[Sequence[str]] = None,
    var_names: Optional[Sequence[str]] = None,
    n_top_genes: int = 3000,
    n_pca: int = 50,
) -> AnnData:
    """Run standard clustering analysis on a given expression matrix.

    Useful for quick clustering of subset or new data. Note: this function does
    not build the neighbor_indices/neighbor_distances required by burstkin, so
    its output cannot be used directly for burstkin training; an additional call
    to preprocess_data() or a manual KNN construction is needed.

    Parameters
    ----------
    matrix : np.ndarray or spmatrix
        Expression matrix (n_cells, n_genes), should be raw counts.
    obs_names : Sequence[str], optional
        Cell names.
    var_names : Sequence[str], optional
        Gene names.
    n_top_genes : int, default=3000
        Number of highly variable genes.
    n_pca : int, default=50
        Number of PCA components.

    Returns
    -------
    adata : AnnData
        AnnData object containing normalization, PCA, UMAP and Leiden clustering results.
    """
    adata = AnnData(X=matrix.copy())
    adata.layers["counts"] = adata.X.copy()

    if obs_names is not None:
        adata.obs_names = obs_names
    if var_names is not None:
        adata.var_names = var_names
    adata.obs['library_size'] = np.asarray(adata.X.sum(axis=1)).flatten()

    sc.pp.normalize_total(adata, target_sum=np.median(adata.obs['library_size']))
    sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    sc.tl.pca(adata, n_comps=n_pca, svd_solver='arpack')
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)

    for res in [0.3, 0.4, 0.5, 1.0, 1.5, 2.0]:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2,
                     resolution=res, key_added=f"leiden_res_{res}")
    adata.obs['leiden'] = adata.obs['leiden_res_1.0']

    if isinstance(adata.X, np.ndarray):
        adata.var['expr_cell_pcnt'] = (adata.X > 0).sum(axis=0) / adata.n_obs
        adata.obs['expr_gene_pcnt'] = (adata.X > 0).sum(axis=1) / adata.n_vars
    else:
        adata.var['expr_cell_pcnt'] = (adata.X > 0).toarray().sum(axis=0) / adata.n_obs
        adata.obs['expr_gene_pcnt'] = (adata.X > 0).toarray().sum(axis=1) / adata.n_vars

    adata.layers['counts'] = adata.layers['counts'].astype(np.float64)

    return adata
