# -*- coding: utf-8 -*-
import numpy as np
import torch
from numba import njit, prange

class PointFeatureExtractor:
    """Point-level feature extractor: computes a 26-dim feature vector from the KNN neighborhood.

    For a given (cell, gene) pair, extracts the expression distribution of that gene
    within its KNN neighborhood. The feature vector consists of:

    ===== ===== ====================================================
    Index Dim   Description
    ===== ===== ====================================================
     0     1    Neighborhood mean expression (mean of log1p-transformed counts)
     1     1    Neighborhood expression std (log1p-transformed)
     2-11  10    Quantiles of log1p expression [0.1, 0.2, ..., 1.0]
     12    1    Distance-weighted mean expression (Gaussian kernel)
     13    1    Distance-weighted expression std
     14-23 10    Distance-weighted expression quantiles [0.1, 0.2, ..., 1.0]
     24    1    z-score of cell library size [log(lib_size)]
     25    1    Gene expression prevalence (fraction of cells expressing the gene)
    ===== ===== ====================================================

    Design rationale:
    - Unweighted statistics (0-11): capture the overall shape of the gene's
      expression distribution in the neighborhood
    - Distance-weighted statistics (12-23): give closer neighbors higher weight
      (Gaussian kernel; sigma controls the decay rate)
    - Library size (24): confounder correcting for sequencing depth differences across cells
    - Gene prevalence (25): reflects the gene's overall expression level, helping
      distinguish uniformly low expression vs heterogeneous expression

    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData object, must contain:
        - adata.layers['dense_expr']: dense expression matrix after log1p normalization
        - adata.uns['neighbor_indices']: KNN neighbor indices (n_cells, n_neighbors)
        - adata.uns['neighbor_distances']: KNN neighbor distances
        - adata.obs['library_size_logz']: z-score of library size
        - adata.var['expr_cell_pcnt']: fraction of expressing cells per gene
    sigma : float, default=1.0
        Bandwidth of the distance-weighted Gaussian kernel. The larger sigma, the slower
        the weight decay for distant neighbors.
    """
    def __init__(self, adata, sigma=1.0):
        # Load the precomputed log1p expression matrix
        self.expr_matrix = adata.layers['dense_expr']
        if hasattr(self.expr_matrix, "toarray"):
            self.expr_matrix = self.expr_matrix.toarray()

        self.neighbor_indices = adata.uns['neighbor_indices']
        self.neighbor_distances = adata.uns['neighbor_distances']
        self.library_size_logz = adata.obs['library_size_logz'].values
        self.gene_expr_pcnt = adata.var['expr_cell_pcnt'].values

        self.sigma = sigma
        self.quantiles = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    def extract(self, batch_cells, batch_genes):
        """Extract batch point-level features.

        Parameters
        ----------
        batch_cells : ndarray, shape (N,)
            Array of cell indices.
        batch_genes : ndarray, shape (N,)
            Array of gene indices. One-to-one correspondence with batch_cells.

        Returns
        -------
        features : Tensor, shape (N, 26)
            Feature matrix, computed with Numba acceleration.
        """
        features = _extract_point_features_core(
            self.expr_matrix,
            self.neighbor_indices,
            self.neighbor_distances,
            batch_cells,
            batch_genes,
            self.sigma,
            self.library_size_logz,
            self.gene_expr_pcnt,
            self.quantiles
        )
        return torch.from_numpy(features).float()

# -------------------- Numba core acceleration --------------------

@njit(parallel=True)
def _extract_point_features_core(expr_matrix, neighbor_indices, neighbor_distances,
                                 batch_cells, batch_genes, sigma,
                                 library_size_logz, gene_expr_pcnt, quantiles):
    """Numba-accelerated core function for 26-dim feature extraction.

    For each sample (c_idx, g_idx):
    1. Get the KNN neighborhood expression vector of that cell for the target gene
    2. Compute weights with a Gaussian distance kernel
    3. Compute: mean, std, quantiles, weighted mean, weighted std, weighted quantiles
    4. Concatenate the library size z-score and the gene prevalence

    Parameters
    ----------
    expr_matrix : ndarray, shape (n_cells, n_genes)
        log1p-normalized expression matrix.
    neighbor_indices : ndarray, shape (n_cells, n_neighbors)
        KNN neighbor indices.
    neighbor_distances : ndarray, shape (n_cells, n_neighbors)
        KNN neighbor distances.
    batch_cells : ndarray, shape (N,)
        Cell indices of the current batch.
    batch_genes : ndarray, shape (N,)
        Gene indices of the current batch.
    sigma : float
        Gaussian kernel bandwidth.
    library_size_logz : ndarray, shape (n_cells,)
        z-score of library size.
    gene_expr_pcnt : ndarray, shape (n_genes,)
        Fraction of expressing cells per gene.
    quantiles : ndarray, shape (10,)
        Quantile breakpoints [0.1, ..., 1.0].

    Returns
    -------
    features : ndarray, shape (N, 26)
        Feature matrix.
    """
    n_samples = len(batch_cells)
    n_features = 26
    features = np.zeros((n_samples, n_features))

    sigma_sq = sigma ** 2

    for i in prange(n_samples):
        c_idx = batch_cells[i]
        g_idx = batch_genes[i]

        # Get neighbor indices and distances
        neighbors = neighbor_indices[c_idx]
        distances = neighbor_distances[c_idx]

        # Extract the neighbors' expression values for this gene (1-D)
        sample_expr = expr_matrix[neighbors, g_idx]

        # Gaussian distance weights
        weights = np.exp(-(distances ** 2) / (2 * sigma_sq))
        sum_w = np.sum(weights)
        if sum_w > 1e-10:
            weights /= sum_w
        else:
            weights = np.ones_like(weights) / len(weights)

        # expm1: recover from log1p space back to normalized count space
        counts_sample = np.exp(sample_expr) - 1.0
        n_obs = len(counts_sample)

        # Mean (count space, then log1p-transformed)
        m_counts = np.sum(counts_sample) / n_obs

        # Std (count space, sample std with ddof=1)
        s_counts = 0.0
        if n_obs > 1:
            sq_diff_sum = np.sum((counts_sample - m_counts) ** 2)
            var_counts = sq_diff_sum / (n_obs - 1)
            s_counts = np.sqrt(max(var_counts, 0.0))

        # Quantiles in log1p space
        sorted_expr = np.sort(sample_expr)
        q_vals = _get_quantiles(sorted_expr, quantiles)

        # Distance-weighted statistics (log1p space)
        w_avg = np.sum(sample_expr * weights)
        w_std = np.sqrt(np.sum(weights * (sample_expr - w_avg) ** 2))
        w_q_vals = _get_weighted_quantiles(sample_expr, weights, quantiles)

        # Assemble the 26-dim feature vector
        features[i, 0] = np.log1p(m_counts)          # count mean (log1p)
        features[i, 1] = np.log1p(s_counts)           # count std (log1p)
        features[i, 2:12] = q_vals                    # 10 quantiles
        features[i, 12] = w_avg                       # weighted mean
        features[i, 13] = w_std                       # weighted std
        features[i, 14:24] = w_q_vals                 # 10 weighted quantiles
        features[i, 24] = library_size_logz[c_idx]   # library size z-score
        features[i, 25] = gene_expr_pcnt[g_idx]      # gene prevalence

    return features

@njit
def _get_quantiles(sorted_data, quantiles):
    """Linear-interpolation quantile computation (Numba-accelerated).

    Given sorted data, compute the values at the specified quantile points.
    Linear interpolation handles the case where a quantile point falls
    between two data points.

    Parameters
    ----------
    sorted_data : ndarray
        Sorted 1-D array.
    quantiles : ndarray
        Array of quantile points (range [0, 1]).

    Returns
    -------
    res : ndarray
        The corresponding quantile values.
    """
    n = len(sorted_data)
    res = np.empty(len(quantiles))
    for i, q in enumerate(quantiles):
        idx = q * (n - 1)
        low = int(np.floor(idx))
        high = int(np.ceil(idx))
        weight = idx - low
        res[i] = (1 - weight) * sorted_data[low] + weight * sorted_data[high]
    return res


@njit
def _get_weighted_quantiles(values, weights, quantiles):
    """Weighted quantile computation (Numba-accelerated).

    Computes weighted quantiles by interpolating the cumulative weight distribution.
    Suitable for the distance-weighted quantile estimation in PointFeatureExtractor.

    Parameters
    ----------
    values : ndarray
        Data values.
    weights : ndarray
        Corresponding weights (must be normalized to sum to 1).
    quantiles : ndarray
        Array of quantile points.

    Returns
    -------
    res : ndarray
        The weighted quantile values.
    """
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    cum_w /= cum_w[-1]
    return np.interp(quantiles, cum_w, v)