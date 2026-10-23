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

    n_features = 26
    feature_name = "v1"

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


@njit(inline="always")
def _interp_right(x, xp, fp):
    """Linear interpolation with NumPy ``np.interp`` right-continuous semantics.

    ``xp`` must be non-decreasing.  When ``xp`` contains duplicates, NumPy
    treats the point as the *last* entry with ``xp[j] <= x`` before
    interpolating towards ``xp[j + 1]``; the same convention is used here so
    that zero-weight unique values (which produce duplicate cumulative
    weights) behave exactly as in ``np.interp``.
    """
    n = len(xp)
    if x < xp[0]:
        return fp[0]
    if x >= xp[n - 1]:
        return fp[n - 1]
    # Rightmost index with xp[j] <= x (searchsorted 'right' - 1).
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if xp[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    j = lo - 1
    x0 = xp[j]
    x1 = xp[j + 1]
    # j is rightmost with xp[j] <= x and x < xp[-1], hence x1 > x >= x0.
    return fp[j] + (fp[j + 1] - fp[j]) * (x - x0) / (x1 - x0)


@njit
def _get_weighted_quantiles(values, weights, quantiles):
    """Weighted quantile computation (Numba-accelerated).

    The previous implementation sorted values with ``np.argsort`` and ran
    ``np.interp`` over the per-element cumulative weights.  For non-uniform
    weights that result depends on the arbitrary order of tied values chosen
    by ``np.argsort`` (and therefore on the sort implementation).  This
    implementation is tie-invariant:

    1. sort values;
    2. merge equal values, summing their weights, to obtain unique values and
       summed weights;
    3. use the cumulative summed weights and interpolate on the unique values.

    Uniform weights take the legacy per-element path.  That path is already
    tie-invariant because all weights are equal, and keeping it preserves the
    exact historical output for the common uniform-weight fallback.

    Edge cases:

    * zero-weight unique values are kept; their duplicate cumulative weights
      follow ``np.interp``'s right-continuous convention (the last duplicate
      wins);
    * ``quantiles`` are in (0, 1]; the last quantile returns the largest
      value (``np.interp`` behaviour at the right boundary);
    * a non-positive/non-finite total weight (never produced by the Gaussian
      kernel, which falls back to uniform weights) falls back to the legacy
      uniform path.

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
    n = len(values)
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]

    w_min = w[0]
    w_max = w[0]
    for i in range(1, n):
        if w[i] < w_min:
            w_min = w[i]
        if w[i] > w_max:
            w_max = w[i]

    if w_max == w_min:
        # Uniform weights: legacy per-element cumulative interpolation.  The
        # result does not depend on the argsort tie order because every weight
        # is identical.
        if w_max > 0.0 and np.isfinite(w_max):
            cum_w = np.cumsum(w)
            cum_w /= cum_w[-1]
            return np.interp(quantiles, cum_w, v)
        # All-zero (or non-finite) constant weights: defensive per-element
        # uniform fallback, matching the zero-sum Gaussian fallback.
        return np.interp(quantiles, np.arange(1, n + 1) / n, v)

    # Merge tied values, summing their weights.
    v_unq = np.empty(n, dtype=v.dtype)
    w_unq = np.empty(n, dtype=np.float64)
    m = 0
    for i in range(n):
        if m > 0 and v[i] == v_unq[m - 1]:
            w_unq[m - 1] += w[i]
        else:
            v_unq[m] = v[i]
            w_unq[m] = w[i]
            m += 1

    cum_w = np.empty(m, dtype=np.float64)
    total = 0.0
    for i in range(m):
        total += w_unq[i]
        cum_w[i] = total

    if not (total > 0.0) or not np.isfinite(total):
        # Defensive fallback: per-element uniform weights (the same convention
        # as the zero-sum Gaussian fallback in PointFeatureExtractor).  This is
        # unreachable for the normalized Gaussian weights used there.
        cum_u = np.arange(1, n + 1) / n
        return np.interp(quantiles, cum_u, v)

    for i in range(m):
        cum_w[i] /= total

    res = np.empty(len(quantiles), dtype=np.float64)
    for k in range(len(quantiles)):
        res[k] = _interp_right(quantiles[k], cum_w, v_unq)
    return res


# -------------------- V3: distribution-shape features --------------------
class PointFeatureExtractorV3(PointFeatureExtractor):
    """26 production features plus five scale-free distribution-shape features.

    The production features describe the *level and spread* of the local
    expression distribution but never expose the zero fraction or the
    Poisson-corrected dispersion explicitly.  Both are the moments that
    separate burst frequency from burst size, so five extra features are
    appended:

        ===== ===== ====================================================
        Index Dim   Description
        ===== ===== ====================================================
         26    1    zero fraction in count space (neighbours with count 0)
         27    1    log1p(Fano factor) = log1p(var / mean) in count space
         28    1    log1p(CV^2) = log1p(var / mean^2) in count space
         29    1    signed log1p(skewness) of the count distribution
         30    1    signed log1p(excess kurtosis) of the count distribution
        ===== ===== ====================================================
    """

    n_features = 31
    feature_name = "v3"

    def extract(self, batch_cells, batch_genes):
        features = _extract_point_features_core_v3(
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


@njit(parallel=True)
def _extract_point_features_core_v3(expr_matrix, neighbor_indices,
                                    neighbor_distances, batch_cells,
                                    batch_genes, sigma, library_size_logz,
                                    gene_expr_pcnt, quantiles):
    """Numba core for the 31-dim feature vector (V3 shape features)."""
    n_samples = len(batch_cells)
    n_features = 31
    features = np.zeros((n_samples, n_features))
    sigma_sq = sigma ** 2

    for i in prange(n_samples):
        c_idx = batch_cells[i]
        g_idx = batch_genes[i]
        neighbors = neighbor_indices[c_idx]
        distances = neighbor_distances[c_idx]
        sample_expr = expr_matrix[neighbors, g_idx]

        weights = np.exp(-(distances ** 2) / (2 * sigma_sq))
        sum_w = np.sum(weights)
        if sum_w > 1e-10:
            weights /= sum_w
        else:
            weights = np.ones_like(weights) / len(weights)

        counts_sample = np.exp(sample_expr) - 1.0
        n_obs = len(counts_sample)
        m_counts = np.sum(counts_sample) / n_obs
        s_counts = 0.0
        if n_obs > 1:
            sq_diff_sum = np.sum((counts_sample - m_counts) ** 2)
            var_counts = sq_diff_sum / (n_obs - 1)
            s_counts = np.sqrt(max(var_counts, 0.0))
        else:
            var_counts = 0.0

        sorted_expr = np.sort(sample_expr)
        q_vals = _get_quantiles(sorted_expr, quantiles)

        w_avg = np.sum(sample_expr * weights)
        w_std = np.sqrt(np.sum(weights * (sample_expr - w_avg) ** 2))
        w_q_vals = _get_weighted_quantiles(sample_expr, weights, quantiles)

        features[i, 0] = np.log1p(m_counts)
        features[i, 1] = np.log1p(s_counts)
        features[i, 2:12] = q_vals
        features[i, 12] = w_avg
        features[i, 13] = w_std
        features[i, 14:24] = w_q_vals
        features[i, 24] = library_size_logz[c_idx]
        features[i, 25] = gene_expr_pcnt[g_idx]

        # --- V3 shape statistics ---
        n_zero = 0
        for v in counts_sample:
            if v <= 0.0:
                n_zero += 1
        features[i, 26] = n_zero / float(n_obs)

        fano = var_counts / max(m_counts, 1e-8)
        cv2 = var_counts / max(m_counts * m_counts, 1e-8)
        features[i, 27] = np.log1p(max(fano, 0.0))
        features[i, 28] = np.log1p(max(cv2, 0.0))

        skew = 0.0
        exkurt = 0.0
        if n_obs > 2 and s_counts > 1e-12:
            dev = counts_sample - m_counts
            m3 = np.mean(dev ** 3)
            m4 = np.mean(dev ** 4)
            skew = m3 / (s_counts ** 3)
            exkurt = m4 / (s_counts ** 4) - 3.0
        features[i, 29] = np.sign(skew) * np.log1p(abs(skew))
        features[i, 30] = np.sign(exkurt) * np.log1p(abs(exkurt))

    return features


# -------------------- Feature extractor registry --------------------
FEATURE_EXTRACTORS = {
    "v1": PointFeatureExtractor,
    "v3": PointFeatureExtractorV3,
}
_FEATURE_ALIASES = {
    "base": "v1",
    "26": "v1",
    "31": "v3",
}
_FEATURE_BY_DIM = {26: "v1", 31: "v3"}


def get_feature_extractor(feature="v1"):
    """Resolve a feature name or extractor class.

    Parameters
    ----------
    feature : str or type, default="v1"
        ``"v1"``/``"base"`` (26 dims), ``"v3"`` (31 dims), or an extractor
        class subclassing :class:`PointFeatureExtractor`.

    Returns
    -------
    type
        The extractor class.
    """
    if isinstance(feature, type):
        if issubclass(feature, PointFeatureExtractor):
            return feature
        raise ValueError(f"{feature!r} is not a PointFeatureExtractor subclass")
    if isinstance(feature, str):
        key = feature.strip().lower()
        key = _FEATURE_ALIASES.get(key, key)
        if key in FEATURE_EXTRACTORS:
            return FEATURE_EXTRACTORS[key]
    raise ValueError(
        f"Unknown feature set {feature!r}; choose from "
        f"{sorted(FEATURE_EXTRACTORS)} (aliases: {sorted(_FEATURE_ALIASES)}).")


def feature_name_from_extractor(extractor):
    """Return the registry name (``"v1"``/``"v3"``) for an extractor or class."""
    cls = extractor if isinstance(extractor, type) else type(extractor)
    for name, registered in FEATURE_EXTRACTORS.items():
        if cls is registered:
            return name
    return str(getattr(cls, "feature_name", cls.__name__))


def feature_name_from_input_dim(input_dim):
    """Map a model input dimension to its feature-set name.

    Raises
    ------
    ValueError
        If the dimension is not one of the registered feature sets.
    """
    try:
        return _FEATURE_BY_DIM[int(input_dim)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"No registered feature set for input_dim={input_dim!r}; "
            f"known dimensions: {sorted(_FEATURE_BY_DIM)}.")
