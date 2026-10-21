import numpy as np
import pandas as pd
from scipy.sparse import issparse

def compute_knn_mom(adata, layer='scale_counts', mode='NB'):
    r"""Local method of moments over KNN neighborhoods.

    For each cell, estimate burst parameters from the moments of its KNN neighbors.
    Used to cross-validate the neural-network predictions.

    Two modes:

    **NB (2-parameter, Negative Binomial):**
        Assume X ~ NB(f, s), where f = burst frequency, s = burst size:
            f = μ / s,   s = (σ² - μ) / μ

    **BP (3-parameter, Beta-Poisson / Peccoud):**
        Estimate burst parameters from the first three factorial moments (r₁, r₂, r₃):
            r₁ = E[X]
            r₂ = E[X(X-1)] / E[X]
            r₃ = E[X(X-1)(X-2)] / E[X(X-1)]

        Peccoud estimators:
            f = 2r₁(r₃ - r₂) / (r₁r₂ - 2r₁r₃ + r₂r₃)         [frequency]
            μ = 2(r₃-r₂)(r₁-r₃)(r₂-r₁) / ((r₁r₂-2r₁r₃+r₂r₃)(r₁-2r₂+r₃))   [off-rate]
            v = (2r₁r₃ - r₁r₂ - r₂r₃) / (r₁ - 2r₂ + r₃)        [synthesis rate]
            s = v / μ                                             [burst size]

    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData object (requires neighbor_indices).
    layer : str, default='scale_counts'
        Expression matrix layer to use.
    mode : str, default='NB'
        Estimation mode: 'NB' (2-parameter) or 'BP' (3-parameter).

    Returns
    -------
    res : dict
        Contains:
        - 'gene': list of gene names
        - 'bfreq': (n_genes, n_cells) burst frequency
        - 'bsize': (n_genes, n_cells) burst size
        - 'ksyn': (n_genes, n_cells) synthesis rate (BP mode only)
    """
    # 1. Extract data
    # counts has shape (n_cells, n_genes)
    counts = adata.layers[layer]
    if hasattr(counts, 'toarray'):
        counts = counts.toarray()
        
    knn_indices = adata.uns['neighbor_indices']
    n_cells, n_genes = counts.shape
    
    # Initialize result arrays (n_genes, n_cells)
    f_arr = np.full((n_genes, n_cells), np.nan)
    s_arr = np.full((n_genes, n_cells), np.nan)
    mu_arr = np.full((n_genes, n_cells), np.nan)
    v_arr = np.full((n_genes, n_cells), np.nan)

    print(f"Calculating {mode} MoM on KNN neighborhoods...")
    
    # 2. Loop over cells and compute local moments (mirrors feature extraction)
    for i in range(n_cells):
        # Expression values of the current cell and its neighbors (n_neighbors, n_genes)
        neighbor_idx = knn_indices[i]
        local_data = counts[neighbor_idx, :].T  # transpose to (n_genes, n_neighbors)

        # First three factorial moments
        m1 = np.mean(local_data, axis=1)
        
        if mode == 'NB':
            # 2-parameter case: s = (var-mu)/mu
            var = np.var(local_data, axis=1)
            mask = var > m1
            s = np.where(mask, (var - m1) / (m1 + 1e-9), np.nan)
            f = np.where(mask, m1 / (s + 1e-9), np.nan)
            
            f_arr[:, i] = f
            s_arr[:, i] = s
            
        elif mode == 'BP':
            # Peccoud 3-parameter case
            e2 = np.mean(local_data * (local_data - 1), axis=1)
            e3 = np.mean(local_data * (local_data - 1) * (local_data - 2), axis=1)
            
            r1 = m1
            r2 = e2 / (m1 + 1e-9)
            r3 = e3 / (e2 + 1e-9)
            
            # Explicit implementation of the Peccoud estimator
            denom1 = (r1*r2 - 2*r1*r3 + r2*r3)
            denom2 = (r1 - 2*r2 + r3)
            
            # frequency lambda (f)
            f = (2*r1*(r3-r2)) / (denom1 + 1e-9)
            # off-rate mu
            mu = (2*(r3-r2)*(r1-r3)*(r2-r1)) / (denom1 * denom2 + 1e-9)
            # synthesis rate v
            v = (2*r1*r3 - r1*r2 - r2*r3) / (denom2 + 1e-9)
            
            s = v / (mu + 1e-9)
            
            # Physical constraint: frequency and size must be positive
            valid = (f > 0) & (s > 0)
            f_arr[:, i] = np.where(valid, f, np.nan)
            s_arr[:, i] = np.where(valid, s, np.nan)
            v_arr[:, i] = np.where(valid, v, np.nan)
            mu_arr[:, i] = np.where(valid, mu, np.nan)

    # 3. Build the result dict
    res = {
        'gene': adata.var_names.values,
        'bfreq': f_arr, 
        'bsize': s_arr
    }
    if mode == 'BP':
        res['ksyn'] = v_arr
        
    return res


def compute_global_mom(adata, layer='scale_counts', mode='NB'):
    r"""Global method of moments over all cells.

    Unlike compute_knn_mom, this function uses the expression data of all cells
    to compute global per-gene moments (no KNN neighborhood needed).

    The math and mode options are identical to compute_knn_mom.

    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData object.
    layer : str, default='scale_counts'
        Expression matrix layer to use. Falls back to adata.X if absent.
    mode : str, default='NB'
        Estimation mode: 'NB' (2-parameter) or 'BP' (3-parameter).

    Returns
    -------
    res : dict
        Contains:
        - 'gene': list of gene names
        - 'bfreq': (n_genes,) global burst frequency per gene
        - 'bsize': (n_genes,) global burst size per gene
        - 'ksyn': (n_genes,) global synthesis rate (BP mode only)
    """
    # 1. Extract data (n_cells, n_genes)
    if layer in adata.layers:
        counts = adata.layers[layer]
    else:
        counts = adata.X
        
    n_cells, n_genes = counts.shape
    eps = 1e-9

    # Handle sparse and dense matrices separately for efficient mean computation
    if issparse(counts):
        def get_mean(x): return np.array(x.mean(axis=0)).flatten()
        m1 = get_mean(counts)
        # Compute E[X*(X-1)] and E[X*(X-1)*(X-2)]
        e2 = get_mean(counts.power(2)) - m1
        # e3 expansion: X(X-1)(X-2) = X^3 - 3X^2 + 2X
        e3 = get_mean(counts.power(3)) - 3 * get_mean(counts.power(2)) + 2 * m1
        var = get_mean(counts.power(2)) - m1**2
    else:
        m1 = np.mean(counts, axis=0)
        e2 = np.mean(counts * (counts - 1), axis=0)
        e3 = np.mean(counts * (counts - 1) * (counts - 2), axis=0)
        var = np.var(counts, axis=0)

    # Initialize results
    f_vec = np.full(n_genes, np.nan)
    s_vec = np.full(n_genes, np.nan)
    mu_vec = np.full(n_genes, np.nan)

    print(f"Calculating global {mode} MoM for {n_genes} genes...")

    # 2. Computation logic
    if mode == 'NB':
        # 2-parameter case: s = (var-mu)/mu
        mask = var > m1
        s = np.where(mask, (var - m1) / (m1 + eps), np.nan)
        f = np.where(mask, m1 / (s + eps), np.nan)
        
        f_vec = f
        s_vec = s

    elif mode == 'BP':
        # Peccoud 3-parameter case (from factorial moments)
        r1 = m1
        r2 = e2 / (m1 + eps)
        r3 = e3 / (e2 + eps)
        
        denom1 = (r1 * r2 - 2 * r1 * r3 + r2 * r3)
        denom2 = (r1 - 2 * r2 + r3)
        
        # frequency lambda (f)
        f = (2 * r1 * (r3 - r2)) / (denom1 + eps)
        # off-rate mu
        mu = (2 * (r3 - r2) * (r1 - r3) * (r2 - r1)) / (denom1 * denom2 + eps)
        # synthesis rate v
        v = (2 * r1 * r3 - r1 * r2 - r2 * r3) / (denom2 + eps)
        # burst size s = v / mu
        s = v / (mu + eps)
        
        # Physical constraint: frequency and size must be positive and valid
        valid = (f > 0) & (s > 0) & (mu > 0)
        f_vec = np.where(valid, f, np.nan)
        s_vec = np.where(valid, s, np.nan)
        v_vec = np.where(valid, v, np.nan)

    # 3. Assemble the return value
    res = {
        'gene': adata.var_names.values,
        'bfreq': f_vec, 
        'bsize': s_vec
    }
    if mode == 'BP':
        res['ksyn'] = v_vec
        
    return res