import numpy as np
import pandas as pd
from libpysal.weights import W, WSP
import esda
from joblib import Parallel, delayed
from typing import Optional, List, Union

# -------------------- Weight matrix construction --------------------
def _get_knn_w(adata, cell_indices: Optional[Union[List[int], np.ndarray]] = None,
              weight_matrix: str = 'connectivities') -> W:
    """Extract a KNN graph weight matrix from AnnData and convert it to a libpysal.W object.

    Parameters
    ----------
    adata : AnnData
        AnnData object containing the KNN graph (sc.pp.neighbors must have been run).
    cell_indices : list or ndarray, optional
        Cell subset indices (to compute only for a subset of cells).
    weight_matrix : str, default='connectivities'
        Name of the weight matrix to use ('connectivities' or 'distances').

    Returns
    -------
    w : libpysal.weights.W
        Spatial weight matrix object.
    """
    # Verify that the weight matrix exists
    if weight_matrix not in adata.obsp:
        raise ValueError(f"Weight matrix '{weight_matrix}' not found in adata.obsp! Run scanpy.pp.neighbors to build the KNN first")
    
    weight_data = adata.obsp[weight_matrix]
    
    # Handle cell subset
    if cell_indices is not None:
        cell_indices = np.asarray(cell_indices)
        # Verify the index range
        if cell_indices.max() >= adata.n_obs or cell_indices.min() < 0:
            raise ValueError(f"Cell indices out of range (valid range: 0-{adata.n_obs-1})")
        # Subset the weight matrix (slice the sparse matrix directly, avoiding a dense conversion)
        weight_data = weight_data[np.ix_(cell_indices, cell_indices)]
    
    # Build the libpysal weight object (supports sparse matrices)
    if isinstance(weight_data, np.ndarray):
        w = W(weight_data)
    else:  # sparse matrix (scipy.spmatrix)
        wsp = WSP(weight_data)
        w = wsp.to_W()
    
    return w

# -------------------- Basic Moran's I computation --------------------
def _calculate_moran_i_w(expression_data: np.ndarray, weight_matrix: W) -> dict:
    r"""Compute the global Moran's I of a single expression vector.

    Moran's I measures spatial autocorrelation, with the formula:
        I = (n / ΣᵢΣⱼwᵢⱼ) · (ΣᵢΣⱼwᵢⱼ(xᵢ-x̄)(xⱼ-x̄)) / (Σᵢ(xᵢ-x̄)²)

    where wᵢⱼ are the spatial weights (here the KNN adjacency matrix).

    Parameters
    ----------
    expression_data : ndarray, shape (n_cells,)
        Gene expression vector.
    weight_matrix : W
        libpysal spatial weight matrix.

    Returns
    -------
    result : dict
        - moran_i: Moran's I statistic
        - expected_i: expected value under the null hypothesis
        - p_value_norm: normal-approximation p-value
        - p_value_sim: permutation-test p-value (recommended)
    """
    if len(expression_data) == 0:
        raise ValueError("expression_data must not be empty!")
    if len(expression_data) != weight_matrix.n:
        raise ValueError(f"Expression data length ({len(expression_data)}) does not match the weight matrix size ({weight_matrix.n})!")

    moran = esda.Moran(expression_data, weight_matrix)

    result = {
        'moran_i': round(moran.I, 4),
        'expected_i': round(moran.EI, 4),
        'p_value_norm': round(moran.p_norm, 4),
        'p_value_sim': round(moran.p_sim, 4),
    }
    return result

# -------------------- Single-gene computation helper --------------------
def _calculate_moran_single_gene(adata, gene_info: tuple, w: W, cell_indices: Optional[np.ndarray],
                                layer: str = '') -> dict:
    """Internal helper: called during batch computation to avoid re-processing the weight matrix"""
    gene_name, gene_index = gene_info
    # Extract expression data
    if cell_indices is None:
        cell_indices = slice(None)
    
    if layer != "":
        if layer in adata.layers:
            expr = adata.layers[layer][cell_indices, gene_index]
        else:
            raise ValueError(f"layer {layer} not found!")
    else:
        expr = adata.X[cell_indices, gene_index]
    
    expression_data = expr.toarray().flatten() if hasattr(expr, 'toarray') else expr.flatten()
    # Compute and return the result
    result = _calculate_moran_i_w(expression_data, w)
    result.update({'gene_name':gene_name})
    return result

# -------------------- Batch Moran's I computation --------------------
def calculate_moran_i(adata, gene_names: Optional[Union[List[str], str]] = None,
                     cell_indices: Optional[Union[List[int], np.ndarray]] = None,
                     weight_matrix: str = 'connectivities', layer: str = '',
                     n_jobs: int = 10, verbose: int = 0,
                     backend: str = 'loky') -> pd.DataFrame:
    """Compute spatial autocorrelation (Moran's I) for multiple genes in batch.

    Uses Joblib for parallel computation; commonly used to select genes with
    significant spatial expression patterns.

    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData object.
    gene_names : list of str or str, optional
        List of gene names to compute, or a single gene name. Defaults to all genes.
    cell_indices : list or ndarray, optional
        Cell subset indices.
    weight_matrix : str, default='connectivities'
        Spatial weight matrix to use.
    layer : str, default=''
        Expression matrix layer to use. An empty string means adata.X.
    n_jobs : int, default=10
        Number of parallel processes.
    verbose : int, default=0
        Joblib verbosity level.
    backend : str, default='loky'
        Joblib parallel backend.

    Returns
    -------
    df_results : pd.DataFrame
        Result table sorted by descending Moran's I, containing:
        - gene_name: gene name
        - moran_i, expected_i, p_value_norm, p_value_sim
    """
    # 1. Filter valid genes
    if gene_names is not None:
        if isinstance(gene_names, str):
            # If the input is a single string, convert it to a length-1 list
            gene_names = [gene_names]       
        # Keep genes present in adata.var_names
        valid_genes = [(name, adata.var_names.get_loc(name)) 
                      for name in gene_names if name in adata.var_names]
    else:
        valid_genes = [(name, idx) for idx, name in enumerate(adata.var_names)]
        
    if not valid_genes:
        raise ValueError("No valid genes to compute! Please check gene_names")
    
    # 2. Precompute the weight matrix (avoid recomputing it per gene, improving efficiency)
    w = _get_knn_w(adata, cell_indices, weight_matrix)
    
    # 3. Parallel computation (multiple genes processed simultaneously)
    para = Parallel(n_jobs=n_jobs, verbose=verbose, backend=backend)
    tasks = [delayed(_calculate_moran_single_gene)(adata, gene_info, w, cell_indices, layer) for gene_info in valid_genes]
    results = para(tasks)
    
    # 4. Assemble the results DataFrame (add significance markers)
    df_results = pd.DataFrame(results)
    # Sort by descending Moran's I (prioritizing highly positively correlated genes, which are more strongly associated with clusters)
    df_results = df_results.sort_values('moran_i', ascending=False).reset_index(drop=True)
    
    return df_results