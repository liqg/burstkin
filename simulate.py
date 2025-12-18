# -*- coding: utf-8 -*-
from scipy.stats import nbinom
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score
import numpy as np
import scanpy as sc
import pandas as pd
from anndata import AnnData
from scipy.sparse import spmatrix
from typing import Optional, Sequence, Union

def simulate_nb2(adata, layer_prefix=None):
    """
    基于 NB2 预测的 bfreq 和 bsize 生成模拟计数矩阵。
    """
    if layer_prefix is None:
        layer_prefix = "NB2_"
    bfreq = adata.layers[f'{layer_prefix}bfreq']
    bsize = adata.layers[f'{layer_prefix}bsize']
    p = 1.0 / (1.0 + bsize)
    
    # 模拟采样
    sim_matrix = nbinom.rvs(bfreq, p)
    
    return sim_matrix

def reclust(
    matrix: Union[np.ndarray, spmatrix],  # 支持稠密/稀疏矩阵
    obs_names: Optional[Sequence[str]] = None,  # 显式标注字符串序列
    var_names: Optional[Sequence[str]] = None,  # 显式标注字符串序列
    n_top_genes: int = 2000,  # 显式标注int
    n_pca: int = 50  # 显式标注int
) -> AnnData:
    adata = AnnData(X=matrix.copy())
    
    if obs_names is not None:
        adata.obs_names = obs_names
    if var_names is not None:
        adata.var_names = var_names
    adata.obs['library_size'] = np.asarray(adata.X.sum(axis=1)).flatten()

    sc.pp.normalize_total(adata, target_sum=1e5)
    sc.pp.log1p(adata)
      
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    sc.tl.pca(adata, n_comps=n_pca, svd_solver='arpack')
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    
    resolutions = [0.5, 1.0, 1.5, 2.0]
    for res in resolutions:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2, resolution=res, key_added=f"leiden_res_{res}")
    adata.obs['leiden'] = adata.obs['leiden_res_1.0']

    # 修复稠密矩阵的.toarray()报错问题
    if isinstance(adata.X, np.ndarray):
        adata.var['expr_cell_pcnt'] = (adata.X > 0).sum(axis=0) / adata.n_obs
        adata.obs['expr_gene_pcnt'] = (adata.X > 0).sum(axis=1) / adata.n_vars
    else:
        adata.var['expr_cell_pcnt'] = (adata.X > 0).toarray().sum(axis=0) / adata.n_obs
        adata.obs['expr_gene_pcnt'] = (adata.X > 0).toarray().sum(axis=1) / adata.n_vars
    
    return adata    

