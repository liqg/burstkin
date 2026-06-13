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

# -------------------- 数据读取 --------------------
def read_cellranger_h5(file_path):
    """正确读取Cell Ranger H5文件（处理CSC格式）"""
    with h5py.File(file_path, "r") as f:
        # 读取基础数据
        genes = np.array([g.decode("utf-8") for g in f["matrix/features/name"]])
        barcodes = np.array([b.decode("utf-8") for b in f["matrix/barcodes"]])
        data = f["matrix/data"][()]
        indices = f["matrix/indices"][()]
        indptr = f["matrix/indptr"][()]
        shape = f["matrix/shape"][()]  # (n_genes, n_cells)

        # 构造CSC矩阵后转置
        csc_matrix = scipy.sparse.csc_matrix((data, indices, indptr), shape=shape)
        csr_matrix = csc_matrix.T.tocsr()  # 转换为(n_cells, n_genes)的CSR格式
        
        return AnnData(X=csr_matrix,obs=pd.DataFrame(index=barcodes),var=pd.DataFrame(index=genes))       

def read_cellranger_3files(path, prefix):
    """读取带有特定前缀的Cell Ranger输出文件，返回AnnData对象"""
    # 构建完整的文件名路径
    matrix_file = os.path.join(path, f"{prefix}matrix.mtx.gz")
    barcodes_file = os.path.join(path, f"{prefix}barcodes.tsv.gz")
    genes_file = os.path.join(path, f"{prefix}genes.tsv.gz")
    
    # 读取数据，指定数据类型为整数
    adata = sc.read_mtx(matrix_file, dtype='int32')
    # 转置矩阵（scanpy默认需要细胞×基因的矩阵）
    adata = adata.T
    
    # 读取barcodes（细胞ID）
    with gzip.open(barcodes_file, 'rt', encoding='utf-8') as f:
        barcodes = [line.strip() for line in f]
    adata.obs_names = barcodes
    
    # 读取基因信息
    with gzip.open(genes_file, 'rt', encoding='utf-8') as f:
        genes = [line.strip().split('\t')[0:2] for line in f]
    # 假设文件格式为：基因ID + 基因符号
    gene_ids, gene_symbols = zip(*genes)
    
    adata.var_names = gene_symbols  # 使用基因符号作为变量名
    adata.var['gene_ids'] = gene_ids  # 保存基因ID信息
    
    return adata

# -------------------- 邻居均值计算 --------------------
def compute_neighbor_means(adata: AnnData, neighbor_indices: np.ndarray, n_neighbor=20) -> AnnData:
    """计算每个细胞的邻近细胞基因表达均值"""
    # 输入验证
    assert isinstance(neighbor_indices, np.ndarray), "需要numpy数组"
    assert neighbor_indices.ndim == 2, "需要二维邻接索引矩阵"
    assert neighbor_indices.shape[0] == adata.n_obs, "细胞数不匹配"
    assert n_neighbor < neighbor_indices.shape[1]
    
    # 转换为密集矩阵 (处理稀疏格式)
    expr_matrix = adata.X.A if hasattr(adata.X, 'A') else adata.X
    
    # 预分配结果矩阵
    n_cells, n_genes = adata.n_obs, adata.n_vars
    neighbor_means = np.zeros((n_cells, n_genes), dtype=expr_matrix.dtype)
    
    # 主计算逻辑
    for i in range(n_cells):
        neighbors = neighbor_indices[i][range(n_neighbor)]
        neighbor_expr = np.expm1(expr_matrix[neighbors])  # 形状 (n_neighbors, n_genes)
        neighbor_means[i] = np.mean(neighbor_expr, axis=0)
    
    # 保存结果
    adata.layers['neighbor_means'] = np.log1p(neighbor_means)
    return adata

# -------------------- 数据预处理 --------------------
def preprocess_data(adata, n_neighbors=200, n_pca=50, n_top_genes=2000):
    """单细胞数据预处理：返回数据、KNN邻居索引、距离矩阵及library size"""
    adata.var_names_make_unique()

    # 计算原始library size
    adata.obs['library_size'] = np.asarray(adata.X.sum(axis=1)).flatten()
    # z-score log(library_size)
    adata.obs['library_size_logz'] = (np.log1p(adata.obs['library_size']) - np.log1p(adata.obs['library_size']).mean()) / np.log1p(adata.obs['library_size']).std()

    # Saving count data
    adata.layers["counts"] = adata.X.copy()
    
    sc.pp.normalize_total(adata, target_sum=np.median(adata.obs['library_size']))
    adata.layers['scale_counts'] = adata.X.toarray()
    # Logarithmize the data
    sc.pp.log1p(adata)
      
    # 高可变基因筛选（使用原始计数）
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    
    # PCA降维
    sc.tl.pca(adata, n_comps=n_pca, svd_solver='arpack')
    
    # KNN网络构建 for kinetics analysis
    sc.pp.neighbors(adata,use_rep='X_pca',n_neighbors=n_neighbors+1,metric='euclidean')
    a = (adata.obsp["distances"] != 0).toarray()
    indices = np.array([np.where(row)[0] for row in a])
    distances = adata.obsp["distances"].toarray()[a].reshape(indices.shape)

    # knn again using default params
    sc.pp.neighbors(adata)

    sc.tl.umap(adata)
    # 定义需要尝试的多个分辨率
    resolutions = [0.3,0.4,0.5, 1.0, 1.5, 2.0]
    for res in resolutions:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2, resolution=res, key_added=f"leiden_res_{res}")
    # default 1.0
    adata.obs['leiden'] = adata.obs['leiden_res_1.0']

    adata.layers['dense_expr'] = adata.X.toarray()
    adata.var['expr_cell_pcnt'] = (adata.X > 0).toarray().sum(axis=0) / adata.n_obs
    adata.obs['expr_gene_pcnt'] = (adata.X > 0).toarray().sum(axis=1) / adata.n_vars
    adata = compute_neighbor_means(adata, indices)

    adata.uns['neighbor_indices'] = indices
    adata.uns['neighbor_distances'] = distances
    
    # 兼容R中的seurat
    adata.layers['counts'].data = adata.layers['counts'].data.astype(np.float64)

    return adata

def reclust(
    matrix: Union[np.ndarray, spmatrix],  # 支持稠密/稀疏矩阵
    obs_names: Optional[Sequence[str]] = None,  # 显式标注字符串序列
    var_names: Optional[Sequence[str]] = None,  # 显式标注字符串序列
    n_top_genes: int = 2000,  # 显式标注int
    n_pca: int = 50  # 显式标注int
) -> AnnData:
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
    
    resolutions = [0.3,0.4,0.5, 1.0, 1.5, 2.0]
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
    # 兼容R中的seurat
    adata.layers['counts'] = adata.layers['counts'].astype(np.float64)
    
    return adata
