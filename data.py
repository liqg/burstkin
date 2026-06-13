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
    """读取 Cell Ranger 10x 格式的 H5 文件并返回 AnnData 对象。

    支持 Cell Ranger v3+ 的 HDF5 格式。矩阵在 H5 中以 CSC 格式存储
    (shape = n_genes × n_cells)，转置为 CSR (n_cells × n_genes) 后
    存入 AnnData。

    Parameters
    ----------
    file_path : str
        Cell Ranger 输出的 filtered_feature_bc_matrix.h5 路径。

    Returns
    -------
    adata : AnnData
        包含 counts 矩阵 (X) 和基因/细胞注释的 AnnData 对象。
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
    """读取 Cell Ranger 输出的三个文件 (mtx + barcodes + genes)。

    适用于 Cell Ranger 的 mtx 格式输出。文件需要以特定前缀命名。

    Parameters
    ----------
    path : str
        文件所在目录。
    prefix : str
        文件前缀（如 "filtered_feature_bc_matrix_"）。

    Returns
    -------
    adata : AnnData
        包含 counts 矩阵和注释的 AnnData 对象。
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

# -------------------- 邻居均值计算 --------------------
def compute_neighbor_means(adata: AnnData, neighbor_indices: np.ndarray,
                           n_neighbor=20) -> AnnData:
    """计算每个细胞邻近细胞的基因表达均值 (平滑表达值)。

    对每个细胞，取其前 n_neighbor 个 KNN 邻居，计算这些邻居在
    每个基因上的平均表达（用 expm1 还原到计数空间求均值再 log1p 变换）。

    该结果存储为 adata.layers['neighbor_means']，在训练时作为
    cutoff_sampling 的依据（根据邻居均值筛选信息量大的细胞）。

    Parameters
    ----------
    adata : AnnData
        预处理中的 AnnData 对象。
    neighbor_indices : ndarray, shape (n_cells, n_neighbors)
        KNN 邻居索引矩阵。
    n_neighbor : int, default=20
        使用的邻居数量（通常取前 20 个最近邻）。

    Returns
    -------
    adata : AnnData
        增加了 adata.layers['neighbor_means'] 的对象。
    """
    assert isinstance(neighbor_indices, np.ndarray)
    assert neighbor_indices.ndim == 2
    assert neighbor_indices.shape[0] == adata.n_obs
    assert n_neighbor < neighbor_indices.shape[1]

    expr_matrix = adata.X.A if hasattr(adata.X, "A") else adata.X

    n_cells, n_genes = adata.n_obs, adata.n_vars
    neighbor_means = np.zeros((n_cells, n_genes), dtype=expr_matrix.dtype)

    for i in range(n_cells):
        neighbors = neighbor_indices[i][range(n_neighbor)]
        neighbor_expr = np.expm1(expr_matrix[neighbors])
        neighbor_means[i] = np.mean(neighbor_expr, axis=0)

    adata.layers["neighbor_means"] = np.log1p(neighbor_means)
    return adata

# -------------------- 数据预处理 --------------------
def preprocess_data(adata, n_neighbors=200, n_pca=50, n_top_genes=2000):
    """sckinet 标准数据预处理流程。

    执行以下步骤:
    1. 计算原始文库大小 (library_size) 及其 z-score (library_size_logz)
    2. 保存原始 counts 到 adata.layers['counts']
    3. 标准化 (normalize_total) + log1p 变换
    4. 高可变基因筛选 (Seurat flavor)
    5. PCA 降维
    6. KNN 邻居图构建 (n_neighbors+1 用于特征提取, 默认 201)
    7. UMAP 降维 + Leiden 聚类 (多分辨率)
    8. 计算邻居平均表达 (neighbor_means) 用于采样
    9. 计算基因-细胞表达比例 (expr_cell_pcnt / expr_gene_pcnt)

    Parameters
    ----------
    adata : AnnData
        原始 counts 矩阵 (未归一化)。
    n_neighbors : int, default=200
        KNN 邻居数 (用于特征提取的实际邻居数)。
        注意: 实际传入 sc.pp.neighbors 的是 n_neighbors+1。
    n_pca : int, default=50
        PCA 主成分数。
    n_top_genes : int, default=2000
        高可变基因筛选数量。

    Returns
    -------
    adata : AnnData
        预处理后的 AnnData 对象，包含:
        - layers: counts, scale_counts, dense_expr, neighbor_means
        - obsm: X_pca, X_umap
        - uns: neighbor_indices, neighbor_distances
        - obs: library_size, library_size_logz, expr_gene_pcnt, leiden
        - var: expr_cell_pcnt, highly_variable
    """
    adata.var_names_make_unique()

    # 1. 文库大小计算
    adata.obs['library_size'] = np.asarray(adata.X.sum(axis=1)).flatten()
    lib_log = np.log1p(adata.obs['library_size'])
    adata.obs['library_size_logz'] = (lib_log - lib_log.mean()) / lib_log.std()

    # 2. 保存原始计数 + 标准化
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=np.median(adata.obs['library_size']))
    adata.layers['scale_counts'] = adata.X.toarray()
    sc.pp.log1p(adata)

    # 3. 高可变基因 + PCA
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat')
    sc.tl.pca(adata, n_comps=n_pca, svd_solver='arpack')

    # 4. KNN 图 (大邻域用于特征提取)
    sc.pp.neighbors(adata, use_rep='X_pca', n_neighbors=n_neighbors + 1, metric='euclidean')
    dist_mat = adata.obsp["distances"].toarray()
    nonzero_mask = dist_mat != 0
    indices = np.array([np.where(row)[0] for row in nonzero_mask])
    distances = np.array([dist_mat[i, indices[i]] for i in range(adata.n_obs)])

    # 5. 默认 KNN + UMAP + 多分辨率聚类
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    for res in [0.3, 0.4, 0.5, 1.0, 1.5, 2.0]:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2,
                     resolution=res, key_added=f"leiden_res_{res}")
    adata.obs['leiden'] = adata.obs['leiden_res_1.0']

    # 6. 保存预处理结果
    adata.layers['dense_expr'] = adata.X.toarray()
    adata.var['expr_cell_pcnt'] = (adata.X > 0).toarray().sum(axis=0) / adata.n_obs
    adata.obs['expr_gene_pcnt'] = (adata.X > 0).toarray().sum(axis=1) / adata.n_vars
    adata = compute_neighbor_means(adata, indices)

    adata.uns['neighbor_indices'] = indices
    adata.uns['neighbor_distances'] = distances

    # 7. 兼容 Seurat: counts 转为 float64
    adata.layers['counts'] = adata.layers['counts'].astype(np.float64)

    return adata

def reclust(
    matrix: Union[np.ndarray, spmatrix],
    obs_names: Optional[Sequence[str]] = None,
    var_names: Optional[Sequence[str]] = None,
    n_top_genes: int = 2000,
    n_pca: int = 50,
) -> AnnData:
    """对给定的表达矩阵重新进行标准聚类分析。

    适用于子集数据或新数据的快速聚类。注意: 此函数不构建
    sckinet 所需的 neighbor_indices/neighbor_distances，
    输出不能直接用于 sckinet 训练，需要额外调用
    preprocess_data() 或手动构建 KNN。

    Parameters
    ----------
    matrix : np.ndarray or spmatrix
        表达矩阵 (n_cells, n_genes)，应为原始计数。
    obs_names : Sequence[str], optional
        细胞名。
    var_names : Sequence[str], optional
        基因名。
    n_top_genes : int, default=2000
        高可变基因数。
    n_pca : int, default=50
        PCA 主成分数。

    Returns
    -------
    adata : AnnData
        包含标准化、PCA、UMAP、Leiden 聚类结果的 AnnData 对象。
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
