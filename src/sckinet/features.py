# -*- coding: utf-8 -*-
import numpy as np
import torch
from numba import njit, prange

class PointFeatureExtractor:
    """点级别特征提取器：从 KNN 邻域计算 26 维特征向量。

    对于给定的 (细胞, 基因) 对，提取其 KNN 邻域内该基因的表达分布特征。
    特征向量由以下部分组成：

    ===== ===== ====================================================
    索引  维度  描述
    ===== ===== ====================================================
     0     1    邻域表达均值 (log1p 变换后的计数均值)
     1     1    邻域表达标准差 (log1p 变换)
     2-11  10   log1p 表达的分位数 [0.1, 0.2, ..., 1.0]
     12    1    距离加权表达均值 (Gaussian kernel)
     13    1    距离加权表达标准差
     14-23 10   距离加权表达分位数 [0.1, 0.2, ..., 1.0]
     24    1    细胞文库大小的 z-score [log(lib_size)]
     25    1    基因表达普及率 (表达该基因的细胞比例)
    ===== ===== ====================================================

    设计思路：
    - 非加权统计 (0-11): 捕获邻域内该基因的整体表达分布形状
    - 距离加权统计 (12-23): 赋予空间更近的邻居更高权重
      (Gaussian kernel, sigma 控制衰减速度)
    - 文库大小 (24): 校正不同细胞间测序深度差异的 confounder
    - 基因普及率 (25): 反映基因的普遍表达水平，辅助区分
      普遍低表达 vs 异质性表达

    Parameters
    ----------
    adata : AnnData
        预处理后的 AnnData 对象，需要包含:
        - adata.layers['dense_expr']: log1p 归一化后的稠密表达矩阵
        - adata.uns['neighbor_indices']: KNN 邻居索引 (n_cells, n_neighbors)
        - adata.uns['neighbor_distances']: KNN 邻居距离
        - adata.obs['library_size_logz']: 文库大小的 z-score
        - adata.var['expr_cell_pcnt']: 每个基因的表达细胞比例
    sigma : float, default=1.0
        距离加权的 Gaussian 核带宽。sigma 越大，远处邻居的权重衰减越慢。
    """
    def __init__(self, adata, sigma=1.0):
        # 读取预计算的 log1p 表达矩阵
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
        """提取批量的点级别特征。

        Parameters
        ----------
        batch_cells : ndarray, shape (N,)
            细胞索引数组。
        batch_genes : ndarray, shape (N,)
            基因索引数组。与 batch_cells 一一对应。

        Returns
        -------
        features : Tensor, shape (N, 26)
            特征矩阵，由 Numba 加速计算。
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

# -------------------- Numba 核心加速 --------------------

@njit(parallel=True)
def _extract_point_features_core(expr_matrix, neighbor_indices, neighbor_distances,
                                 batch_cells, batch_genes, sigma,
                                 library_size_logz, gene_expr_pcnt, quantiles):
    “””Numba 加速的 26 维特征提取核心函数。

    对每个样本 (c_idx, g_idx):
    1. 获取该细胞在目标基因上的 KNN 邻域表达向量
    2. 用 Gaussian 距离核计算权重
    3. 计算: 均值、标准差、分位数、加权均值、加权标准差、加权分位数
    4. 拼接文库大小 z-score 和基因普及率

    Parameters
    ----------
    expr_matrix : ndarray, shape (n_cells, n_genes)
        log1p 归一化表达矩阵。
    neighbor_indices : ndarray, shape (n_cells, n_neighbors)
        KNN 邻居索引。
    neighbor_distances : ndarray, shape (n_cells, n_neighbors)
        KNN 邻居距离。
    batch_cells : ndarray, shape (N,)
        当前批次的细胞索引。
    batch_genes : ndarray, shape (N,)
        当前批次的基因索引。
    sigma : float
        Gaussian 核带宽。
    library_size_logz : ndarray, shape (n_cells,)
        文库大小的 z-score。
    gene_expr_pcnt : ndarray, shape (n_genes,)
        每个基因的表达细胞比例。
    quantiles : ndarray, shape (10,)
        分位数断点 [0.1, ..., 1.0]。

    Returns
    -------
    features : ndarray, shape (N, 26)
        特征矩阵。
    “””
    n_samples = len(batch_cells)
    n_features = 26
    features = np.zeros((n_samples, n_features))

    sigma_sq = sigma ** 2

    for i in prange(n_samples):
        c_idx = batch_cells[i]
        g_idx = batch_genes[i]

        # 获取邻居索引和距离
        neighbors = neighbor_indices[c_idx]
        distances = neighbor_distances[c_idx]

        # 提取邻居在该基因上的表达值 (一维)
        sample_expr = expr_matrix[neighbors, g_idx]

        # Gaussian 距离权重
        weights = np.exp(-(distances ** 2) / (2 * sigma_sq))
        sum_w = np.sum(weights)
        if sum_w > 1e-10:
            weights /= sum_w
        else:
            weights = np.ones_like(weights) / len(weights)

        # expm1: 从 log1p 空间还原到归一化计数空间
        counts_sample = np.exp(sample_expr) - 1.0
        n_obs = len(counts_sample)

        # 均值 (计数空间, 再 log1p 变换)
        m_counts = np.sum(counts_sample) / n_obs

        # 标准差 (计数空间, 样本标准差 ddof=1)
        s_counts = 0.0
        if n_obs > 1:
            sq_diff_sum = np.sum((counts_sample - m_counts) ** 2)
            var_counts = sq_diff_sum / (n_obs - 1)
            s_counts = np.sqrt(max(var_counts, 0.0))

        # log1p 空间分位数
        sorted_expr = np.sort(sample_expr)
        q_vals = _get_quantiles(sorted_expr, quantiles)

        # 距离加权统计 (log1p 空间)
        w_avg = np.sum(sample_expr * weights)
        w_std = np.sqrt(np.sum(weights * (sample_expr - w_avg) ** 2))
        w_q_vals = _get_weighted_quantiles(sample_expr, weights, quantiles)

        # 拼接 26 维特征向量
        features[i, 0] = np.log1p(m_counts)          # 计数均值 (log1p)
        features[i, 1] = np.log1p(s_counts)           # 计数标准差 (log1p)
        features[i, 2:12] = q_vals                    # 10个分位数
        features[i, 12] = w_avg                       # 加权均值
        features[i, 13] = w_std                       # 加权标准差
        features[i, 14:24] = w_q_vals                 # 10个加权分位数
        features[i, 24] = library_size_logz[c_idx]   # 文库大小 z-score
        features[i, 25] = gene_expr_pcnt[g_idx]      # 基因普及率

    return features

@njit
def _get_quantiles(sorted_data, quantiles):
    """线性插值分位数计算 (Numba 加速)。

    给定已排序数据，计算指定分位点的值。使用线性插值处理
    分位点落在两个数据点之间的情形。

    Parameters
    ----------
    sorted_data : ndarray
        已排序的一维数组。
    quantiles : ndarray
        分位点数组 (值域 [0, 1])。

    Returns
    -------
    res : ndarray
        对应的分位数值。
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
    """加权分位数计算 (Numba 加速)。

    通过对权重累积分布进行插值来计算加权分位数。
    适用于 PointFeatureExtractor 中距离加权的分位数估计。

    Parameters
    ----------
    values : ndarray
        数据值。
    weights : ndarray
        对应的权重（需已归一化，和为1）。
    quantiles : ndarray
        分位点数组。

    Returns
    -------
    res : ndarray
        加权分位数值。
    """
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    cum_w /= cum_w[-1]
    return np.interp(quantiles, cum_w, v)