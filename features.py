# -*- coding: utf-8 -*-
import numpy as np
import torch
from numba import njit, prange

class PointFeatureExtractor:
    def __init__(self, adata, sigma=1.0):
        # 1. 准备核心数据
        self.expr_matrix = adata.layers['dense_expr'] # 假设已预计算 log1p
        if hasattr(self.expr_matrix, "toarray"):
            self.expr_matrix = self.expr_matrix.toarray()
            
        self.neighbor_indices = adata.uns['neighbor_indices']
        self.neighbor_distances = adata.uns['neighbor_distances']
        self.library_size_logz = adata.obs['library_size_logz'].values
        #self.gene_expr_pcnt = np.array((adata.X > 0).mean(axis=0)).flatten()
        self.gene_expr_pcnt = adata.var['expr_cell_pcnt'].values
        
        self.sigma = sigma
        self.quantiles = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    def extract(self, batch_cells, batch_genes):
        """
        输入采样器返回的 batch_cells (N,) 
        返回特征矩阵 (N, 26)
        """
        # 调用 Numba 核心函数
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
    n_samples = len(batch_cells)
    n_features = 26
    features = np.zeros((n_samples, n_features))
    
    sigma_sq = sigma ** 2
    
    for i in prange(n_samples):
        c_idx = batch_cells[i]
        g_idx = batch_genes[i]
        
        # 1. 获取该点的邻居索引和距离
        neighbors = neighbor_indices[c_idx]
        distances = neighbor_distances[c_idx]
        
        # 2. 提取邻居在“目标基因”上的表达值 (一维向量)
        # 这是点采样最省时间的地方：不再提取整个基因组
        sample_expr = expr_matrix[neighbors, g_idx]
        
        # 3. 计算权重
        weights = np.exp(-(distances**2) / (2 * sigma_sq))
        sum_w = np.sum(weights)
        if sum_w > 1e-10:
            weights /= sum_w
        else:
            weights = np.ones_like(weights) / len(weights)

        # 必须先 exp(x) - 1 还原到原始计数空间
        counts_sample = np.exp(sample_expr) - 1.0
        n_obs = len(counts_sample)
        
        # 计算原始计数的均值
        m_counts = np.sum(counts_sample) / n_obs
        
        # 计算原始计数的样本标准差 (ddof=1)
        s_counts = 0.0
        if n_obs > 1:
            # 严格使用 V1 的样本方差校正公式: n/(n-1) * (mean_sq - sq_mean)
            # 或者直接计算无偏估计
            sq_diff_sum = np.sum((counts_sample - m_counts)**2)
            var_counts = sq_diff_sum / (n_obs - 1)
            s_counts = np.sqrt(max(var_counts, 0.0))

        # 分位数
        sorted_expr = np.sort(sample_expr)
        q_vals = _get_quantiles(sorted_expr, quantiles)
        
        # 加权统计
        w_avg = np.sum(sample_expr * weights)
        w_std = np.sqrt(np.sum(weights * (sample_expr - w_avg)**2))
        w_q_vals = _get_weighted_quantiles(sample_expr, weights, quantiles)

        # 5. 填充特征 (26维)
        features[i, 0] = np.log1p(m_counts) # mean
        features[i, 1] = np.log1p(s_counts)                       # std
        features[i, 2:12] = q_vals                 # quantiles (10)
        features[i, 12] = w_avg                    # weighted_mean
        features[i, 13] = w_std                    # weighted_std
        features[i, 14:24] = w_q_vals              # weighted_quantiles (10)
        features[i, 24] = library_size_logz[c_idx] # 细胞库大小
        features[i, 25] = gene_expr_pcnt[g_idx]    # 基因普及率

    return features

@njit
def _get_quantiles(sorted_data, quantiles):
    n = len(sorted_data)
    res = np.empty(len(quantiles))
    for i, q in enumerate(quantiles):
        idx = q * (n - 1)
        low = int(np.floor(idx))
        high = int(np.ceil(idx))
        weight = idx - low
        res[i] = (1-weight) * sorted_data[low] + weight * sorted_data[high]
    return res

@njit
def _get_weighted_quantiles(values, weights, quantiles):
    # 加权分位数逻辑
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    cum_w /= cum_w[-1]
    return np.interp(quantiles, cum_w, v)