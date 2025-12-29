# -*- coding: utf-8 -*-
import numpy as np
import numba as nb
import torch

# -------------------- 设备管理 --------------------
def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

# -------------------- 抽样函数 --------------------
def weights_sampling(data, n_samples, epsilon=0.05):
    assert len(data) >= n_samples
    return np.random.choice(np.arange(len(data)), size=n_samples, replace=False, p = (data + epsilon) / np.sum(data+epsilon)) 

def _stratified_non_zero(
    data, 
    n_strata, 
    n_samples
):
    """非零数据分层抽样核心逻辑"""
    sorted_idx = np.argsort(data)
    adjusted_strata = n_strata
    
    # 动态调整层数
    while adjusted_strata >= 1:
        try:
            chunks = np.array_split(sorted_idx, adjusted_strata)
            samples_per = n_samples // adjusted_strata
            if all(len(c) >= samples_per for c in chunks):
                break
            adjusted_strata -= 1
        except ValueError:
            adjusted_strata -= 1
    
    # 分层抽样
    selected = []
    samples_per = n_samples // adjusted_strata
    remainder = n_samples % adjusted_strata
    
    for i, chunk in enumerate(np.array_split(sorted_idx, adjusted_strata)):
        take = samples_per + 1 if i < remainder else samples_per
        selected.extend(np.random.choice(chunk, take, replace=False))
    
    return np.array(selected, dtype=int)

def cutoff_sampling(
    data: np.ndarray, 
    n_strata: int, 
    n_samples: int, 
    min_high_rate = 0.05,
    cutoff = 0.05
) -> np.ndarray:
    """保证大于cutoff的比例不低于min_high_rate，除非数量不够"""
    # 分离零值与非零值索引
    zero_mask = data <= cutoff
    zero_indices = np.where(zero_mask)[0]
    non_zero_indices = np.where(~zero_mask)[0]

    non_zero_rate = max(len(non_zero_indices)/len(data), min_high_rate)
    non_zero_samples = min(int(non_zero_rate * n_samples), len(non_zero_indices))
    non_zero_selected = _stratified_non_zero(
        data[non_zero_indices], 
        n_strata, 
        non_zero_samples
    )
    non_zero_selected = non_zero_indices[non_zero_selected]
    zero_selected = np.random.choice(zero_indices, n_samples - len(non_zero_selected), replace=False)
    # 合并结果
    combined = np.concatenate([non_zero_selected, zero_selected])
    np.random.shuffle(combined)
    return combined[:n_samples] 

# -------------------- Numba加速函数 --------------------
@nb.njit
def weighted_quantile_numba(values, weights, quantiles):
    """手动实现的加权分位数计算"""
    sorted_idx = np.argsort(values)
    sorted_values = values[sorted_idx]
    sorted_weights = weights[sorted_idx]
    
    cum_weights = np.cumsum(sorted_weights)
    if cum_weights[-1] == 0:
        return np.full_like(quantiles, np.nan)
    cum_weights /= cum_weights[-1]
    
    return np.interp(quantiles, cum_weights, sorted_values)

@nb.njit
def compute_weighted_quantiles(neighbor_expr, weights, quantiles):
    """并行计算所有基因的加权分位数"""
    n_genes = neighbor_expr.shape[1]
    n_quantiles = len(quantiles)
    result = np.zeros((n_quantiles, n_genes))
    
    for g in nb.prange(n_genes):
        result[:, g] = weighted_quantile_numba(neighbor_expr[:, g], weights, quantiles)
    
    return result

@nb.njit
def calculate_gaussian_weights(distances, sigma_sq):
    """优化的高斯权重计算"""
    weights = np.exp(-(distances**2) / (2 * sigma_sq))
    sum_weights = np.sum(weights)
    
    if sum_weights > 1e-10:
        weights /= sum_weights
    else:  # 处理极端情况
        weights = np.ones_like(weights) / len(weights)
    
    return weights

@nb.njit
def manual_column_stats(arr_2d):
    """手动实现的列统计量计算"""
    n_rows, n_cols = arr_2d.shape
    means_log1p = np.empty(n_cols, dtype=arr_2d.dtype)
    stds = np.empty(n_cols, dtype=arr_2d.dtype)
    
    for col in nb.prange(n_cols):
        col_sum = 0.0
        col_sum2 = 0.0
        col_exp_sum = 0.0
        for row in range(n_rows):
            val = np.exp(arr_2d[row, col])-1 #restore count level
            col_sum += val
            col_sum2 += val * val  # 累加平方和
        
        # means_log1p
        means_log1p[col] = np.log1p(col_sum / n_rows)
        
        # 计算标准差（使用平方和公式避免二次遍历）
        if n_rows > 1:
            var = (col_sum2 / n_rows) - ((col_sum/n_rows) **2)  # 方差公式优化
            var = var * n_rows / (n_rows - 1)  # 样本方差校正
            stds[col] = np.log1p(np.sqrt(var))
        else:
            stds[col] = 0.0
    
    return means_log1p, stds

@nb.njit
def manual_column_quantiles(arr_2d, quantiles):
    """手动实现的列分位数计算"""
    n_quantiles = len(quantiles)
    n_cols = arr_2d.shape[1]
    result = np.empty((n_quantiles, n_cols))
    
    for col in nb.prange(n_cols):
        sorted_col = np.sort(arr_2d[:, col])
        n = len(sorted_col)
        indices = quantiles * (n - 1)
        
        for q_idx in range(n_quantiles):
            idx = indices[q_idx]
            if idx <= 0:
                result[q_idx, col] = sorted_col[0]
            elif idx >= n-1:
                result[q_idx, col] = sorted_col[-1]
            else:
                lower = int(np.floor(idx))
                upper = lower + 1
                weight = idx - lower
                result[q_idx, col] = (1 - weight) * sorted_col[lower] + weight * sorted_col[upper]
    
    return result

@nb.njit(parallel=True)
def _extract_features_core(expr_matrix, neighbor_indices, neighbor_distances,
                           cell_indices, sigma, library_size_logz, expr_cell_pcnt):
    """
    Numba 核心加速函数
    features 列索引说明:
    0-1: mean, std | 2-11: quantiles | 12-13: weighted_mean, weighted_std | 14-23: weighted_quantiles
    24: library_size_logz | 25: expr_cell_pcnt
    """
    n_genes = expr_matrix.shape[1]
    n_cells = len(cell_indices)
    features = np.zeros((n_cells * n_genes, 26))
    means_log1p_values = np.zeros(n_cells * n_genes)
    
    sigma_sq = sigma ** 2
    quantiles = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    
    for cell_idx in nb.prange(n_cells):
        i_cell = cell_indices[cell_idx]
        neighbors = neighbor_indices[i_cell]
        distances = neighbor_distances[i_cell]
        
        # 获取邻居表达数据
        neighbor_expr = expr_matrix[neighbors]
        weights = calculate_gaussian_weights(distances, sigma_sq)
        sum_w = np.sum(weights)
        
        # 1. 基础统计量 (0-11)
        means_log1p, stds_log1p = manual_column_stats(neighbor_expr)
        quantile_values = manual_column_quantiles(neighbor_expr, quantiles)
        
        # 2. 加权统计量 (12-23)
        weighted_avg = np.empty(n_genes)
        weighted_std = np.empty(n_genes)
        for g in range(n_genes):
            avg = np.sum(neighbor_expr[:, g] * weights) / sum_w
            weighted_avg[g] = avg
            weighted_std[g] = np.sqrt(np.sum(weights * (neighbor_expr[:, g] - avg)**2) / sum_w)
        
        weighted_quantiles = compute_weighted_quantiles(neighbor_expr, weights, quantiles)
        
        # 3. 填充结果
        start = cell_idx * n_genes
        end = start + n_genes
        
        features[start:end, 0] = means_log1p
        features[start:end, 1] = stds_log1p
        features[start:end, 2:12] = quantile_values.T
        features[start:end, 12] = weighted_avg
        features[start:end, 13] = weighted_std
        features[start:end, 14:24] = weighted_quantiles.T
        
        # --- 核心特征注入 ---
        features[start:end, 24] = library_size_logz[i_cell]  # 当前细胞库大小 (广播到所有基因)
        features[start:end, 25] = expr_cell_pcnt            # 当前选定基因组的表达普及率
        
        means_log1p_values[start:end] = means_log1p + 1e-6
    
    return features, means_log1p_values