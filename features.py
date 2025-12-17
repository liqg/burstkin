import numpy as np
import torch
from .utils import _extract_features_core

def extract_graph_features_numba(adata, neighbor_indices, neighbor_distances, 
                                  gene_indices, cell_indices, sigma=1.0):
    """提取图特征（调用numba加速的核心函数）"""
    # 数据预处理
    expr_matrix = np.ascontiguousarray(adata.layers['dense_expr'][:, gene_indices])
    
    # 确保输入为Numpy数组
    cell_indices = np.asarray(cell_indices, dtype=np.int64)
    
    # 调用核心计算函数
    features, means_log1p_values = _extract_features_core(
        expr_matrix=expr_matrix,
        neighbor_indices=neighbor_indices,
        neighbor_distances=neighbor_distances,
        cell_indices=cell_indices,
        sigma=sigma
    )
    
    # 验证结果有效性
    assert np.isfinite(features).all()
    assert np.isfinite(means_log1p_values).all()
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    means_log1p_values = np.nan_to_num(means_log1p_values, nan=0.0, posinf=0.0, neginf=0.0)
    return features, means_log1p_values 