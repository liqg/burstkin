# -*- coding: utf-8 -*-
import numpy as np
import torch
from .utils import _extract_features_core

def extract_graph_features_numba(adata, neighbor_indices, neighbor_distances, 
                                gene_indices, cell_indices, sigma=1.0):
    """
    包装函数：负责数据准备、对齐和 Numba 调用
    """
    # 1. 提取表达矩阵并确保内存连续
    # 仅选择 gene_indices 指定的基因
    expr_matrix = np.ascontiguousarray(adata.layers['dense_expr'][:, gene_indices])
    
    lib_size_logz = adata.obs['library_size_logz'].values.astype(np.float64)
    
    # 基因级特征：Expr Cell Percent
    # 必须根据 gene_indices 进行切片，以匹配 expr_matrix 的列
    gene_pcnt = adata.var['expr_cell_pcnt'].values[gene_indices].astype(np.float64)
    
    # 3. 格式转换
    cell_indices = np.asarray(cell_indices, dtype=np.int64)
    neighbor_indices = np.asarray(neighbor_indices, dtype=np.int64)
    neighbor_distances = np.asarray(neighbor_distances, dtype=np.float64)
    
    # 4. 执行核心计算
    features, means_log1p_values = _extract_features_core(
        expr_matrix=expr_matrix,
        neighbor_indices=neighbor_indices,
        neighbor_distances=neighbor_distances,
        cell_indices=cell_indices,
        sigma=sigma,
        library_size_logz=lib_size_logz,
        expr_cell_pcnt=gene_pcnt
    )
    
    # 5. 安全性检查与 NaN 处理
    if not np.isfinite(features).all():
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    if not np.isfinite(means_log1p_values).all():
        means_log1p_values = np.nan_to_num(means_log1p_values, nan=0.0, posinf=0.0, neginf=0.0)
        
    return features, means_log1p_values
