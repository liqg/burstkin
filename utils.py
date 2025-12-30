# -*- coding: utf-8 -*-
import numpy as np
import numba as nb
import random
import torch

# -------------------- 设备管理 --------------------
def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def set_global_seed(seed):
    # 核心设置函数
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 确保 Numba/多线程环境的随机性也受控
    # 虽然 Numba 依赖 np.random，但在复杂的并行环境下，
    # 最佳做法是避免在 njit/prange 循环内使用任何随机操作，
    # 或者确保每个线程/核心有唯一的种子状态，但这超出了基础 seed 设置的范围。
    # 鉴于您的特征提取 (extract_graph_features_numba) 通常是纯计算，
    # 且 cutoff_sampling 依赖 np.random，全局设置已足够。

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

