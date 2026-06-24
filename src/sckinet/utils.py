# -*- coding: utf-8 -*-
import numpy as np
import numba as nb
import random
import torch

# -------------------- 设备管理 --------------------
def get_device():
    """自动选择可用设备 (CUDA GPU 优先)。"""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def set_global_seed(seed):
    """全局随机种子设置（保证可复现性）。

    同时设置 random、numpy、PyTorch (CPU + CUDA) 的种子，
    并关闭 cuDNN 的自动优化（确保确定性的卷积计算）。

    注意: Numba 的 njit(parallel=True) 内部使用的随机数
    不受此函数控制。在并行 Numba 代码中应避免随机操作，
    或手动管理线程级别的随机状态。

    Parameters
    ----------
    seed : int
        随机种子。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _stratified_non_zero(data, n_strata, n_samples):
    """对非零数据进行分层抽样。

    将数据按大小排序后分成 n_strata 层，每层等比例采样。
    动态调整层数以确保每层都有足够的样本。

    Parameters
    ----------
    data : ndarray
        用于分层的数据值（如邻居均值）。
    n_strata : int
        目标层数（自动向下调整）。
    n_samples : int
        总采样数。

    Returns
    -------
    selected : ndarray
        采样索引。
    """
    sorted_idx = np.argsort(data)
    adjusted_strata = n_strata

    while adjusted_strata >= 1:
        try:
            chunks = np.array_split(sorted_idx, adjusted_strata)
            samples_per = n_samples // adjusted_strata
            if all(len(c) >= samples_per for c in chunks):
                break
            adjusted_strata -= 1
        except ValueError:
            adjusted_strata -= 1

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
    min_high_rate=0.05,
    cutoff=0.05,
) -> np.ndarray:
    """带截止值保证的细胞采样。

    确保采样结果中非零表达细胞的比例不低于 min_high_rate，
    避免训练时正负样本严重失衡。对非零部分使用分层抽样以
    覆盖不同表达水平的细胞。

    Parameters
    ----------
    data : ndarray
        每个细胞的筛选值（如 neighbor_means 中目标基因的表达）。
    n_strata : int
        非零部分的分层数。
    n_samples : int
        总采样数。
    min_high_rate : float, default=0.05
        非零细胞的最低比例。
    cutoff : float, default=0.05
        区分"零"和"非零"的阈值 (<= cutoff 视为零)。

    Returns
    -------
    selected : ndarray, shape (n_samples,)
        采样得到的细胞索引。
    """
    zero_mask = data <= cutoff
    zero_indices = np.where(zero_mask)[0]
    non_zero_indices = np.where(~zero_mask)[0]

    non_zero_rate = max(len(non_zero_indices) / len(data), min_high_rate)
    non_zero_samples = min(int(non_zero_rate * n_samples), len(non_zero_indices))
    non_zero_selected = _stratified_non_zero(data[non_zero_indices], n_strata, non_zero_samples)
    non_zero_selected = non_zero_indices[non_zero_selected]
    zero_selected = np.random.choice(
        zero_indices, n_samples - len(non_zero_selected), replace=False
    )
    combined = np.concatenate([non_zero_selected, zero_selected])
    np.random.shuffle(combined)
    return combined[:n_samples] 

