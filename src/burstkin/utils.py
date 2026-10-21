# -*- coding: utf-8 -*-
import numpy as np
import numba as nb
import random
import torch

# -------------------- Device management --------------------
def get_device():
    """Automatically select an available device (CUDA GPU preferred)."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def set_global_seed(seed):
    """Set the global random seed (to ensure reproducibility).

    Sets the random, numpy and PyTorch (CPU + CUDA) seeds, and disables
    cuDNN auto-tuning (to ensure deterministic convolution computation).

    Note: the random numbers used internally by Numba's njit(parallel=True)
    are not controlled by this function. Avoid random operations in parallel
    Numba code, or manage thread-level random state manually.

    Parameters
    ----------
    seed : int
        Random seed.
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
    """Stratified sampling of non-zero data.

    The data is sorted by magnitude and split into n_strata strata, with each
    stratum sampled proportionally. The number of strata is adjusted dynamically
    to ensure each stratum has enough samples.

    Parameters
    ----------
    data : ndarray
        Data values used for stratification (e.g. neighbor means).
    n_strata : int
        Target number of strata (adjusted downward automatically).
    n_samples : int
        Total number of samples.

    Returns
    -------
    selected : ndarray
        Sampled indices.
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
    """Cell sampling with a cutoff guarantee.

    Ensures that the fraction of non-zero-expression cells in the sampled result
    is not below min_high_rate, avoiding a severe positive/negative sample
    imbalance during training. Stratified sampling is applied to the non-zero
    part to cover cells at different expression levels.

    Parameters
    ----------
    data : ndarray
        Per-cell selection values (e.g. the target gene's expression in neighbor_means).
    n_strata : int
        Number of strata for the non-zero part.
    n_samples : int
        Total number of samples.
    min_high_rate : float, default=0.05
        Minimum fraction of non-zero cells.
    cutoff : float, default=0.05
        Threshold separating "zero" from "non-zero" (values <= cutoff are treated as zero).

    Returns
    -------
    selected : ndarray, shape (n_samples,)
        Sampled cell indices.
    """
    zero_mask = data <= cutoff
    zero_indices = np.where(zero_mask)[0]
    non_zero_indices = np.where(~zero_mask)[0]

    non_zero_rate = max(len(non_zero_indices) / len(data), min_high_rate)
    non_zero_samples = min(int(non_zero_rate * n_samples), len(non_zero_indices))
    non_zero_selected = _stratified_non_zero(data[non_zero_indices], n_strata, non_zero_samples)
    non_zero_selected = non_zero_indices[non_zero_selected]
    shortfall = n_samples - len(non_zero_selected)
    if shortfall > 0:
        # Pool = zero cells (or non-zero cells if none); allow replacement sampling
        # when the pool is too small (training only needs an approximation), to avoid
        # crashes from empty arrays / sample count exceeding the pool size
        # (edge case: degenerate distribution of a gene's neighbor_means).
        pool = zero_indices if len(zero_indices) > 0 else non_zero_indices
        if len(pool) >= shortfall:
            zero_selected = np.random.choice(pool, shortfall, replace=False)
        else:
            zero_selected = np.random.choice(pool, shortfall, replace=True)
    else:
        zero_selected = np.array([], dtype=int)
    combined = np.concatenate([non_zero_selected, zero_selected])
    np.random.shuffle(combined)
    return combined[:n_samples] 

