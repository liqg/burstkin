# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score
from anndata import AnnData
from scipy.sparse import spmatrix
from scipy.stats import nbinom
from scipy.stats import beta, poisson
from typing import Optional, Sequence, Union

def simulate_nb2(adata):
    """基于 NB2 (Negative Binomial 2-参数) 模型生成模拟计数。

    模拟逻辑:
        X ~ NB(r, p),  其中 r = burst frequency, p = 1/(1+burst size)

    Parameters
    ----------
    adata : AnnData
        包含爆发参数的 AnnData 对象。

    Returns
    -------
    sim_matrix : ndarray, shape (n_cells, n_genes)
        模拟的计数矩阵。
    """
    kon = adata.layers['kon']
    koff = adata.layers['koff']
    ksyn = adata.layers['ksyn']
    bfreq = (kon * koff) / (kon + koff)
    bsize = ksyn / koff
    p = 1.0 / (1.0 + bsize)
    sim_matrix = nbinom.rvs(bfreq, p)
    return sim_matrix


def simulate_bp3(adata, target_sum=1e4, use_real_libsize=True):
    r"""基于 BP3 (Beta-Poisson 3-参数) 模型生成模拟计数。

    模拟逻辑:
        z ~ Beta(kon, koff)
        X ~ Poisson(z · ksyn_eff)

    其中 ksyn_eff = ksyn · (library_size / target_sum) 为
    经真实文库大小校正的有效合成速率，使模拟的方差更接近真实数据。

    Parameters
    ----------
    adata : AnnData
        包含 BP3 预测爆发参数的 AnnData 对象。
    target_sum : float, default=1e4
        训练时使用的文库大小标准化目标值。
    use_real_libsize : bool, default=True
        是否使用真实文库大小缩放 ksyn。若为 False，
        则直接用训练好的 ksyn（标准化尺度）。

    Returns
    -------
    sim_matrix : ndarray, shape (n_cells, n_genes)
        模拟的计数矩阵。
    """
    kon = adata.layers['kon']
    koff = adata.layers['koff']
    ksyn = adata.layers['ksyn']

    if use_real_libsize and 'library_size' in adata.obs:
        lib_size = adata.obs['library_size'].values[:, None]  # (n_cells, 1)
        ksyn_eff = ksyn * (lib_size / target_sum)
    else:
        ksyn_eff = ksyn

    z = beta.rvs(kon, koff)
    lam = z * ksyn_eff
    sim_matrix = poisson.rvs(lam)
    return sim_matrix


