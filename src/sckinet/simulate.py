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


def simulate_bp3(adata):
    r"""基于 BP3 (Beta-Poisson 3-参数) 模型生成模拟计数。

    模拟逻辑:
        z ~ Beta(kon, koff)
        X ~ Poisson(z · ksyn)

    即每个细胞的转录活性 (z) 服从 Beta 分布，在活性状态下
    转录本以速率 ksyn 通过 Poisson 过程产生。

    适用于验证 BP3 模型能否正确恢复生成参数 (kon, koff, ksyn)。

    Parameters
    ----------
    adata : AnnData
        包含 BP3 预测爆发参数的 AnnData 对象。

    Returns
    -------
    sim_matrix : ndarray, shape (n_cells, n_genes)
        模拟的计数矩阵。
    """
    kon = adata.layers['kon']
    koff = adata.layers['koff']
    ksyn = adata.layers['ksyn']

    z = beta.rvs(kon, koff)
    lam = z * ksyn
    sim_matrix = poisson.rvs(lam)
    return sim_matrix


