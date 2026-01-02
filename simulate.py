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

def simulate_nb2(adata, layer_prefix="NB2_"):
    """
    基于 NB2 预测的 bfreq 和 bsize 生成模拟计数矩阵。
    """
    bfreq = adata.layers[f'{layer_prefix}bfreq']
    bsize = adata.layers[f'{layer_prefix}bsize']
    p = 1.0 / (1.0 + bsize)
    
    # 模拟采样
    sim_matrix = nbinom.rvs(bfreq, p)
    
    return sim_matrix


def simulate_bp3(adata, layer_prefix="BP3_"):
    """
    基于 BP3 预测的 kon, koff, ksyn 生成模拟计数矩阵。
    逻辑：x ~ Poisson(Beta(kon, koff) * ksyn)
    """
    # 1. 提取参数 (形状均为 Cells x Genes)
    kon = adata.layers[f'{layer_prefix}bfreq']
    bsize = adata.layers[f'{layer_prefix}bsize']
    ksyn = adata.layers[f'{layer_prefix}ksyn']
    koff = ksyn/bsize
    
    # 2. 从 Beta 分布中采样转录激活的时间比例 (z)
    # z 的形状与 kon/koff 一致
    z = beta.rvs(kon, koff)
    
    # 3. 计算 Poisson 均值 (lambda = z * ksyn)
    lam = z * ksyn
    
    # 4. 从 Poisson 分布中采样最终计数
    sim_matrix = poisson.rvs(lam)
    
    return sim_matrix


