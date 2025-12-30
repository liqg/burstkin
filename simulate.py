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

import numpy as np
from scipy.stats import beta, poisson, bernoulli

def simulate_zbp3(adata, layer_prefix="ZBP3_"):
    """
    基于 ZBP3 预测的 kon, bsize, ksyn, pi 生成模拟计数矩阵。
    逻辑：
    1. 门控开关：s ~ Bernoulli(pi)，如果 s=1，则计数固定为 0
    2. 动力学采样：如果 s=0，则 x ~ Poisson(Beta(kon, koff) * ksyn)
    """
    # 1. 提取参数
    # 确保这些 layer 在 adata 中已存在
    kon = adata.layers[f'{layer_prefix}bfreq']
    bsize = adata.layers[f'{layer_prefix}bsize']
    ksyn = adata.layers[f'{layer_prefix}ksyn']
    pi = adata.layers[f'{layer_prefix}pi']
    
    # 计算 koff
    # 使用 eps 防止除以 0
    koff = ksyn / (bsize + 1e-8)
    
    # 2. 生成“完全关闭”的掩码 (Gate Mask)
    # pi 是基因完全关闭的概率。如果 bernoulli 采样为 1，则代表该基因被“封杀”为 0
    # 注意：bernoulli.rvs(pi) 中 1 的概率是 pi
    is_silenced = bernoulli.rvs(pi)
    
    # 3. 执行 Beta-Poisson 动力学采样
    # 从 Beta 分布采样激活比例 z
    z = beta.rvs(kon, koff)
    
    # 计算 Poisson 均值
    lam = z * ksyn
    
    # 从 Poisson 分布采样计数
    bp_counts = poisson.rvs(lam)
    
    # 4. 结合门控逻辑
    # 如果 is_silenced == 1，结果为 0；如果 is_silenced == 0，保留 BP 采样结果
    sim_matrix = (1 - is_silenced) * bp_counts
    
    return sim_matrix.astype(np.float32)