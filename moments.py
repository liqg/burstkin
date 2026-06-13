import numpy as np
import pandas as pd
from scipy.sparse import issparse

def compute_knn_mom(adata, layer='scale_counts', mode='NB'):
    r"""基于 KNN 邻域的局部矩估计 (Local Method of Moments)。

    对每个细胞，基于其 KNN 邻居计算爆发参数的矩估计。
    用于与神经网络预测结果进行对比验证。

    两种模式:

    **NB (2-参数, Negative Binomial):**
        假设 X ~ NB(f, s), 其中 f = burst frequency, s = burst size:
            f = μ / s,   s = (σ² - μ) / μ

    **BP (3-参数, Beta-Poisson / Peccoud):**
        使用前三阶阶乘矩 (r₁, r₂, r₃) 估计爆发参数:
            r₁ = E[X]
            r₂ = E[X(X-1)] / E[X]
            r₃ = E[X(X-1)(X-2)] / E[X(X-1)]

        Peccoud 估计量:
            f = 2r₁(r₃ - r₂) / (r₁r₂ - 2r₁r₃ + r₂r₃)         [频率]
            μ = 2(r₃-r₂)(r₁-r₃)(r₂-r₁) / ((r₁r₂-2r₁r₃+r₂r₃)(r₁-2r₂+r₃))   [off-rate]
            v = (2r₁r₃ - r₁r₂ - r₂r₃) / (r₁ - 2r₂ + r₃)        [synthesis rate]
            s = v / μ                                             [burst size]

    Parameters
    ----------
    adata : AnnData
        预处理后的 AnnData 对象（需要 neighbor_indices）。
    layer : str, default='scale_counts'
        使用的表达矩阵层。
    mode : str, default='NB'
        估计模式: 'NB' (2-参数) 或 'BP' (3-参数)。

    Returns
    -------
    res : dict
        包含:
        - 'gene': 基因名称列表
        - 'bfreq': (n_genes, n_cells) 爆发频率
        - 'bsize': (n_genes, n_cells) 爆发大小
        - 'ksyn': (n_genes, n_cells) 合成速率 (仅 BP 模式)
    """
    # 1. 提取数据
    # counts 形状为 (n_cells, n_genes)
    counts = adata.layers[layer]
    if hasattr(counts, 'toarray'):
        counts = counts.toarray()
        
    knn_indices = adata.uns['neighbor_indices']
    n_cells, n_genes = counts.shape
    
    # 初始化结果数组 (n_genes, n_cells)
    f_arr = np.full((n_genes, n_cells), np.nan)
    s_arr = np.full((n_genes, n_cells), np.nan)
    mu_arr = np.full((n_genes, n_cells), np.nan)
    v_arr = np.full((n_genes, n_cells), np.nan)

    print(f"Calculating {mode} MoM on KNN neighborhoods...")
    
    # 2. 遍历每个细胞计算局部矩 (模仿特征提取)
    for i in range(n_cells):
        # 获取当前细胞及其邻居的表达值 (n_neighbors, n_genes)
        neighbor_idx = knn_indices[i]
        local_data = counts[neighbor_idx, :].T  # 转置为 (n_genes, n_neighbors)
        
        # 计算前三阶阶乘矩
        m1 = np.mean(local_data, axis=1)
        
        if mode == 'NB':
            # 2参数逻辑：s = (var-mu)/mu
            var = np.var(local_data, axis=1)
            mask = var > m1
            s = np.where(mask, (var - m1) / (m1 + 1e-9), np.nan)
            f = np.where(mask, m1 / (s + 1e-9), np.nan)
            
            f_arr[:, i] = f
            s_arr[:, i] = s
            
        elif mode == 'BP':
            # Peccoud 3参数逻辑
            e2 = np.mean(local_data * (local_data - 1), axis=1)
            e3 = np.mean(local_data * (local_data - 1) * (local_data - 2), axis=1)
            
            r1 = m1
            r2 = e2 / (m1 + 1e-9)
            r3 = e3 / (e2 + 1e-9)
            
            # Peccoud 估计公式解析实现
            denom1 = (r1*r2 - 2*r1*r3 + r2*r3)
            denom2 = (r1 - 2*r2 + r3)
            
            # 频率 lambda (f)
            f = (2*r1*(r3-r2)) / (denom1 + 1e-9)
            # 关闭速率 mu
            mu = (2*(r3-r2)*(r1-r3)*(r2-r1)) / (denom1 * denom2 + 1e-9)
            # 合成速率 v
            v = (2*r1*r3 - r1*r2 - r2*r3) / (denom2 + 1e-9)
            
            s = v / (mu + 1e-9)
            
            # 物理约束：频率和大小必须为正
            valid = (f > 0) & (s > 0)
            f_arr[:, i] = np.where(valid, f, np.nan)
            s_arr[:, i] = np.where(valid, s, np.nan)
            v_arr[:, i] = np.where(valid, v, np.nan)
            mu_arr[:, i] = np.where(valid, mu, np.nan)

    # 3. 返回结果字典
    res = {
        'gene': adata.var_names.values,
        'bfreq': f_arr, 
        'bsize': s_arr
    }
    if mode == 'BP':
        res['ksyn'] = v_arr
        
    return res


def compute_global_mom(adata, layer='scale_counts', mode='NB'):
    r"""计算全群细胞的全局矩估计 (Global Method of Moments)。

    与 compute_knn_mom 不同，此函数使用所有细胞的表达数据
    计算每个基因的全局矩（不依赖 KNN 邻域）。

    数学形式和 mode 选项与 compute_knn_mom 相同。

    Parameters
    ----------
    adata : AnnData
        预处理后的 AnnData 对象。
    layer : str, default='scale_counts'
        使用的表达矩阵层。若不存在，回退到 adata.X。
    mode : str, default='NB'
        估计模式: 'NB' (2-参数) 或 'BP' (3-参数)。

    Returns
    -------
    res : dict
        包含:
        - 'gene': 基因名称列表
        - 'bfreq': (n_genes,) 每个基因的全局爆发频率
        - 'bsize': (n_genes,) 每个基因的全局爆发大小
        - 'ksyn': (n_genes,) 全局合成速率 (仅 BP 模式)
    """
    # 1. 提取数据 (n_cells, n_genes)
    if layer in adata.layers:
        counts = adata.layers[layer]
    else:
        counts = adata.X
        
    n_cells, n_genes = counts.shape
    eps = 1e-9

    # 为了计算效率，针对稀疏矩阵和稠密矩阵分别处理均值计算
    if issparse(counts):
        def get_mean(x): return np.array(x.mean(axis=0)).flatten()
        m1 = get_mean(counts)
        # 计算 E[X*(X-1)] 和 E[X*(X-1)*(X-2)]
        e2 = get_mean(counts.power(2)) - m1
        # e3 展开: X(X-1)(X-2) = X^3 - 3X^2 + 2X
        e3 = get_mean(counts.power(3)) - 3 * get_mean(counts.power(2)) + 2 * m1
        var = get_mean(counts.power(2)) - m1**2
    else:
        m1 = np.mean(counts, axis=0)
        e2 = np.mean(counts * (counts - 1), axis=0)
        e3 = np.mean(counts * (counts - 1) * (counts - 2), axis=0)
        var = np.var(counts, axis=0)

    # 初始化结果
    f_vec = np.full(n_genes, np.nan)
    s_vec = np.full(n_genes, np.nan)
    mu_vec = np.full(n_genes, np.nan)

    print(f"Calculating global {mode} MoM for {n_genes} genes...")

    # 2. 计算逻辑
    if mode == 'NB':
        # 2参数逻辑：s = (var-mu)/mu
        mask = var > m1
        s = np.where(mask, (var - m1) / (m1 + eps), np.nan)
        f = np.where(mask, m1 / (s + eps), np.nan)
        
        f_vec = f
        s_vec = s

    elif mode == 'BP':
        # Peccoud 3参数逻辑 (基于阶乘矩)
        r1 = m1
        r2 = e2 / (m1 + eps)
        r3 = e3 / (e2 + eps)
        
        denom1 = (r1 * r2 - 2 * r1 * r3 + r2 * r3)
        denom2 = (r1 - 2 * r2 + r3)
        
        # 频率 lambda (f)
        f = (2 * r1 * (r3 - r2)) / (denom1 + eps)
        # 关闭速率 mu
        mu = (2 * (r3 - r2) * (r1 - r3) * (r2 - r1)) / (denom1 * denom2 + eps)
        # 合成速率 v
        v = (2 * r1 * r3 - r1 * r2 - r2 * r3) / (denom2 + eps)
        # 爆发大小 s = v / mu
        s = v / (mu + eps)
        
        # 物理约束：频率和大小必须为正且有效
        valid = (f > 0) & (s > 0) & (mu > 0)
        f_vec = np.where(valid, f, np.nan)
        s_vec = np.where(valid, s, np.nan)
        v_vec = np.where(valid, v, np.nan)

    # 3. 整理返回
    res = {
        'gene': adata.var_names.values,
        'bfreq': f_vec, 
        'bsize': s_vec
    }
    if mode == 'BP':
        res['ksyn'] = v_vec
        
    return res