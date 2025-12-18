# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from joblib import Parallel, delayed
from .features import extract_graph_features_numba
from .data import save_results

# -------------------- 2. CPU 核心预测引擎 (多进程并行) --------------------
def _predict_single_gene_cpu(adata, gene_idx, model, model_name, sigma, batch_size):
    """针对 CPU 优化的单基因计算：常规分批循环"""
    n_cells = adata.n_obs
    bfreq_all = np.zeros(n_cells, dtype=np.float32)
    bsize_all = np.zeros(n_cells, dtype=np.float32)
    
    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']

    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_cells = np.arange(start, end)
        
        features, mean_log1p = extract_graph_features_numba(
            adata, neighbor_indices, neighbor_distances,
            gene_indices=[gene_idx], cell_indices=batch_cells, sigma=sigma
        )
        
        feat_t = torch.FloatTensor(features)
        with torch.no_grad():
            outputs = model(feat_t)
            x1, x2 = outputs[0].numpy(), outputs[1].numpy()
            
            if model_name == "BP2":
                ksyn = np.expm1(mean_log1p) * (x1 + x2) / x1
                bfreq, bsize = x1, ksyn / x2
            elif model_name == "BP3":
                bfreq, bsize = x1, outputs[2].numpy() / x2
            else:
                bfreq, bsize = x1, x2
                
        bfreq_all[start:end] = bfreq
        bsize_all[start:end] = bsize
        
    return bfreq_all, bsize_all

# -------------------- 3. 统一调度入口 --------------------
def predict(adata, model_obj, all_genes=None, n_jobs=4, batch_size=16384, sigma=1.0):
    """
    高性能预测主函数
    :param model_obj: 包含 model 属性和 name 属性的对象
    :param n_jobs: 仅在 CPU 模式下使用的进程数
    :param batch_size: 显存/内存分块大小
    """
    
    if all_genes is None:
        all_genes = range(adata.n_vars)
        
    model = model_obj.model.to("cpu")
    model.eval()
    
    results = []

    bs = batch_size if batch_size else 16384
    print(f"Running CPU parallel mode (n_jobs: {n_jobs}, Batch Size: {bs})...")
    
    # 将模型转为 CPU 并移除梯度
    model = model.cpu()
    
    def cpu_task(g_idx):
        try:
            bfreq, bsize = _predict_single_gene_cpu(
                adata, g_idx, model, model_obj.name, sigma, bs
            )
            return {"gene_idx": g_idx, "failed": False, "bfreq": bfreq, "bsize": bsize}
        except:
            return {"gene_idx": g_idx, "failed": True}

    results = Parallel(n_jobs=n_jobs)(delayed(cpu_task)(g) for g in all_genes)

    # 保存并返回结果
    adata = save_results(adata, results, model_obj.name + "_")
    return adata