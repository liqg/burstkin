# -*- coding: utf-8 -*-
import os
import math
import gc
import numpy as np
import torch
import numba as nb
from joblib import Parallel, delayed

# -------------------- 1. 子进程任务函数 --------------------
def _predict_gene_chunk_task(adata_ref, gene_indices, model_cpu, model_name, batch_size, num_threads):
    """
    单个进程处理一组基因的预测
    """
    # 按照设定的逻辑显式限制 Numba 线程数
    nb.set_num_threads(num_threads)
    
    # 局部初始化提取器
    from .features import PointFeatureExtractor
    extractor = PointFeatureExtractor(adata_ref)
    
    n_cells = adata_ref.n_obs
    chunk_results = []

    with torch.no_grad():
        for g_idx in gene_indices:
            bfreq_g = np.zeros(n_cells, dtype=np.float32) - 1
            bsize_g = np.zeros(n_cells, dtype=np.float32) - 1
            ksyn_g = None
            pi_g = None
            if model_name == "BP3" or model_name == "ZBP3":
                ksyn_g = np.zeros(n_cells, dtype=np.float32) - 1
            if model_name == "ZBP3" or model_name == "ZNB2":
                pi_g = np.zeros(n_cells, dtype=np.float32) - 1

            # 分批处理细胞
            for start in range(0, n_cells, batch_size):
                end = min(start + batch_size, n_cells)
                curr_batch = np.arange(start, end)
                
                # 1. 提取特征 (此时 Numba 使用 num_threads 个核心)
                feat_t = extractor.extract(curr_batch, np.full(len(curr_batch), g_idx))
                
                # 2. 推理 (CPU)
                outputs = model_cpu(feat_t)
                
                x1 = outputs[0].numpy()
                x2 = outputs[1].numpy()
                
                if model_name == "BP3" or model_name == "ZBP3":
                    ksyn = outputs[2].numpy()
                    bfreq_g[start:end] = x1
                    bsize_g[start:end] = ksyn / x2
                    ksyn_g[start:end] = ksyn
                    if model_name == "ZBP3":
                        pi = outputs[3].numpy()
                        pi_g[start:end] = pi
                elif model_name == "NB2" or model_name == "ZNB2":
                    bfreq_g[start:end] = x1
                    bsize_g[start:end] = x2
                    if model_name == "ZNB2":
                        pi = outputs[2].numpy()
                        pi_g[start:end] = pi
                else:
                    raise ValueError(f"Unknown model_name: {model_name}")
            
            res = {"gene_idx": g_idx, "bfreq": bfreq_g, "bsize": bsize_g}
            if ksyn_g is not None:
                res["ksyn"] = ksyn_g
            if pi_g is not None:
                res["pi"] = pi_g
            chunk_results.append(res)
            
    return chunk_results

# -------------------- 2. 统一预测入口 --------------------
def predict(adata, model_obj, all_genes=None, n_jobs=None, batch_size=16384):
    """
    动态资源分配预测函数：
    threads_per_gene = ceil(n_cells / 1000)
    n_jobs = total_cores // threads_per_gene
    """
    # 1. 资源计算逻辑
    total_cores = os.cpu_count() or 1
    n_cells = adata.n_obs
    
    # 每 1000 个细胞分配一个 Numba 线程
    threads_per_gene = max(1, min(total_cores, math.ceil(n_cells / 1000)))
    
    # 剩余核心分给 n_jobs (基因并行)
    if n_jobs is None:
        n_jobs = max(1, total_cores // threads_per_gene)
    
    print(f"--- Parallel Strategy ---")
    print(f"Total Cells: {n_cells} | Total Cores: {total_cores}")
    print(f"Numba threads (per gene): {threads_per_gene}")
    print(f"Joblib workers (genes in parallel): {n_jobs}")
    print(f"Resource usage: {n_jobs * threads_per_gene} / {total_cores} cores")

    # 2. 准备基因
    if all_genes is None:
        all_genes = np.arange(adata.n_vars)
    else:
        all_genes = np.array(all_genes)

    # 3. 准备模型 (CPU 并行推理)
    model_cpu = model_obj.model.to("cpu")
    model_cpu.eval()

    # 4. 基因分块
    chunk_size = max(1, len(all_genes) // (n_jobs * 2))
    gene_chunks = [all_genes[i:i + chunk_size] for i in range(0, len(all_genes), chunk_size)]

    # 5. 执行并行任务
    results_nested = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_predict_gene_chunk_task)(
            adata, chunk, model_cpu, model_obj.name, batch_size, threads_per_gene
        ) for chunk in gene_chunks
    )

    # 6. 整合并保存结果
    flat_results = [item for sublist in results_nested for item in sublist]
    
    prefix = model_obj.name + "_"
    param_keys = ["bfreq", "bsize"]
    if "ksyn" in flat_results[0]:
        param_keys.append("ksyn")
    if "pi" in flat_results[0]:
        param_keys.append("pi")
        
    for key in param_keys:
        full_mat = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32) - 1
        for r in flat_results:
            full_mat[:, r["gene_idx"]] = r[key]
        adata.layers[prefix + key] = full_mat
    
    print(f"--- 预测完成 ---")
    return adata