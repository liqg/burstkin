# -*- coding: utf-8 -*-
import os
import math
import numba as nb
import numpy as np
import torch
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from joblib import Parallel, delayed
from .features import extract_graph_features_numba


# -------------------- 2. CPU 核心预测引擎 (多进程并行) --------------------
def _predict_single_gene_cpu(adata, gene_idx, model, model_name, batch_size):
    """针对 CPU 优化的单基因计算：常规分批循环"""
    n_cells = adata.n_obs
    bfreq_all = np.zeros(n_cells, dtype=np.float32)
    bsize_all = np.zeros(n_cells, dtype=np.float32)
    ksyn_all = np.zeros(n_cells, dtype=np.float32)
    
    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']

    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_cells = np.arange(start, end)
        
        features, mean_log1p = extract_graph_features_numba(
            adata, neighbor_indices, neighbor_distances,
            gene_indices=[gene_idx], cell_indices=batch_cells
        )
        
        feat_t = torch.FloatTensor(features)
        with torch.no_grad():
            outputs = model(feat_t)
            x1, x2 = outputs[0].numpy(), outputs[1].numpy()
            if outputs[2] is None:
                # 输出跟x1一样的长度的-1向量
                ksyn = np.ones_like(x1) * -1
            else:
                ksyn = outputs[2].numpy()
            
            if model_name == "BP2":
                ksyn = np.expm1(mean_log1p) * (x1 + x2) / x1
                bfreq, bsize = x1, ksyn / x2
            elif model_name == "BP3":
                bfreq, bsize = x1, ksyn / x2
            else:
                bfreq, bsize = x1, x2
                
            bfreq_all[start:end] = bfreq
            bsize_all[start:end] = bsize
            ksyn_all[start:end] = ksyn
        
    return bfreq_all, bsize_all, ksyn_all

# -------------------- 3. 统一调度入口 --------------------
def predict(adata, model_obj, all_genes=None, n_jobs=None, batch_size=16384):
    """
    动态资源分配预测函数
    逻辑：n_threads_numba = ceil(n_cells / 1000)，剩余核心分给 n_jobs (基因并行)
    """
    # 1. 获取系统总核心和总细胞数
    total_cores = os.cpu_count() or 1
    n_cells = adata.n_obs
    
    # 2. 计算每个基因提取特征时 Numba 需要的线程数
    # 每 1000 个细胞分配一个核心，最小 1 个，最大不超过总核心数
    threads_per_gene = max(1, min(total_cores, math.ceil(n_cells / 200)))
    
    # 3. 计算可以同时并行的基因数量 (n_jobs)
    # 确保 n_jobs * threads_per_gene <= total_cores
    if n_jobs is None:
        n_jobs = max(1, total_cores // threads_per_gene)
    
    print(f"--- Parallel Strategy ---")
    print(f"Total Cells: {n_cells} | Total Cores: {total_cores}")
    print(f"Numba threads (per gene): {threads_per_gene}")
    print(f"Joblib workers (genes in parallel): {n_jobs}")
    print(f"Resource usage: {n_jobs * threads_per_gene} / {total_cores} cores")

    # 4. 准备基因索引
    if all_genes is None:
        all_genes = list(range(adata.n_vars))
    
    # 将模型移至 CPU
    model = model_obj.model.to("cpu")
    model.eval()
    
    # 5. 任务分块 (减少进程间通信频率)
    # 建议每个进程处理的基因数至少为 1，或者按比例分配
    chunk_size = max(1, len(all_genes) // (n_jobs * 2))
    gene_chunks = [all_genes[i:i + chunk_size] for i in range(0, len(all_genes), chunk_size)]

    def cpu_batch_task(g_indices):
        # 显式设置当前进程的 Numba 线程数
        nb.set_num_threads(threads_per_gene)
        
        batch_results = []
        for g_idx in g_indices:
            try:
                # 预测逻辑
                res = _predict_single_gene_cpu(
                    adata, g_idx, model, model_obj.name, batch_size
                )
                
                # 解包 (支持 NB2 和 BP3 等不同模型)
                bfreq, bsize, *ksyn = res
                record = {"gene_idx": g_idx, "failed": False, "bfreq": bfreq, "bsize": bsize}
                if model_obj.name == "BP3" and ksyn:
                    record["ksyn"] = ksyn[0]
                batch_results.append(record)
            except Exception as e:
                batch_results.append({"gene_idx": g_idx, "failed": True})
        return batch_results

    # 6. 调度执行
    results_nested = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(cpu_batch_task)(chunk) for chunk in gene_chunks
    )

    # 7. 展平结果并保存
    flat_results = [item for sublist in results_nested for item in sublist]
    adata = save_results(adata, flat_results, model_obj.name + "_")
    return adata

# -------------------- 结果保存 --------------------
def save_results(adata, results, prefix=""):
    """
    通用结果保存函数：自动识别结果中的参数并存入 adata.layers。
    支持 NB2 (bfreq, bsize) 和 BP3 (kon, koff, ksyn) 等模型。
    """
    # 1. 自动检测结果中包含哪些模型参数
    # 寻找第一个未失败的结果，获取其 key 列表
    first_success = next((r for r in results if not r['failed']), None)
    if first_success is None:
        print("警告：所有基因建模均失败，未保存任何参数矩阵。")
        return adata
    
    # 定义我们需要提取的潜在参数键名列表
    potential_params = ["bfreq", "bsize", "ksyn"]
    # 筛选出当前结果中实际存在的参数
    active_params = [p for p in potential_params if p in first_success]
    
    # 2. 初始化矩阵字典
    # 使用字典存储 {参数名: 矩阵}，形状均为 (n_cells, n_genes)
    param_matrices = {p: np.zeros((adata.n_obs, adata.n_vars)) for p in active_params}
    
    # 3. 创建基因失败状态数组
    failed_array = np.zeros(adata.n_vars, dtype=bool)
    
    # 4. 填充数据
    for result in results:
        gene_idx = result["gene_idx"]
        if not result['failed']:
            for p in active_params:
                param_matrices[p][:, gene_idx] = result[p]
        else:
            failed_array[gene_idx] = True
            
    # 5. 存储到 adata
    # 保存失败状态标记
    adata.var[prefix + "failed"] = failed_array
    
    # 动态保存所有识别到的参数矩阵到 layers
    for p, matrix in param_matrices.items():
        adata.layers[prefix + p] = matrix
        
    #print(f"成功保存参数: {[prefix + p for p in active_params]} 到 adata.layers")
    return adata