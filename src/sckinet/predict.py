# -*- coding: utf-8 -*-
import os
import math
import gc
import numpy as np
import torch
import numba as nb
from joblib import Parallel, delayed

# -------------------- 1. 子进程任务函数 --------------------
def _predict_gene_chunk_task(adata_ref, gene_indices, model_cpu, batch_size, num_threads):
    """单个进程处理一组基因的爆发参数预测。

    Parameters
    ----------
    adata_ref : AnnData
        参考数据（含 dense_expr 和邻居信息）。
    gene_indices : list or ndarray
        当前进程负责的基因索引列表。
    model_cpu : nn.Module
        已移到 CPU 的预测模型 (eval mode)。
    batch_size : int
        每批处理的细胞数。
    num_threads : int
        分配给 Numba 的线程数。

    Returns
    -------
    chunk_results : list of dict
        每个元素对应一个基因的预测结果，包含:
        - gene_idx: 基因索引
        - kon: (n_cells,) promoter activation rate
        - koff: (n_cells,) promoter inactivation rate
        - ksyn: (n_cells,) synthesis rate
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
            kon_g = np.zeros(n_cells, dtype=np.float32) - 1
            koff_g = np.zeros(n_cells, dtype=np.float32) - 1
            ksyn_g = np.zeros(n_cells, dtype=np.float32) - 1

            for start in range(0, n_cells, batch_size):
                end = min(start + batch_size, n_cells)
                curr_batch = np.arange(start, end)
                feat_t = extractor.extract(curr_batch, np.full(len(curr_batch), g_idx))
                outputs = model_cpu(feat_t)

                x1 = np.exp(outputs[:,0].numpy())
                x2 = np.exp(outputs[:,1].numpy())
                x3 = np.exp(outputs[:,2].numpy())
                kon_g[start:end] = x1
                koff_g[start:end] = x2
                ksyn_g[start:end] = x3

            chunk_results.append({"gene_idx": g_idx, "kon": kon_g, "koff": koff_g, "ksyn": ksyn_g})
            
    return chunk_results

# -------------------- 2. 统一预测入口 --------------------
def predict(adata, model_obj, all_genes=None, n_jobs=None, batch_size=16384):
    """对所有基因/细胞预测爆发参数，存入 adata.layers。

    采用两层并行策略:
    - Numba 内线程级并行 (每个基因内细胞间)
    - Joblib 多进程并行 (基因间)
    核心数分配: threads_per_gene = ceil(n_cells/1000), n_jobs = total_cores / threads_per_gene

    Parameters
    ----------
    adata : AnnData
        预处理后的数据。
    model_obj : sckModel
        训练好的模型对象。
    all_genes : list or ndarray, optional
        要预测的基因索引列表，默认为所有基因。
    n_jobs : int, optional
        Joblib 并行进程数。若为 None，根据 CPU 核心数自动计算。
    batch_size : int, default=16384
        每批推理的细胞数。

    Returns
    -------
    adata : AnnData
        增加了爆发参数层的 adata:
        - adata.layers['kon']: promoter activation rate (BP3)
        - adata.layers['koff']: promoter inactivation rate (BP3)
        - adata.layers['ksyn']: synthesis rate (BP3)

        burst frequency = (kon * koff) / (kon + koff)  (严格定义)
        burst size = ksyn / koff
    """
    total_cores = os.cpu_count() or 1
    n_cells = adata.n_obs

    threads_per_gene = max(1, min(8, math.ceil(n_cells / 1000)))
    if n_jobs is None:
        n_jobs = max(1, total_cores // threads_per_gene)

    print(f"--- Parallel Strategy ---")
    print(f"Total Cells: {n_cells} | Total Cores: {total_cores}")
    print(f"Numba threads (per gene): {threads_per_gene}")
    print(f"Joblib workers (genes in parallel): {n_jobs}")
    print(f"Resource usage: {n_jobs * threads_per_gene} / {total_cores} cores")

    if all_genes is None:
        all_genes = np.arange(adata.n_vars)
    else:
        all_genes = np.array(all_genes)

    model_cpu = model_obj.model.to("cpu")
    model_cpu.eval()

    chunk_size = max(1, len(all_genes) // (n_jobs * 2))
    gene_chunks = [all_genes[i:i + chunk_size] for i in range(0, len(all_genes), chunk_size)]

    results_nested = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_predict_gene_chunk_task)(
            adata, chunk, model_cpu, batch_size, threads_per_gene
        ) for chunk in gene_chunks
    )

    flat_results = [item for sublist in results_nested for item in sublist]

    for key in ["kon", "koff", "ksyn"]:
        full_mat = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32) - 1
        for r in flat_results:
            full_mat[:, r["gene_idx"]] = r[key]
        adata.layers[key] = full_mat

    # 若启用 dropout，输出 dropout 概率层（供下游报告/校正）
    dr = getattr(model_obj, "dropout_rate", 0)
    if dr != 0:
        kon_l = np.asarray(adata.layers["kon"], dtype=np.float32)
        koff_l = np.asarray(adata.layers["koff"], dtype=np.float32)
        ksyn_l = np.asarray(adata.layers["ksyn"], dtype=np.float32)
        lib = np.asarray(adata.obs["library_size"], dtype=np.float32)[:, None]
        mu = ksyn_l * (lib / model_obj.target_sum) * kon_l / (kon_l + koff_l + 1e-10)
        if dr is None:
            w = model_obj.model.dropout_w.detach().cpu().numpy()
            logit_pi = w[0] + w[1] * np.log(lib + 1.0) + w[2] * np.log(mu + 1e-6)
            pi = 1.0 / (1.0 + np.exp(-logit_pi))
        else:
            pi = np.full_like(mu, float(dr))
        adata.layers["dropout"] = pi.astype(np.float32)

    print(f"--- 预测完成 ---")
    return adata

