# -*- coding: utf-8 -*-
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
def predict(adata, model_obj, all_genes=None, n_jobs=8, batch_size=16384) :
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
    #print(f"Running CPU parallel mode (n_jobs: {n_jobs}, Batch Size: {bs})...")
    
    # 将模型转为 CPU 并移除梯度
    model = model.cpu()
    
    def cpu_task(g_idx):
        try:
            bfreq, bsize, ksyn = _predict_single_gene_cpu(
                adata, g_idx, model, model_obj.name, bs
            )
            if model_obj.name == "BP3":
                return {"gene_idx": g_idx, "failed": False, "bfreq": bfreq, "bsize": bsize, "ksyn": ksyn}
            else:
                return {"gene_idx": g_idx, "failed": False, "bfreq": bfreq, "bsize": bsize}
        except:
            print(f"Warning: Gene {g_idx} failed prediction.")
            import traceback
            traceback.print_exc() # 这会打印出到底是哪一行代码报错，以及报错原因
            return {"gene_idx": g_idx, "failed": True}

    results = Parallel(n_jobs=n_jobs)(delayed(cpu_task)(g) for g in all_genes)

    # 保存并返回结果
    adata = save_results(adata, results, model_obj.name + "_")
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