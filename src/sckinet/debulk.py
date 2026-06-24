# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import scanpy as sc

def generate_pseudo_bulk(adata, cell_type_col, proportions_dict, num_cells_per_bulk=5000):
    """
    adata: Scanpy AnnData 对象 (包含原始 counts)
    cell_type_col: 存储细胞类型的列名，如 'cell_type'
    proportions_dict: {细胞类型: 比例}, 如 {'T_cell': 0.3, 'B_cell': 0.7}
    num_cells_per_bulk: 每个模拟 Bulk 样本包含的总单细胞数
    """
    bulk_counts = np.zeros(adata.shape[1])
    
    # 确保使用原始 counts (未归一化的)
    X_counts = adata.layers['counts']
    import scipy.sparse as sp
    if sp.issparse(X_counts):
        X_counts = X_counts.toarray()    
        
    genes = adata.var_names
    
    print(f"Generating pseudo-bulk with target proportions: {proportions_dict}")
    
    total_sampled = 0
    for cell_type, prop in proportions_dict.items():
        n_cells = int(prop * num_cells_per_bulk)
        
        # 获取该类型的所有细胞索引
        type_indices = np.where(adata.obs[cell_type_col] == cell_type)[0]
        
        # 随机抽样 (有放回或无放回均可，有放回能模拟更多样性)
        sampled_indices = np.random.choice(type_indices, size=n_cells, replace=True)
        
        # 将抽到的细胞表达量相加
        bulk_counts += np.sum(X_counts[sampled_indices, :], axis=0)
        total_sampled += n_cells
        print(f"  - Sampled {n_cells} cells from {cell_type}")

    # 转为 DataFrame
    bulk_df = pd.DataFrame(bulk_counts, index=genes, columns=["Simulated_Bulk_Sample"])
    return bulk_df


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import scanpy as sc

# --- 1. 数据准备：计算单细胞参考均值 ---
def get_reference_means(adata, cell_type_col):
    """
    从单细胞数据中提取 T 和 B 的平均表达谱作为解混的‘尺子’
    """
    ref_df = pd.DataFrame(index=adata.var_names)
    for ct in ['T_cells', 'B_cells']:
        # 提取对应细胞类型的均值
        cells = adata[adata.obs[cell_type_col] == ct]
        if sp.issparse(cells.X):
            ref_df[ct] = np.asarray(cells.X.mean(axis=0)).flatten()
        else:
            ref_df[ct] = cells.X.mean(axis=0)
            
    # 归一化到 TPM (1e6) 以对齐 Bulk 尺度
    ref_df = (ref_df / ref_df.sum()) * 1e6
    return ref_df

# --- 2. 核心模型：引入参考张量 ---
class RefConstrainedDebulkModel(nn.Module):
    def __init__(self, n_genes, n_reps, n_types, fixed_params, ref_means_tensor):
        super().__init__()
        self.n_types = n_types
        # 注册固定参数和参考谱为 Buffer
        self.register_buffer('a', torch.tensor(fixed_params['a'], dtype=torch.float32))
        self.register_buffer('tau', torch.tensor(fixed_params['tau'], dtype=torch.float32))
        self.register_buffer('k', torch.tensor(fixed_params['k'], dtype=torch.float32))
        self.register_buffer('mu_ref', ref_means_tensor) 

        # 比例参数：初始化为均匀分布
        self.prop_logits = nn.Parameter(torch.zeros(n_types, n_reps))
        
        # kon 参数：根据参考均值反推初始值，让模型从合理的物理位置开始
        # 反函数: kon = log(exp((mu/a)^(1/k)) + tau - 1)
        init_kon = torch.log(torch.exp((ref_means_tensor / self.a)**(1/self.k)) + self.tau - 1.0)
        # 限制初始范围防止梯度爆炸
        init_kon = torch.clamp(init_kon, min=0.1, max=15.0)
        self.kon_raw = nn.Parameter(init_kon.clone().detach())

    def forward(self):
        kon = torch.nn.functional.softplus(self.kon_raw)
        props = torch.softmax(self.prop_logits, dim=0)

        # 动力学映射生成每种细胞类型的推断表达谱
        sp_val = torch.nn.functional.softplus(kon - self.tau)
        mu_j = self.a * (sp_val ** self.k)

        # 合成 Bulk 预测值
        pred_bulk = torch.matmul(mu_j, props)
        return pred_bulk, mu_j, props

# --- 3. 损失函数与训练逻辑 ---
def train_with_ref_ranking(df_bulk, ref_df, marker_dict, fixed_params):
    Y_obs = torch.tensor(df_bulk.values, dtype=torch.float32)
    mu_ref_tensor = torch.tensor(ref_df.values, dtype=torch.float32)
    n_genes, n_reps = Y_obs.shape
    n_types = len(marker_dict)

    model = RefConstrainedDebulkModel(n_genes, n_reps, n_types, fixed_params, mu_ref_tensor)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    
    marker_indices = get_marker_indices(df_bulk.index, marker_dict)
    
    print(f"--- 启动参考约束解混：基因数={n_genes}, 样本数={n_reps} ---")
    
    for epoch in range(3001):
        optimizer.zero_grad()
        pred_bulk, mu_j, props = model()
        
        # Loss A: 基础重构损失 (Log-space)
        recon_loss = torch.mean((torch.log1p(pred_bulk) - torch.log1p(Y_obs))**2)
        
        # Loss B: 排序一致性损失 (Correlation-based)
        # 强制推断出的组分 (mu_j) 的内部排序与参考 (mu_ref) 保持高度相关
        def get_corr_loss(x, y):
            x_m = x - x.mean(dim=0)
            y_m = y - y.mean(dim=0)
            nom = torch.sum(x_m * y_m, dim=0)
            den = torch.sqrt(torch.sum(x_m**2, dim=0) * torch.sum(y_m**2, dim=0) + 1e-8)
            return torch.mean(1.0 - nom/den)

        rank_loss = get_corr_loss(torch.log1p(mu_j), torch.log1p(mu_ref_tensor))
        
        # Loss C: Marker 表达约束 (强制非目标细胞中 Marker 极低)
        reg_loss = 0
        for g_idx, target_id in marker_indices.items():
            others = [j for j in range(n_types) if j != target_id]
            reg_loss += torch.sum(mu_j[g_idx, others]**2)

        # 联合优化：rank_loss 是纠正比例塌陷的关键，赋予较高权重
        total_loss = recon_loss + 2.0 * rank_loss + 0.5 * reg_loss
        
        total_loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            p_val = torch.softmax(model.prop_logits, dim=0).mean(dim=1).detach().numpy()
            print(f"Epoch {epoch:4d} | TotalLoss: {total_loss.item():.4f} | CorrLoss: {rank_loss.item():.4f} | Props(T,B): {p_val}")

    return model

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

class MeanRankingDebulkModel(nn.Module):
    def __init__(self, n_genes, n_reps, n_types, ref_means_tensor):
        super().__init__()
        self.n_types = n_types
        # 注册参考均值为 Buffer
        self.register_buffer('mu_ref', ref_means_tensor) 

        # 1. 比例参数：初始化为均匀分布 [n_types, n_reps]
        self.prop_logits = nn.Parameter(torch.zeros(n_types, n_reps))
        
        # 2. 细胞类型特异性表达谱参数 (直接在 TPM 空间)
        # 初始化为单细胞参考均值的 log 形式，增加扰动以允许学习
        self.log_mu_j = nn.Parameter(torch.log1p(ref_means_tensor.clone().detach()))

    def forward(self):
        # 确保表达量 mu 为正
        mu_j = torch.expm1(self.log_mu_j) 
        # 确保比例之和为 1
        props = torch.softmax(self.prop_logits, dim=0)

        # 线性组合生成预测的 Bulk TPM: [n_genes, n_reps]
        pred_bulk = torch.matmul(mu_j, props)
        return pred_bulk, mu_j, props

def train_mean_ranking_comparison(df_bulk, ref_df, marker_dict, epochs=3000):
    """
    不使用动力学曲线，仅在均值空间进行排序约束解混
    """
    Y_obs = torch.tensor(df_bulk.values, dtype=torch.float32)
    mu_ref_tensor = torch.tensor(ref_df.values, dtype=torch.float32)
    n_genes, n_reps = Y_obs.shape
    n_types = len(marker_dict)

    model = MeanRankingDebulkModel(n_genes, n_reps, n_types, mu_ref_tensor)
    
    # 优化器设置
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    
    marker_indices = get_marker_indices(df_bulk.index, marker_dict)
    
    print(f"--- 启动基于均值+排序的对比实验 (无动力学曲线) ---")
    
    for epoch in range(epochs + 1):
        optimizer.zero_grad()
        pred_bulk, mu_j, props = model()
        
        # 1. 重构损失: 均值空间的 MSE (Log-scale)
        recon_loss = torch.mean((torch.log1p(pred_bulk) - torch.log1p(Y_obs))**2)
        
        # 2. 排序一致性损失 (Correlation-based)
        # 保证解混出的 mu_j 依然像参考谱的“形状”
        def get_corr_loss(x, y):
            x_m = x - x.mean(dim=0)
            y_m = y - y.mean(dim=0)
            nom = torch.sum(x_m * y_m, dim=0)
            den = torch.sqrt(torch.sum(x_m**2, dim=0) * torch.sum(y_m**2, dim=0) + 1e-8)
            return torch.mean(1.0 - nom/den)

        rank_loss = get_corr_loss(torch.log1p(mu_j), torch.log1p(mu_ref_tensor))
        
        # 3. Marker 约束
        reg_loss = 0
        for g_idx, target_id in marker_indices.items():
            others = [j for j in range(n_types) if j != target_id]
            reg_loss += torch.sum(mu_j[g_idx, others]**2)

        # 联合损失
        total_loss = recon_loss + 2.0 * rank_loss + 1e-4 * reg_loss
        
        total_loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            avg_p = torch.softmax(model.prop_logits, dim=0).mean(dim=1).detach().numpy()
            print(f"Epoch {epoch:4d} | Total: {total_loss.item():.4f} | RankLoss: {rank_loss.item():.4f} | Props: {avg_p}")

    return model
