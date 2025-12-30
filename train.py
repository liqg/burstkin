# -*- coding: utf-8 -*-
import numpy as np
import torch
import math
import gc
from torch.optim.lr_scheduler import CosineAnnealingLR
from joblib import Parallel, delayed
import random
from .utils import cutoff_sampling, get_device
from .features import PointFeatureExtractor
from .models import sckModel

# -------------------- 早停类 --------------------
class EarlyStopper:
    def __init__(self, model, optimizer, window_size=10, patience=20, min_delta=0.1):
        self.window_size = window_size
        self.patience = patience
        self.min_delta = min_delta
        self.model = model              # 需要保存的模型
        self.optimizer = optimizer      # 可选：保存优化器状态
        self.loss_raw = []
        self.window_means = []          # 历史窗口均值列表
        self.no_improve_count = 0       # 连续无改善次数计数器

    def check_stop(self, current_loss):
        self.loss_raw.append(current_loss)

        # 窗口未填满2倍，继续等待
        if len(self.loss_raw) < self.window_size:
            return False
        
        # 计算当前窗口均值
        current_mean = np.mean(self.loss_raw[-self.window_size:]) 
        self.window_means.append(current_mean)
        
        # 检查是否有显著改善
        if len(self.window_means) >= 2:
            previous_mean = self.window_means[-2]
            improvement = previous_mean - current_mean
            
            # 判断是否满足早停条件
            if improvement < self.min_delta:
                self.no_improve_count += 1
                if self.no_improve_count >= self.patience:
                    return True
            else:
                self.no_improve_count = 0
        return False

def create_stratified_groups(x, y, n_groups):
    """将x根据y排序、分组，每个组内随机打乱"""
    
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    # 1. 排序：根据 y 降序
    sorted_idx = np.argsort(-y)
    sorted_x = x[sorted_idx]
        
    # 2. 分组：平均分成 n_groups 组
    groups = np.array_split(sorted_x, n_groups)
    
    # 3. 组内随机打乱 (确保组内顺序随机，但组间分层顺序保持)
    shuffled_groups = [np.random.permutation(g) for g in groups]
    return shuffled_groups

# -*- coding: utf-8 -*-
import numpy as np
import torch
import math
import gc
from torch.optim.lr_scheduler import CosineAnnealingLR

def train(
    adata, 
    model_name="BP3", 
    lr=3e-3, 
    target_sum=None,
    min_nonzero_rate=0.1, 
    l2_lambda=1e-4, 
    device=None, 
    max_epochs=600,    # 总 Step 限制
    min_epochs=300, 
    n_genes=200,       # 每步抽取的基因数 (分组数)
    n_cells=200,       # 每个基因抽取的细胞数
    print_loss=True, 
    min_delta=0.001, 
    min_pcnt=0.05, 
    patience=40
):
    device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
    target_batch_size = n_genes * n_cells 
    
    if target_sum is None:
        target_sum = np.percentile(adata.obs['library_size'], 75)
    
    # 1. --- 初始化模型与组件 ---
    model_obj = sckModel(model_name, l2_lambda=l2_lambda, target_sum=target_sum)
    model_obj.model = model_obj.model.to(device)
    optimizer = torch.optim.Adam(model_obj.model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 初始化向量化特征提取器 (仅返回特征)
    extractor = PointFeatureExtractor(adata)
    early_stopper = EarlyStopper(model_obj.model, optimizer, patience=patience, min_delta=min_delta)

    # 2. --- 基因分层准备 ---
    all_genes_idx = np.where(adata.var['expr_cell_pcnt'] > min_pcnt)[0]
    n_gene_groups = n_genes
    
    # 计算每个 Super-Epoch 包含的内层 Step 数
    max_steps_per_super_epoch = math.ceil(len(all_genes_idx) / n_gene_groups)

    print("\n--- 训练配置 (Super-Epoch | 纯特征 Loss) ---")
    print(f"总 Step 限制: {max_epochs} | 每轮 Steps: {max_steps_per_super_epoch}")

    current_epoch = 0 # 对应总 Step 计数

    # --- 3. 外部循环 (Super-Epoch: 负责基因重新分组) ---
    while current_epoch < max_epochs:
        
        # A. --- 重新分组 (依赖外部随机种子状态) ---
        gene_groups = create_stratified_groups(
            all_genes_idx, 
            adata.var['expr_cell_pcnt'].iloc[all_genes_idx].values, 
            n_gene_groups
        )
        
        # 学习率调度器：以当前 Super-Epoch 长度为周期
        scheduler = CosineAnnealingLR(optimizer, T_max=max_steps_per_super_epoch, eta_min=1e-3)
        
        if print_loss:
             print(f"\n[Super-Epoch] 开启新一轮基因分组训练...")

        # --- B. 内部循环 (Steps: 梯度更新) ---
        for step in range(max_steps_per_super_epoch):
            if current_epoch >= max_epochs:
                break
            
            model_obj.model.train()
            
            # --- 阶段 1: 坐标收集 ---
            batch_c_indices = []
            batch_g_indices = []
            
            for group in gene_groups:
                # 基因抽样：组内循环顺序取样
                g = group[step % len(group)]
                
                # 细胞抽样
                cell_indices = cutoff_sampling(
                    adata.layers["neighbor_means"][:, g].flatten(), 10, n_cells
                )
                
                # 非零比例检查 (直接在稀疏矩阵上索引)
                if (adata.layers['counts'][cell_indices, g] > 0).sum() / n_cells < min_nonzero_rate:
                    continue

                batch_c_indices.append(cell_indices)
                batch_g_indices.append(np.full(n_cells, g))

            if not batch_c_indices:
                current_epoch += 1
                scheduler.step()
                continue

            # 展平所有坐标为一维向量
            bc_idx = np.concatenate(batch_c_indices)
            bg_idx = np.concatenate(batch_g_indices)

            # --- 阶段 2: 向量化特征提取 ---
            # extractor.extract 仅返回特征矩阵 (target_batch_size, input_dim)
            features_torch = extractor.extract(bc_idx, bg_idx)

            # --- 阶段 3: 提取目标值与库大小 (不再提取 neighbor_means) ---
            # 1. 提取观测计数 x_obs
            x_obs = torch.from_numpy(
                np.array(adata.layers['counts'][bc_idx, bg_idx]).flatten().astype(np.float32)
            ).to(device)
            
            # 2. 提取库大小 lib_size
            lib_size = torch.from_numpy(
                adata.obs['library_size'].values[bc_idx].astype(np.float32)
            ).to(device)
            
            # 搬运特征
            feat = features_torch.to(device)

            # --- 阶段 4: 模型更新 (单步全量更新) ---
            optimizer.zero_grad(set_to_none=True)
            
            preds = model_obj.model(feat)
            # 简化后的 Loss 函数调用：不再传入 means_log1p
            loss = model_obj.loss_fn(preds, x_obs, lib_size)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_obj.model.parameters(), 1.0)
            optimizer.step()

            # --- 阶段 5: 记录与反馈 ---
            avg_loss = loss.item()
            model_obj.loss_history.append(avg_loss)
            
            if print_loss and (current_epoch % 10 == 0):
                print(f"Step {current_epoch+1:04d} | Loss: {avg_loss:.4f} | Samples: {len(bc_idx)}")

            # 早停检查
            if current_epoch >= min_epochs and early_stopper.check_stop(avg_loss):
                print(f"早停触发于总 Step {current_epoch+1}")
                return model_obj
                
            scheduler.step()
            current_epoch += 1 

        # --- C. 周期结束显存管理 ---
        gc.collect()
        if device == 'cuda': torch.cuda.empty_cache()

    return model_obj