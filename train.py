# -*- coding: utf-8 -*-
import numpy as np
import torch
import math
import gc
from torch.optim.lr_scheduler import CosineAnnealingLR
from joblib import Parallel, delayed
import random
from .utils import cutoff_sampling, get_device
from .features import extract_graph_features_numba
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

def create_stratified_groups(x, y, n_groups, seed=42):
    """将x根据y排序、分组，每个组内随机打乱"""
    #np.random.seed(seed)
    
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


def set_global_seed(seed):
    # 核心设置函数
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 确保 Numba/多线程环境的随机性也受控
    # 虽然 Numba 依赖 np.random，但在复杂的并行环境下，
    # 最佳做法是避免在 njit/prange 循环内使用任何随机操作，
    # 或者确保每个线程/核心有唯一的种子状态，但这超出了基础 seed 设置的范围。
    # 鉴于您的特征提取 (extract_graph_features_numba) 通常是纯计算，
    # 且 cutoff_sampling 依赖 np.random，全局设置已足够。

def train(
    adata, 
    model_name="BP3", 
    lr=3e-3, 
    target_sum=None,
    min_nonzero_rate=0.01, 
    l2_lambda=1e-4, 
    device=None, 
    max_epochs=200, 
    min_epochs=100, 
    n_genes=200, 
    n_cells=200, 
    gpu_batch_size=4096, 
    print_loss=False, 
    min_delta=0.01, 
    min_pcnt=0.02, 
    patience=40
):
    """
    """
    device = device if device is not None else get_device()
    target_batch_size = n_genes * n_cells 
    
    if target_sum is None:
        target_sum = np.percentile(adata.obs['library_size'], 75)
    model = sckModel(model_name, l2_lambda=l2_lambda, target_sum=target_sum)
        
    model.model = model.model.to(device)
    optimizer = torch.optim.Adam(model.model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 早停初始化
    try:
        early_stopper = EarlyStopper(model.model, optimizer, window_size=10, patience=patience, min_delta=min_delta)
    except NameError:
        print("警告: 缺少 EarlyStopper 定义，跳过早停。")
        class MockStopper:
            def __init__(self, patience): self.no_improve_count = 0; self.patience = patience
            def check_stop(self, loss):
                self.no_improve_count += 1
                return self.no_improve_count > self.patience * 10 
        early_stopper = MockStopper(patience)


    # --- I. 基因预过滤 --- 
    all_genes_idx = np.where(adata.var['expr_cell_pcnt'] > min_pcnt)[0]
    n_gene_groups = n_genes
    
    max_steps_per_super_epoch = math.ceil(len(all_genes_idx) / n_gene_groups)

    print("\n--- 训练配置 ---")
    print(f"总训练 Epoch 限制: {max_epochs}")
    print(f"每个 Super-Epoch 包含的 Steps: {max_steps_per_super_epoch}")
    print(f"目标 Target Batch Size: {target_batch_size}")

    global_seed_offset = 0
    current_epoch = 0 

    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']

    # --- II. 外部循环 (Super-Epoch) ---
    while current_epoch < max_epochs:
        
        # 1. --- 重新分组 ---
        current_seed = 42 + global_seed_offset
        
        try:
            gene_groups = create_stratified_groups(
                all_genes_idx, 
                adata.var['expr_cell_pcnt'].iloc[all_genes_idx].values, 
                n_gene_groups, 
                seed=current_seed
            )
        except NameError:
            print("错误: 缺少 create_stratified_groups 定义，无法进行分层抽样。")
            return model
        
        # 2. 重新初始化学习率调度器
        scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=max_steps_per_super_epoch, 
            eta_min=1e-3 
        )
        
        if print_loss:
             print(f"\n--- Super-Epoch {global_seed_offset + 1}: 重新分组，开始 {max_steps_per_super_epoch} Steps 训练 ---")
        
        # 3. --- 内部训练循环 (Steps/Mini-Epochs) ---
        for step in range(max_steps_per_super_epoch):
            
            if current_epoch >= max_epochs:
                break 
            
            model.model.train()
            total_loss = 0.0
            
            k = step 
            
            # --- Step 1 & 2: 基因抽样、细胞抽样和特征提取 ---
            current_genes = [group[k % len(group)] for group in gene_groups]
            current_genes = np.array(current_genes, dtype=int)
            
            features_np_full = np.zeros((target_batch_size, model.input_dim), dtype=np.float32)
            means_log1p_np_full = np.zeros(target_batch_size, dtype=np.float32)
            x_obs_np_full = np.zeros(target_batch_size, dtype=np.float32)
            library_size_np_full = np.zeros(target_batch_size, dtype=np.float32)

            n_success_genes = 0
            
            for gene_idx_in_batch, g in enumerate(current_genes):
                
                # 细胞抽样: 使用 cutoff_sampling
                try:
                    cell_indices = cutoff_sampling(adata.layers["neighbor_means"][:, g].flatten(), 10, n_cells)
                except NameError:
                    print("错误: 缺少 cutoff_sampling 定义。")
                    return model
                
                # 非零比例检查 
                if np.sum(adata.layers['counts'][cell_indices, g].toarray().flatten() > 0) / n_cells < min_nonzero_rate:
                    continue

                # 特征提取: 使用 extract_graph_features_numba
                try:
                    features1, lambda_base1 = extract_graph_features_numba(
                        adata, neighbor_indices, neighbor_distances,
                        gene_indices=[g], cell_indices=cell_indices)
                except NameError:
                    print("错误: 缺少 extract_graph_features_numba 定义。请确保已导入。")
                    return model
                
                # 数据填充
                features1 = np.asarray(features1, dtype=np.float32)
                lambda_base1 = np.asarray(lambda_base1, dtype=np.float32)
                
                i = n_success_genes * n_cells
                j = i + n_cells
                
                features_np_full[i:j, :] = features1
                means_log1p_np_full[i:j] = lambda_base1
                x_obs_np_full[i:j] = adata.layers['counts'][cell_indices, g].toarray().flatten().astype(np.float32)
                library_size_np_full[i:j] = adata.obs['library_size'].iloc[cell_indices].values.astype(np.float32)

                n_success_genes += 1
            
            actual_batch_size = n_success_genes * n_cells

            if actual_batch_size == 0:
                if print_loss:
                    print(f"Step {step + 1}: 警告：所有基因均因非零比例过低而被跳过。跳过此 Step。")
                current_epoch += 1
                scheduler.step()
                continue
            
            # 根据成功基因数截断数据
            features_np_full = features_np_full[:actual_batch_size]
            means_log1p_np_full = means_log1p_np_full[:actual_batch_size]
            x_obs_np_full = x_obs_np_full[:actual_batch_size]
            library_size_np_full = library_size_np_full[:actual_batch_size]
            
            
            # Target Batch 内部随机打乱 (SGD 优化)
            shuffle_idx = np.random.permutation(actual_batch_size)
            
            features_np_full = features_np_full[shuffle_idx]
            means_log1p_np_full = means_log1p_np_full[shuffle_idx]
            x_obs_np_full = x_obs_np_full[shuffle_idx]
            library_size_np_full = library_size_np_full[shuffle_idx]
            
            optimizer.zero_grad(set_to_none=True)
            total_batches_processed = 0
            
            # --- Step 3: 梯度累积循环 ---
            ACCUMULATION_STEPS_ACTUAL = math.ceil(actual_batch_size / gpu_batch_size)

            for j in range(0, actual_batch_size, gpu_batch_size):
                end_j = min(j + gpu_batch_size, actual_batch_size)
                
                # 数据切片、转换为 Tensor
                features = torch.from_numpy(features_np_full[j:end_j]).float().to(device)
                means_log1p = torch.from_numpy(means_log1p_np_full[j:end_j]).float().to(device)
                x_obs = torch.from_numpy(x_obs_np_full[j:end_j]).float().to(device)
                library_size = torch.from_numpy(library_size_np_full[j:end_j]).float().to(device)
                
                predictions = model.model(features)
                loss = model.loss_fn(predictions, x_obs, library_size, means_log1p)
                
                (loss / ACCUMULATION_STEPS_ACTUAL).backward()
                total_loss += loss.item()
                total_batches_processed += 1

            # 权重更新
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
                    
            # --- 损失、早停和调度 (以 Step 为单位) ---
            avg_step_loss = total_loss / total_batches_processed if total_batches_processed > 0 else 0.0
            
            if print_loss and total_batches_processed > 0:
                print(f"Epoch {current_epoch+1:03d}/{max_epochs} (Super-Epoch {global_seed_offset+1}, Step {step+1}/{max_steps_per_super_epoch}) | Loss: {avg_step_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            if device == 'cuda': torch.cuda.empty_cache()
            gc.collect() 
            # 早停检查
            model.loss_history.append(avg_step_loss)
            if current_epoch >= min_epochs and early_stopper.check_stop(avg_step_loss):
                print(f"早停触发于总 Epoch {current_epoch+1}")
                return model
                
            scheduler.step() 
            current_epoch += 1 
        
        global_seed_offset += 1 

    print(f"\n训练完成。已达到最大 Epochs {max_epochs}。模型 {model_name} 已返回。")
    return model


import numpy as np
import torch
import math
import gc
from torch.utils.data import IterableDataset

class ActivePointSampler(IterableDataset):
    def __init__(self, adata, threshold=0.1, non_active_ratio=0.2, batch_size=4096, n_groups=10):
        super().__init__()
        self.adata = adata
        self.batch_size = batch_size
        self.n_groups = n_groups
        self.non_active_ratio = non_active_ratio
        
        # 1. 识别活跃点：处理可能存在的稀疏矩阵
        def get_mask(layer_name, val_threshold):
            data = self.adata.layers[layer_name]
            # 如果是 scipy 稀疏矩阵，先转为 dense bool 矩阵
            if hasattr(data, "toarray"):
                return (data.toarray() > val_threshold)
            return (data > val_threshold)

        counts_mask = get_mask('counts', 0)
        means_mask = get_mask('neighbor_means', threshold)
        
        # 修复点：确保变量名一致
        active_mask = counts_mask | means_mask
        
        # 2. 预存每个基因的细胞分组
        self.gene_data = {}
        all_genes_stats = []
        
        print(f"正在构建活跃索引池 (阈值 > {threshold})...")
        for g in range(adata.n_vars):
            # 获取当前基因的活跃细胞索引
            active_cells = np.where(active_mask[:, g])[0]
            if len(active_cells) == 0: continue
            
            # 获取非活跃细胞索引
            non_active_cells = np.where(~active_mask[:, g])[0]
            
            self.gene_data[g] = {
                'active': active_cells, 
                'non_active': non_active_cells,
                'n_active': len(active_cells)
            }
            all_genes_stats.append((g, len(active_cells)))

        # 3. 构建多路轮询的分层结构
        all_genes_stats.sort(key=lambda x: x[1], reverse=True)
        sorted_indices = [x[0] for x in all_genes_stats]
        
        groups_raw = np.array_split(sorted_indices, n_groups)
        self.groups = [list(np.random.permutation(g)) for g in groups_raw]
        
        self.reset()

    def reset(self):
        """每个 Epoch 重置指针并打乱内部顺序"""
        self.cell_pointers = {g: {'a': 0, 'na': 0} for g in self.gene_data.keys()}
        self.group_gene_ptrs = [0] * self.n_groups
        self.finished_groups = [False] * self.n_groups
        
        for g in self.gene_data:
            np.random.shuffle(self.gene_data[g]['active'])
            np.random.shuffle(self.gene_data[g]['non_active'])

    def __iter__(self):
        self.reset()
        while not all(self.finished_groups):
            batch_genes = []
            batch_cells = []
            
            while len(batch_cells) < self.batch_size and not all(self.finished_groups):
                for i in range(self.n_groups):
                    if self.finished_groups[i]: continue
                        
                    group_gene_list = self.groups[i]
                    gene_ptr = self.group_gene_ptrs[i]
                    target_gene = group_gene_list[gene_ptr]
                    
                    data = self.gene_data[target_gene]
                    ptr = self.cell_pointers[target_gene]
                    
                    # 每次抽取一小块活跃点
                    n_a = min(64, len(data['active']) - ptr['a'])
                    # 按比例抽取非活跃点
                    n_na = min(int(n_a * self.non_active_ratio), len(data['non_active']) - ptr['na'])
                    
                    if n_a > 0:
                        c_a = data['active'][ptr['a'] : ptr['a'] + n_a]
                        c_na = data['non_active'][ptr['na'] : ptr['na'] + n_na]
                        
                        combined = np.concatenate([c_a, c_na])
                        batch_cells.extend(combined.tolist())
                        batch_genes.extend([target_gene] * len(combined))
                        
                        ptr['a'] += n_a
                        ptr['na'] += n_na
                    
                    if ptr['a'] >= len(data['active']):
                        self.group_gene_ptrs[i] += 1
                        if self.group_gene_ptrs[i] >= len(group_gene_list):
                            self.finished_groups[i] = True
                    
                    if len(batch_cells) >= self.batch_size: break
            
            if batch_genes:
                yield np.array(batch_genes), np.array(batch_cells)
