# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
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
    """基于滑动窗口均值的早停控制器。

    监控训练损失，当损失在连续 patience 个窗口内没有显著改善
    (improvement < min_delta) 时触发早停。

    Parameters
    ----------
    model : nn.Module
        被训练的 PyTorch 模型（用于保存检查点）。
    optimizer : Optimizer
        优化器（用于保存状态）。
    window_size : int, default=10
        滑动窗口大小，用于平滑损失曲线。
    patience : int, default=20
        连续多少个窗口无改善即触发早停。
    min_delta : float, default=0.1
        判断"改善"的最小损失下降阈值。
    """
    def __init__(self, model, optimizer, window_size=10, patience=20, min_delta=0.1):
        self.window_size = window_size
        self.patience = patience
        self.min_delta = min_delta
        self.model = model
        self.optimizer = optimizer
        self.loss_raw = []
        self.window_means = []
        self.no_improve_count = 0

    def check_stop(self, current_loss):
        """检查是否满足早停条件。

        Parameters
        ----------
        current_loss : float
            当前 step 的平均损失。

        Returns
        -------
        stop : bool
            True 表示应停止训练。
        """
        self.loss_raw.append(current_loss)

        if len(self.loss_raw) < self.window_size:
            return False

        current_mean = np.mean(self.loss_raw[-self.window_size:])
        self.window_means.append(current_mean)

        if len(self.window_means) >= 2:
            improvement = self.window_means[-2] - current_mean
            if improvement < self.min_delta:
                self.no_improve_count += 1
                if self.no_improve_count >= self.patience:
                    return True
            else:
                self.no_improve_count = 0
        return False

def create_stratified_groups(x, y, n_groups):
    """按 y 降序排序后均分为 n_groups 组，组内随机打乱。

    用于基因分层抽样：按表达普及率 (expr_cell_pcnt) 排序，
    将高表达和低表达基因均匀分配到每个 mini-batch 中，
    确保每个 step 都覆盖不同表达水平的基因。

    Parameters
    ----------
    x : ndarray
        待分组的元素数组（如基因索引）。
    y : ndarray
        用于排序的值（如基因表达细胞比例），降序排列。
    n_groups : int
        组数。

    Returns
    -------
    groups : list of ndarray
        分组后的数组列表，每组内部已随机打乱。
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    sorted_idx = np.argsort(-y)
    sorted_x = x[sorted_idx]
    groups = np.array_split(sorted_x, n_groups)
    shuffled_groups = [np.random.permutation(g) for g in groups]
    return shuffled_groups


def train(
    adata,
    lr=3e-3,
    target_sum=None,
    min_nonzero_rate=0.01,
    l2_lambda=1e-4,
    smooth_lambda=1e-4,
    device=None,
    max_epochs=300,
    min_epochs=100,
    n_genes=200,
    n_cells=200,
    gpu_batch_size=4096,
    print_loss=False,
    min_delta=0.01,
    min_pcnt=0.02,
    patience=40,
    dropout_rate=0,
):
    """sckinet 模型训练入口。

    两层训练循环:
    - 外层 (Super-Epoch): 每次重新对所有基因进行分层抽样分组，
      并重新初始化学习率调度器。
    - 内层 (Step/Mini-Epoch): 每组基因依次训练。每个 step 内:
      1. 从当前基因组中取 n_genes 个基因
      2. 对每个基因用 cutoff_sampling 抽取 n_cells 个细胞
      3. 用 PointFeatureExtractor 提取 26 维特征
      4. 计算 Beta-Poisson NLL + Jacobian 正则损失
      5. 梯度累积更新

    Parameters
    ----------
    adata : AnnData
        预处理后的数据（需含 counts, neighbor_means, neighbor_indices 等）。
    lr : float, default=3e-3
        Adam 优化器学习率。
    target_sum : float, optional
        文库大小标准化的目标值。若为 None，则用 library_size 中位数。
    min_nonzero_rate : float, default=0.01
        每个基因在采样细胞中最低非零表达比例，低于此值则跳过该基因。
    l2_lambda : float, default=1e-4
        L2 正则化系数。
    smooth_lambda : float, default=1e-4
        Jacobian 平滑系数。
    dropout_rate : {0, None, float}, default=0
        技术性 dropout (zero-inflation) 处理:
        - 0        : 禁用 (标准 BP3)；
        - None     : 自动学习全局 dropout 函数 π = sigmoid(w0+w1·log(lib)+w2·log(μ))；
        - 其他 (0,1): 用固定 dropout 概率。
    device : str, optional
        训练设备 ('cuda' / 'cpu')，默认自动检测。
    max_epochs : int, default=300
        最大训练轮数。
    min_epochs : int, default=100
        最少训练轮数（早停在达到此值前不会触发）。
    n_genes : int, default=200
        每个 step 中采样的基因数。
    n_cells : int, default=200
        每个基因采样的细胞数。
    gpu_batch_size : int, default=4096
        GPU 前向传播的 batch size（总 batch = n_genes × n_cells，
        当超出此大小时自动梯度累积）。
    print_loss : bool, default=False
        是否每 50 epoch 打印损失值。
    min_delta : float, default=0.01
        早停的最小损失下降阈值。
    min_pcnt : float, default=0.02
        基因过滤最低表达细胞比例（expr_cell_pcnt < 此值的基因不参与训练）。
    patience : int, default=40
        早停的耐心轮数。

    Returns
    -------
    model : sckModel
        训练好的模型，包含:
        - model.model: 训练后的 BetaPoissonPredictor3
        - model.loss_history: pd.DataFrame，包含每个 step 的损失记录
    """
    device = device if device is not None else get_device()
    target_batch_size = n_genes * n_cells 
    
    if target_sum is None:
        # target_sum = np.percentile(adata.obs['library_size'], 75)
        target_sum = np.median(adata.obs['library_size'])
    model = sckModel(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda, target_sum=target_sum,
                     dropout_rate=dropout_rate)
        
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

    super_epoch = 0
    current_epoch = 0 

    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']

    extractor = PointFeatureExtractor(adata)
    # 用于保存历史记录的列表
    history_list = []
    early_stopped = False
    # --- II. 外部循环 (Super-Epoch) ---
    while current_epoch < max_epochs and not early_stopped:
        
        # 1. --- 重新分组 ---
        try:
            gene_groups = create_stratified_groups(
                all_genes_idx, 
                adata.var['expr_cell_pcnt'].iloc[all_genes_idx].values, 
                n_gene_groups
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
             print(f"\n--- Super-Epoch {super_epoch + 1}: 重新分组，开始 {max_steps_per_super_epoch} Steps 训练 ---")
        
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

                # 特征提取: 使用 extractor
                try:
                    features1 = extractor.extract(cell_indices, np.full_like(cell_indices, g))
                except NameError:
                    print("错误: 缺少 extract_graph_features_numba 定义。请确保已导入。")
                    return model
                
                # 数据填充
                features1 = np.asarray(features1, dtype=np.float32)
                
                i = n_success_genes * n_cells
                j = i + n_cells
                
                features_np_full[i:j, :] = features1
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
            x_obs_np_full = x_obs_np_full[:actual_batch_size]
            library_size_np_full = library_size_np_full[:actual_batch_size]
            
            
            # Target Batch 内部随机打乱 (SGD 优化)
            shuffle_idx = np.random.permutation(actual_batch_size)
            
            features_np_full = features_np_full[shuffle_idx]
            x_obs_np_full = x_obs_np_full[shuffle_idx]
            library_size_np_full = library_size_np_full[shuffle_idx]
            
            optimizer.zero_grad(set_to_none=True)
            total_batches_processed = 0
            
            # --- Step 3: 梯度累积循环 ---
            ACCUMULATION_STEPS_ACTUAL = math.ceil(actual_batch_size / gpu_batch_size)

            step_losses = {"total": 0.0, "nll": 0.0, "l2": 0.0, "smooth": 0.0}
            for j in range(0, actual_batch_size, gpu_batch_size):
                end_j = min(j + gpu_batch_size, actual_batch_size)
                
                # 数据切片、转换为 Tensor
                features = torch.from_numpy(features_np_full[j:end_j]).float().to(device)
                x_obs = torch.from_numpy(x_obs_np_full[j:end_j]).float().to(device)
                library_size = torch.from_numpy(library_size_np_full[j:end_j]).float().to(device)
                
                loss, loss_components = model.loss_fn(model.model, features, x_obs, library_size)
                
                # 累加各部分损失值
                for k in step_losses.keys():
                    step_losses[k] += loss_components[k].item()                
                
                (loss / ACCUMULATION_STEPS_ACTUAL).backward()
                total_loss += loss.item()
                total_batches_processed += 1

            # 权重更新
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            # --- 计算平均损失和占比 ---
            if total_batches_processed > 0:
                avg_loss = {k: v / total_batches_processed for k, v in step_losses.items()}
                total_val = avg_loss["total"]
                
                # 构造这一行的记录
                record = {
                    "epoch": current_epoch + 1,
                    "super_epoch": super_epoch + 1,
                    "step": step + 1,
                    "loss_total": avg_loss["total"],
                    "loss_nll": avg_loss["nll"],
                    "loss_l2": avg_loss["l2"],
                    "loss_smooth": avg_loss["smooth"],
                    # 计算占比 (%)
                    "pcnt_nll": (avg_loss["nll"] / total_val) * 100,
                    "pcnt_l2": (avg_loss["l2"] / total_val) * 100,
                    "pcnt_smooth": (avg_loss["smooth"] / total_val) * 100,
                    "lr": optimizer.param_groups[0]['lr']
                }
                history_list.append(record)
                avg_step_loss = avg_loss["total"] # 用于早停检查
            else:
                avg_step_loss = 0.0
                    
            # --- 损失、早停和调度 (以 Step 为单位) ---
            avg_step_loss = total_loss / total_batches_processed if total_batches_processed > 0 else 0.0
            
            if print_loss and current_epoch % 50 == 0:
                print(f"Epoch {current_epoch+1:03d}/{max_epochs} (Super-Epoch {super_epoch+1}, Step {step+1}/{max_steps_per_super_epoch}) | Loss: {avg_step_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            if device == 'cuda': torch.cuda.empty_cache()
            gc.collect() 
            # 早停检查
            model.loss_history.append(avg_step_loss)
            if current_epoch >= min_epochs and early_stopper.check_stop(avg_step_loss):
                print(f"早停触发于总 Epoch {current_epoch+1}")
                early_stopped = True
                break
                
            scheduler.step() 
            current_epoch += 1 
        
        super_epoch += 1 

    model.loss_history = pd.DataFrame(history_list)
    print(f"\n训练完成。已达到最大 Epochs {max_epochs}。")
    return model
