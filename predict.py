import numpy as np
import torch
from joblib import Parallel, delayed
from .utils import get_device
from .features import extract_graph_features_numba
from .data import save_results
from .models import sckModel

# -------------------- 单基因预测 --------------------
def compute_gene_parameters(adata, gene_idx, model:torch.nn.Module, model_name="BP2", sigma=1.0, batch_size=2048, device=None):
    """计算指定基因在所有细胞中的模型参数（bfreq,bsize）"""
    device = device if device is not None else get_device()
    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']
    # 显式将模型移动到目标设备，确保与输入张量一致
    model = model.to(device)
    model.eval()
    n_cells = adata.n_obs
    gene_indices = [gene_idx]  # 单基因处理
    
    # 初始化存储数组
    bfreq_all = np.zeros(n_cells)
    bsize_all = np.zeros(n_cells)
    
    # 分批处理
    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_cells = np.arange(start, end)  # 当前批次的细胞索引
        
        # 提取特征
        features, mean_log1p = extract_graph_features_numba(
            adata, neighbor_indices, neighbor_distances,
            gene_indices=gene_indices, 
            cell_indices=batch_cells,
            sigma=sigma
        )
        features = torch.FloatTensor(features).to(device)
        mean_log1p = torch.FloatTensor(mean_log1p).to(device)
        
        # 获取 library_size
        library_size = torch.FloatTensor(
            adata.obs['library_size'].iloc[batch_cells].values
        ).to(device)
        
        # 模型预测
        with torch.no_grad():
            x1, x2, x3 = model(features)
            if model_name == "BP2":
                ksyn = torch.expm1(mean_log1p) * (x1+x2)/x1
                bfreq = x1
                bsize = ksyn/x2
            elif model_name == "BP3":
                bfreq = x1
                bsize = x3/x2
            elif model_name == "NB2" or model_name == "NB3":
                bfreq = x1
                bsize = x2
            else:
                raise ValueError(f"Unsupported model_name: {model_name}")
            
        # 存储结果
        bfreq = bfreq.cpu().numpy()
        bsize = bsize.cpu().numpy()
        bfreq_all[start:end] = bfreq
        bsize_all[start:end] = bsize
    
    if device == 'cuda': torch.cuda.empty_cache()

    return bfreq_all, bsize_all

# -------------------- 全基因预测 --------------------
def predict(adata, model:sckModel, all_genes=None, n_jobs=200, verbose=10, device="cpu", backend=None):
    device = device if device is not None else get_device()
    # GPU 与多进程不友好：切到线程或单线程
    if device == 'cuda':
        backend = 'threading' if backend is None else backend
        n_jobs = 1 if backend == 'loky' else min(n_jobs, 40)
    else:
        backend = backend if backend is not None else "loky"
    
    model2 = model.model.to(device)

    def predict(gene_idx):
        try:
            bfreq, bsize = compute_gene_parameters(adata, gene_idx, model2, model.name, device=device)
            return {
                "gene_idx": gene_idx,
                "failed": False,
                "bfreq": bfreq,
                "bsize": bsize
            }        
        except Exception as e:
            return {
                "gene_idx": gene_idx,
                "failed": True
            }
    if all_genes is None:
        all_genes = range(adata.n_vars)

    para = Parallel(n_jobs=n_jobs, verbose=verbose, backend=backend)
    tasks = [delayed(predict)(gene_idx) for gene_idx in range(adata.n_vars)]
    results = para(tasks)
    adata = save_results(adata, results, model.name+"_")
    return adata