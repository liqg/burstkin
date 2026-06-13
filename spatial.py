import numpy as np
import pandas as pd
from libpysal.weights import W, WSP
import esda
from joblib import Parallel, delayed
from typing import Optional, List, Union

# -------------------- 权重矩阵构建 --------------------
def _get_knn_w(adata, cell_indices: Optional[Union[List[int], np.ndarray]] = None,
              weight_matrix: str = 'connectivities') -> W:
    """从 AnnData 提取 KNN 图权重矩阵并转为 libpysal.W 对象。

    Parameters
    ----------
    adata : AnnData
        包含 KNN 图的 AnnData 对象 (需运行过 sc.pp.neighbors)。
    cell_indices : list or ndarray, optional
        细胞子集索引（用于只计算部分细胞）。
    weight_matrix : str, default='connectivities'
        使用的权重矩阵名称 ('connectivities' 或 'distances')。

    Returns
    -------
    w : libpysal.weights.W
        空间权重矩阵对象。
    """
    # 验证权重矩阵是否存在
    if weight_matrix not in adata.obsp:
        raise ValueError(f"权重矩阵 '{weight_matrix}' 不在adata.obsp中！请先运行scanpy.pp.neighbors构建KNN")
    
    weight_data = adata.obsp[weight_matrix]
    
    # 处理细胞子集
    if cell_indices is not None:
        cell_indices = np.asarray(cell_indices)
        # 验证索引范围
        if cell_indices.max() >= adata.n_obs or cell_indices.min() < 0:
            raise ValueError(f"细胞索引超出范围（有效范围：0-{adata.n_obs-1}）")
        # 子集化权重矩阵（稀疏矩阵直接切片，避免密集转换）
        weight_data = weight_data[np.ix_(cell_indices, cell_indices)]
    
    # 构建libpysal权重对象（支持稀疏矩阵）
    if isinstance(weight_data, np.ndarray):
        w = W(weight_data)
    else:  # 稀疏矩阵（scipy.spmatrix）
        wsp = WSP(weight_data)
        w = wsp.to_W()
    
    return w

# -------------------- 基础Moran's I计算 --------------------
def _calculate_moran_i_w(expression_data: np.ndarray, weight_matrix: W) -> dict:
    r"""计算单个表达向量的全局 Moran's I。

    Moran's I 衡量空间自相关，公式:
        I = (n / ΣᵢΣⱼwᵢⱼ) · (ΣᵢΣⱼwᵢⱼ(xᵢ-x̄)(xⱼ-x̄)) / (Σᵢ(xᵢ-x̄)²)

    其中 wᵢⱼ 为空间权重（此处为 KNN 邻接矩阵）。

    Parameters
    ----------
    expression_data : ndarray, shape (n_cells,)
        基因表达向量。
    weight_matrix : W
        libpysal 空间权重矩阵。

    Returns
    -------
    result : dict
        - moran_i: Moran's I 统计量
        - expected_i: 零假设下的期望值
        - p_value_norm: 正态近似 p 值
        - p_value_sim: 置换检验 p 值（推荐）
    """
    if len(expression_data) == 0:
        raise ValueError("expression_data 不能为空！")
    if len(expression_data) != weight_matrix.n:
        raise ValueError(f"表达数据长度 ({len(expression_data)}) 与权重矩阵大小 ({weight_matrix.n}) 不匹配！")

    moran = esda.Moran(expression_data, weight_matrix)

    result = {
        'moran_i': round(moran.I, 4),
        'expected_i': round(moran.EI, 4),
        'p_value_norm': round(moran.p_norm, 4),
        'p_value_sim': round(moran.p_sim, 4),
    }
    return result

# -------------------- 单基因计算辅助函数 --------------------
def _calculate_moran_single_gene(adata, gene_info: tuple, w: W, cell_indices: Optional[np.ndarray],
                                layer: str = '') -> dict:
    """内部辅助函数：批量计算时调用，避免重复处理权重矩阵"""
    gene_name, gene_index = gene_info
    # 提取表达数据
    if cell_indices is None:
        cell_indices = slice(None)
    
    if layer != "":
        if layer in adata.layers:
            expr = adata.layers[layer][cell_indices, gene_index]
        else:
            raise ValueError(f"layer {layer} not found！")
    else:
        expr = adata.X[cell_indices, gene_index]
    
    expression_data = expr.toarray().flatten() if hasattr(expr, 'toarray') else expr.flatten()
    # 计算并返回结果
    result = _calculate_moran_i_w(expression_data, w)
    result.update({'gene_name':gene_name})
    return result

# -------------------- 批量Moran's I计算 --------------------
def calculate_moran_i(adata, gene_names: Optional[Union[List[str], str]] = None,
                     cell_indices: Optional[Union[List[int], np.ndarray]] = None,
                     weight_matrix: str = 'connectivities', layer: str = '',
                     n_jobs: int = 10, verbose: int = 0,
                     backend: str = 'loky') -> pd.DataFrame:
    """批量计算多个基因的空间自相关 (Moran's I)。

    使用 Joblib 并行计算，常用于筛选具有显著空间表达模式的基因。

    Parameters
    ----------
    adata : AnnData
        预处理后的 AnnData 对象。
    gene_names : list of str or str, optional
        要计算的基因名列表或单个基因名。默认为所有基因。
    cell_indices : list or ndarray, optional
        细胞子集索引。
    weight_matrix : str, default='connectivities'
        使用的空间权重矩阵。
    layer : str, default=''
        使用的表达矩阵层。空字符串表示 adata.X。
    n_jobs : int, default=10
        并行进程数。
    verbose : int, default=0
        Joblib 输出详细程度。
    backend : str, default='loky'
        Joblib 并行后端。

    Returns
    -------
    df_results : pd.DataFrame
        按 Moran's I 降序排列的结果表，包含:
        - gene_name: 基因名
        - moran_i, expected_i, p_value_norm, p_value_sim
    """
    # 1. 筛选有效基因
    if gene_names is not None:
        if isinstance(gene_names, str):
            # 若输入为单个字符串，转为长度为1的列表
            gene_names = [gene_names]       
        # 保留在adata.var_names中的基因
        valid_genes = [(name, adata.var_names.get_loc(name)) 
                      for name in gene_names if name in adata.var_names]
    else:
        valid_genes = [(name, idx) for idx, name in enumerate(adata.var_names)]
        
    if not valid_genes:
        raise ValueError("无有效基因可计算！请检查gene_names")
    
    # 2. 预计算权重矩阵（避免多基因重复计算，提升效率）
    w = _get_knn_w(adata, cell_indices, weight_matrix)
    
    # 3. 并行计算（多基因同时处理）
    para = Parallel(n_jobs=n_jobs, verbose=verbose, backend=backend)
    tasks = [delayed(_calculate_moran_single_gene)(adata, gene_info, w, cell_indices, layer) for gene_info in valid_genes]
    results = para(tasks)
    
    # 4. 整理结果DataFrame（添加显著性标记）
    df_results = pd.DataFrame(results)
    # 按Moran's I降序排序（优先看高正相关基因，与集群关联更强）
    df_results = df_results.sort_values('moran_i', ascending=False).reset_index(drop=True)
    
    return df_results