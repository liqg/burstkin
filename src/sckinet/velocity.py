# -*- coding: utf-8 -*-
"""爆发速度 (burst velocity) 推断。

根据 BP3 爆发参数 (kon/koff/ksyn) 与 kNN 平滑的 spliced/unspliced 计数
计算 per-gene velocity，并按 scVelo 风格的 HVG + R² + gamma 门控
选择 velocity genes（排除核糖体基因），输出 per-cell velocity 与方向一致性度量。

仅包含 burst velocity 本身所需的步骤 (平滑/公式/基因门控/coherence)。
scVelo 的 stream/velocity graph 等可视化在 notebook 中调用 scvelo 完成。

依赖 scvelo 计算 moments 平滑与 HVG (函数内懒加载，未安装时给出提示)。

主要函数:
    compute_burst_velocity  爆发速度计算与基因选择
    velocity_coherence      速度方向一致性度量 (cosine)

参考: scripts/gastrulation_e75_velocity.ipynb (已验证: 700 genes, coherence ~0.68)
"""
import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix
from typing import List, Tuple


# -------------------- 1. 内部工具 --------------------

def _as_dense(arr):
    """稀疏数组转稠密 ndarray (float64)。"""
    if hasattr(arr, "toarray"):
        return arr.toarray()
    return np.asarray(arr)


def _check_required(adata, spliced_key, unspliced_key):
    """校验必要输入；缺失时给出明确错误信息。"""
    need = ["kon", "koff", "ksyn", spliced_key, unspliced_key]
    missing = [k for k in need if k not in adata.layers]
    if missing:
        raise ValueError(
            "sckinet.velocity: missing required layers: "
            + ", ".join(missing)
            + " (run sckinet.predict and set spliced/unspliced layers)"
        )
    if "library_size" not in adata.obs and "counts" not in adata.layers:
        raise ValueError(
            "sckinet.velocity: obs['library_size'] or layers['counts'] required"
        )
    if "connectivities" not in adata.obsp and "X_pca" not in adata.obsm:
        print("  WARNING: no neighbors graph; will build one via PCA")


def _exclude_ribo(adata):
    """核糖体基因掩码 (RPS/RPL/MRPS/MRPL 前缀, 大小写不敏感)。"""
    gn = np.array([str(g).upper() for g in adata.var_names])
    return np.array([
        g.startswith("RPS") or g.startswith("RPL")
        or g.startswith("MRPS") or g.startswith("MRPL")
        for g in gn
    ])


def _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts):
    """复现 notebook 的 scVelo 共享 HVG 流程。

    在 total=spliced+unspliced 的临时 AnnData 上做
    filter_genes -> normalize_per_cell -> log1p -> highly_variable_genes(seurat)。

    Returns
    -------
    hvg : np.ndarray[bool]
        (n_vars,) 布尔掩码，与 adata.var_names 对齐。
    tmp : AnnData
        规范化后的临时对象（scvelo_overlap 复用它做 scVelo 独立选择）。
    """
    import scvelo as scv
    uns_raw = _as_dense(adata.layers["unspliced"])
    spl_raw = _as_dense(adata.layers["spliced"])
    total = spl_raw + uns_raw
    tmp = sc.AnnData(X=csr_matrix(total.astype(np.float32)))
    tmp.obs_names = adata.obs_names
    tmp.var_names = adata.var_names
    tmp.layers["spliced"] = csr_matrix(spl_raw.astype(np.float32))
    tmp.layers["unspliced"] = csr_matrix(uns_raw.astype(np.float32))
    # official scVelo preprocessing (0.3.4: filter_and_normalize 不 log、不支持 n_top_genes)
    scv.pp.filter_and_normalize(tmp, min_shared_counts=hvg_min_shared_counts)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_top_genes, flavor="seurat")
    hvg = np.zeros(adata.n_vars, dtype=bool)
    hvg[np.isin(adata.var_names, tmp.var_names[tmp.var["highly_variable"]])] = True
    return hvg, tmp


def _run_moments(adata, n_pcs, n_neighbors):
    """执行 scv.pp.moments，返回平滑后的 (uns_s, spl_s)。

    scv.pp.moments 会原地归一化 raw spliced/unspliced 层，且复用现有邻居图
    (仅当邻居数 < n_neighbors 时重建)。这里在调用前保存 raw 副本、调用后恢复，
    保证函数幂等、不污染输入层。
    """
    import scvelo as scv
    orig_s = adata.layers["spliced"].copy()
    orig_u = adata.layers["unspliced"].copy()
    if "connectivities" not in adata.obsp:
        sc.tl.pca(adata, n_comps=n_pcs)
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    scv.pp.moments(adata, n_pcs=n_pcs, n_neighbors=n_neighbors)
    uns_s = _as_dense(adata.layers["Mu"]).astype(np.float32)   # 平滑 unspliced
    spl_s = _as_dense(adata.layers["Ms"]).astype(np.float32)   # 平滑 spliced
    adata.layers["spliced"] = orig_s
    adata.layers["unspliced"] = orig_u
    return uns_s, spl_s


def _coherence_from(vb, adata):
    """方向一致性: z-score 后细胞速度向量与 kNN 邻域均值方向的余弦均值。"""
    vb = np.nan_to_num(vb).astype(np.float64)
    conn = adata.obsp["connectivities"]
    d = np.asarray(conn.sum(1)).ravel()
    d[d == 0] = 1.0
    W = conn.multiply(1.0 / d)
    z = (vb - vb.mean(axis=0)) / (vb.std(axis=0) + 1e-10)
    zs = W @ z
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-10)
    zsn = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-10)
    return float(np.mean((zn * zsn).sum(1)))


def _smooth_velocity_field(v, adata, w=0.5):
    """V2 速度场平滑：v_s = w·v + (1-w)·kNN 邻域均值（基因空间, connectivities 加权）。

    去涡流主药（见 burst-velocity-denoise）：杀亚邻域尺度逐基因残差符号翻转（涡流
    直接来源），不动宏观方向。v 为 (n_obs, n_vars) 稠密速度场；返回同形状 float32。
    """
    conn = adata.obsp["connectivities"].tocsr()
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    nbr_mean = conn @ v / deg[:, None]
    return (w * v + (1 - w) * nbr_mean).astype(np.float32)


# -------------------- 2. 爆发速度计算 --------------------

def compute_burst_velocity(adata, spliced_key="spliced", unspliced_key="unspliced",
                           n_neighbors=30, n_pcs=30, min_ratio_g=0.002, min_r2=0.01,
                           min_gamma=0.01, max_genes=700, exclude_ribosomal=True,
                           n_top_genes=2000, hvg_min_shared_counts=20,
                           field_smooth_w=0.5, verbose=True):
    """计算逐细胞-基因爆发速度并选择 velocity genes。

    依据 BP3 期望 ne = ksyn·pon·(lib/ts)·ratio_g 与 Beta-Poisson 方差
    Var[new] 对 kNN 平滑后的 unspliced 做标准化残差:
    v = (uns_s - ne) / sqrt(Var[new] + 1)

    基因选择 (scVelo 风格关键条件 + 上限):
        1) 共享 HVG (scVelo 2000 seurat)
        2) ratio_g > min_ratio_g
        3) 预测 R² > min_r2  (BP3 期望解释的 unspliced 方差)
        4) 方向 gamma > min_gamma  (平滑 unspliced~spliced 斜率, per-cell 归一化)
        5) spliced/unspliced 检出
        6) 排除核糖体基因 (可选)
        7) 最多保留 max_genes 个 (按跨细胞 std 排序)

    Parameters
    ----------
    adata : AnnData
        需含 layers['kon'|'koff'|'ksyn'] (sckinet.predict 输出)、
        layers[spliced_key]/[unspliced_key] (raw counts)、
        obs['library_size'] 或 layers['counts'] (preprocess_data 输出)、
        obsp['connectivities'] (可缺省, 缺省时自动建图)。
    spliced_key, unspliced_key : str
        raw spliced/unspliced 所在层名。
    n_neighbors, n_pcs : int
        仅在建邻居图时生效；已存在的 connectivities 会被复用 (与 notebook 一致)。
    min_ratio_g, min_r2, min_gamma : float
        ratio/R²/方向性阈值。
    max_genes : int
        保留的 velocity genes 上限。
    exclude_ribosomal : bool
        是否排除核糖体基因 (RPS/RPL/MRPS/MRPL)。
    n_top_genes, hvg_min_shared_counts : int
        scVelo 共享 HVG 参数。
    field_smooth_w : float
        V2 速度场平滑权重（0 关闭；0.5 默认：v_s=0.5·v+0.5·kNN 邻域均值，
        基因空间 connectivities 加权）。去涡流主药，杀亚邻域残差符号翻转。
    verbose : bool

    Returns
    -------
    adata : AnnData
        原地写入 layers['velocity'] (全基因空间, mask 外为 0)、
        var['velocity_genes'] (bool)、var['velocity_r2'|'velocity_gamma'|'velocity_std']、
        var['velocity_hvg'] (bool, scVelo 共享 HVG)、var['velocity_ratio_g']、
        obs['velocity'] (逐细胞平均速度)。
    """
    _check_required(adata, spliced_key, unspliced_key)
    if spliced_key != "spliced":
        adata.layers["spliced"] = adata.layers[spliced_key]
    if unspliced_key != "unspliced":
        adata.layers["unspliced"] = adata.layers[unspliced_key]

    # 1) 共享 HVG
    shared_hvg, _ = _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts)

    # 2) raw 检出门 (必须在 moments 前, 用原始计数; float32 足够, 降低大基因数内存)
    uns_raw = _as_dense(adata.layers["unspliced"]).astype(np.float32)
    spl_raw = _as_dense(adata.layers["spliced"]).astype(np.float32)
    det_u = (uns_raw > 0).any(axis=0)
    det_s = (spl_raw > 0).any(axis=0)

    # 3) kNN 平滑
    uns_s, spl_s = _run_moments(adata, n_pcs, n_neighbors)
    total_s = uns_s + spl_s
    ratio_g = uns_s.sum(axis=0) / (total_s.sum(axis=0) + 1e-10)

    # 4) burst velocity 公式
    kon = adata.layers["kon"]
    koff = adata.layers["koff"]
    ksyn = adata.layers["ksyn"]
    pon = kon / (kon + koff + 1e-10)
    if "library_size" in adata.obs:
        lib = _as_dense(adata.obs["library_size"].values[:, None])
    else:
        lib = _as_dense(adata.layers["counts"]).sum(axis=1, keepdims=True)
    ts = float(np.median(lib))
    flux = ksyn * pon * (lib / ts)
    ne = flux * ratio_g[np.newaxis, :]
    var_new = ne + ne ** 2 / (ratio_g[np.newaxis, :] + 1e-10) \
        * koff / (kon * (kon + koff + 1) + 1e-10)
    v_burst = (uns_s - ne) / np.sqrt(var_new + 1)

    # 5) scVelo 风格关键条件
    vg_mask = ratio_g > min_ratio_g
    ss_tot = ((uns_s - uns_s.mean(axis=0)) ** 2).sum(axis=0) + 1e-10
    ss_res = ((uns_s - ne) ** 2).sum(axis=0)
    r2_g = 1.0 - ss_res / ss_tot
    uns_n = uns_s / (uns_s.sum(axis=1, keepdims=True) + 1e-10)
    spl_n = spl_s / (spl_s.sum(axis=1, keepdims=True) + 1e-10)
    gamma_g = (spl_n * uns_n).sum(axis=0) / ((spl_n * spl_n).sum(axis=0) + 1e-10)
    velo_key = (r2_g > min_r2) & (gamma_g > min_gamma) & det_u & det_s
    excl = _exclude_ribo(adata) if exclude_ribosomal else np.zeros(adata.n_vars, bool)
    mask_v = shared_hvg & vg_mask & ~excl & velo_key

    # 6) cap ≤ max_genes (按跨细胞 std; 注意不能全局 argsort 否则会选到 -1)
    gvs = np.nanstd(v_burst, axis=0)
    gvs[~mask_v] = -1.0
    if mask_v.sum() > max_genes:
        _cand = np.where(mask_v)[0]
        _keep = _cand[np.argsort(gvs[_cand])[::-1][:max_genes]]
        mask_v = np.zeros(adata.n_vars, dtype=bool)
        mask_v[_keep] = True
        gvs[~mask_v] = -1.0

    # 7) 写出（写入前可选 V2 场平滑：对速度场做基因空间 kNN 混合）
    vh = np.nan_to_num(v_burst[:, mask_v], nan=0.0)
    v_full = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32)
    v_full[:, mask_v] = vh
    if field_smooth_w > 0:
        v_full = _smooth_velocity_field(v_full, adata, w=field_smooth_w)
    adata.layers["velocity"] = v_full
    adata.var["velocity_genes"] = mask_v
    adata.var["velocity_r2"] = r2_g
    adata.var["velocity_gamma"] = gamma_g
    adata.var["velocity_std"] = gvs
    adata.var["velocity_hvg"] = shared_hvg       # scVelo 共享 HVG (供 scVelo 独立选择)
    adata.var["velocity_ratio_g"] = ratio_g      # 平滑 unspliced 比例 (供诊断复用)
    if mask_v.sum() == 0:
        adata.obs["velocity"] = np.nan
        print("  WARNING: no velocity genes selected — loosen thresholds or check inputs")
        return adata
    vc = np.nanmean(v_full[:, mask_v], axis=1)   # 用平滑后场（与写入层一致）
    adata.obs["velocity"] = vc

    if verbose:
        coh = _coherence_from(v_full[:, mask_v], adata)
        print(f"burst velocity genes: {mask_v.sum()}  v>0: {(vc > 0).mean() * 100:.0f}%")
        print(f"  r2_g>{min_r2}: {(r2_g > min_r2).sum()}  "
              f"gamma_g>{min_gamma}: {(gamma_g > min_gamma).sum()}")
        print(f"  coherence: {coh:.4f} (field_smooth_w={field_smooth_w}, scVelo reference ~0.71)")
    return adata


# -------------------- 3. 方向一致性 --------------------

def velocity_coherence(adata, vkey="velocity"):
    """速度场方向一致性。

    计算 z-score 后逐细胞速度向量与其 kNN 邻域均值方向 (connectivities 加权)
    的余弦相似度均值。0 = 白噪声, 1 = 完全一致 (scVelo 约 0.71)。

    Parameters
    ----------
    adata : AnnData
        需含 layers[vkey]、obsp['connectivities']、var['velocity_genes']。
    vkey : str

    Returns
    -------
    float
    """
    if vkey not in adata.layers:
        raise ValueError(f"sckinet.velocity: missing layers['{vkey}']")
    if "connectivities" not in adata.obsp:
        raise ValueError("sckinet.velocity: missing obsp['connectivities']")
    if "velocity_genes" in adata.var:
        mask = adata.var["velocity_genes"].values
    else:
        mask = np.ones(adata.n_vars, dtype=bool)
    vb = _as_dense(adata.layers[vkey])[:, mask]
    return _coherence_from(vb, adata)

