# -*- coding: utf-8 -*-
import os
import math
import gc
import numpy as np
import torch
import numba as nb
from joblib import Parallel, delayed

from .features import (PointFeatureExtractor, get_feature_extractor,
                       feature_name_from_extractor, feature_name_from_input_dim)

# All supported predictor architectures use the block-wise fast path unless
# the caller explicitly opts out with ``use_fast=False``.
DEFAULT_USE_FAST = True


# -------------------- 0. Feature-set resolution --------------------
def _resolve_feature_extractor(model_obj, feature_extractor_cls=None):
    """Resolve which feature extractor to use for prediction.

    Precedence: explicit argument > checkpoint metadata (``feature_name``) >
    model input dimension (26 -> V1, 31 -> V3).  Legacy checkpoints therefore
    keep using V1, while new BP3D checkpoints automatically use V3.
    """
    model = getattr(model_obj, "model", model_obj)
    if feature_extractor_cls is not None:
        extractor_cls = get_feature_extractor(feature_extractor_cls)
    else:
        feature_name = getattr(model_obj, "feature_name", None)
        if feature_name is None:
            feature_name = getattr(model, "feature_name", None)
        if feature_name is not None:
            extractor_cls = get_feature_extractor(feature_name)
        else:
            model_dim = getattr(model, "input_dim", None)
            if model_dim is None:
                extractor_cls = PointFeatureExtractor
            else:
                extractor_cls = get_feature_extractor(
                    feature_name_from_input_dim(model_dim))

    ext_dim = getattr(extractor_cls, "n_features", None)
    model_dim = getattr(model, "input_dim", None)
    if ext_dim is not None and model_dim is not None and int(ext_dim) != int(model_dim):
        raise ValueError(
            f"Feature extractor {feature_name_from_extractor(extractor_cls)!r} "
            f"produces {ext_dim} dims but model expects {model_dim}.")
    return extractor_cls


# -------------------- 1. Child-process task function --------------------
def _predict_gene_chunk_task(adata_ref, gene_indices, model_cpu, param_names,
                             has_zero_inflation, batch_size, num_threads,
                             feature_extractor_cls=PointFeatureExtractor):
    """Predict parameters for one group of genes in a single process.

    Parameters
    ----------
    adata_ref : AnnData
        Reference data (contains dense_expr and neighbor information).
    gene_indices : list or ndarray
        List of gene indices handled by the current process.
    model_cpu : nn.Module
        Prediction model moved to CPU (eval mode).
    param_names : tuple of str
        Kinetic parameter names in output-column order (``kon/koff/ksyn`` for
        the BP3 family, ``r/b`` for the NB2 family).
    has_zero_inflation : bool
        Whether the model appends a gate logit that should be saved as ``zi_pi``.
    batch_size : int
        Number of cells processed per batch.
    num_threads : int
        Number of threads allocated to Numba.

    Returns
    -------
    chunk_results : list of dict
        Each element contains ``gene_idx`` and one (n_cells,) array per output
        layer. Kinetic parameters are returned on the linear scale; ``zi_pi``
        is the sigmoid of the gate logit.
    """
    # Explicitly limit the number of Numba threads as configured
    nb.set_num_threads(num_threads)

    # Locally initialize the extractor (V1: 26 dims, V3: 31 dims).
    if feature_extractor_cls is None:
        feature_extractor_cls = PointFeatureExtractor
    extractor = feature_extractor_cls(adata_ref)
    ext_dim = getattr(extractor, "n_features", None)
    model_dim = getattr(model_cpu, "input_dim", None)
    if ext_dim is not None and model_dim is not None and int(ext_dim) != int(model_dim):
        raise ValueError(
            f"Feature extractor produces {ext_dim} dims but model expects "
            f"{model_dim}.")

    n_cells = adata_ref.n_obs
    chunk_results = []
    layer_names = list(param_names) + (["zi_pi"] if has_zero_inflation else [])

    with torch.no_grad():
        for g_idx in gene_indices:
            buffers = {name: np.zeros(n_cells, dtype=np.float32) - 1
                       for name in layer_names}

            for start in range(0, n_cells, batch_size):
                end = min(start + batch_size, n_cells)
                curr_batch = np.arange(start, end)
                feat_t = extractor.extract(curr_batch, np.full(len(curr_batch), g_idx))
                outputs = model_cpu(feat_t).detach().cpu().numpy()

                for col, name in enumerate(param_names):
                    buffers[name][start:end] = np.exp(outputs[:, col])
                if has_zero_inflation:
                    gate = outputs[:, len(param_names)]
                    buffers["zi_pi"][start:end] = 1.0 / (1.0 + np.exp(-gate))

            result = {"gene_idx": int(g_idx)}
            result.update(buffers)
            chunk_results.append(result)

    return chunk_results

# -------------------- 2. Unified prediction entry point --------------------
def predict(adata, model_obj, all_genes=None, n_jobs=None, batch_size=16384,
            feature_extractor_cls=None, use_fast=DEFAULT_USE_FAST,
            fast_block=64, fast_threads=None):
    """Predict burst parameters for all genes/cells and store them in adata.layers.

    Uses a two-level parallel strategy:
    - Numba thread-level parallelism (cells within each gene)
    - Joblib multi-process parallelism (across genes)
    Core allocation: threads_per_gene = ceil(n_cells/1000), n_jobs = total_cores / threads_per_gene

    Parameters
    ----------
    adata : AnnData
        Preprocessed data.
    model_obj : sckModel
        Trained model object.
    all_genes : list or ndarray, optional
        List of gene indices to predict; defaults to all genes.
    n_jobs : int, optional
        Number of Joblib parallel processes. If None, computed automatically from CPU core count.
    batch_size : int, default=16384
        Number of cells per inference batch.
    feature_extractor_cls : {"v1", "v3"} or extractor class, optional
        Feature set used at inference.  If omitted it is taken from the
        checkpoint metadata (``model_obj.feature_name``) or inferred from the
        model input dimension (26 -> V1, 31 -> V3).  This keeps legacy BP3
        checkpoints on V1 and routes BP3D checkpoints to V3 automatically.
    use_fast : bool, default=True
        Use the block-wise fused kernel (:mod:`burstkin.fast_predict`).  The
        fast path is the default for all five supported models (BP3K, BP3D,
        BP3R, NB2D, NB2R) with V1 (26) or V3 (31) features and
        ``hidden_dim=32``.  Other models, custom feature dimensions or
        missing KNN layers fall back to the gene-parallel path with a printed
        reason (see ``fast_predict.support_status``).  The feature extractor
        follows the same precedence as the production path (explicit >
        checkpoint metadata > input dimension).
    fast_block : int, default=64
        Genes per tile in the fast path.
    fast_threads : int, optional
        Numba threads for the fast path (default: half the logical CPUs).

    Returns
    -------
    adata : AnnData
        adata with model-specific parameter layers added:

        - BP3K/BP3D/BP3R: ``kon``, ``koff``, ``ksyn``
        - NB2D/NB2R: ``r``, ``b``

        For the BP3 variants, burst frequency = (kon * koff) /
        (kon + koff) and burst size = ksyn / koff.  For BP3D these are
        analytically identical to the head's F and B outputs; BP3R
        reconstructs the same rates from mean/ratio axes.  For NB2D/NB2R,
        the likelihood uses mean = r * b * lib / target_sum and
        variance = mean + mean^2 / r; r and b are reported under their own
        parameterisation and should not be equated to BP3's kon/koff/ksyn.
    """
    feature_extractor_cls = _resolve_feature_extractor(
        model_obj, feature_extractor_cls)

    if use_fast:
        from .fast_predict import support_status, predict_fast
        supported, reason = support_status(
            adata, model_obj, feature_extractor_cls)
        if supported:
            out = predict_fast(adata, model_obj, all_genes=all_genes,
                               block=fast_block, n_threads=fast_threads,
                               feature_extractor_cls=feature_extractor_cls)
            for key, mat in out.items():
                adata.layers[key] = mat
            _add_dropout_layer(adata, model_obj)
            print("--- Prediction complete ---")
            return adata
        print(f"[predict] fast path not applicable: {reason}; "
              "using gene-parallel path")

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
    param_names = tuple(getattr(model_obj.model, "param_names", ("kon", "koff", "ksyn")))
    has_zero_inflation = bool(getattr(model_obj.model, "has_zero_inflation", False))

    chunk_size = max(1, len(all_genes) // (n_jobs * 2))
    gene_chunks = [all_genes[i:i + chunk_size] for i in range(0, len(all_genes), chunk_size)]

    results_nested = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_predict_gene_chunk_task)(
            adata, chunk, model_cpu, param_names, has_zero_inflation,
            batch_size, threads_per_gene, feature_extractor_cls
        ) for chunk in gene_chunks
    )

    flat_results = [item for sublist in results_nested for item in sublist]

    layer_names = list(param_names) + (["zi_pi"] if has_zero_inflation else [])
    for key in layer_names:
        full_mat = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32) - 1
        for r in flat_results:
            full_mat[:, r["gene_idx"]] = r[key]
        adata.layers[key] = full_mat

    _add_dropout_layer(adata, model_obj)

    print(f"--- Prediction complete ---")
    return adata


def _add_dropout_layer(adata, model_obj):
    """Append the optional dropout-probability layer (BP3 dropout path)."""
    dr = getattr(model_obj, "dropout_rate", 0)
    if dr == 0:
        return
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

