# -*- coding: utf-8 -*-
"""One-call BurstKin velocity pipeline.

This is a convenience wrapper around the modular steps:

    build_graph -> train -> predict -> burst_velocity
                -> optional velocity_graph / velocity_embedding

The wrapper does not change any defaults of the underlying functions; it only
wires them together and records the run configuration in
``adata.uns['burstkin_pipeline']``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .graph import build_graph
from .predict import predict
from .train import train
from .utils import set_global_seed
from .velocity import (burst_velocity, velocity_embedding, velocity_graph)


def _effective_threads(n_threads):
    """Do not exceed the numba thread cap configured for this process."""
    try:
        import numba
        cap = int(numba.config.NUMBA_NUM_THREADS)
        return max(1, min(int(n_threads), cap))
    except Exception:
        return max(1, int(n_threads))


def _matrix_to_csr(x, name):
    if hasattr(x, "tocsr"):
        mat = x.tocsr()
    else:
        mat = sp.csr_matrix(np.asarray(x))
    if not np.isfinite(mat.data).all():
        raise ValueError(f"{name} contains non-finite values")
    if mat.data.size and np.any(mat.data < 0):
        raise ValueError(f"{name} contains negative counts")
    if mat.data.size and np.abs(mat.data - np.rint(mat.data)).max() > 0:
        raise ValueError(f"{name} must contain integer counts")
    return mat.astype(np.float32)


def _resolve_input(
    data,
    unspliced,
    *,
    spliced_key,
    unspliced_key,
    var_names,
    obs_names,
    copy,
):
    """Return an AnnData with raw ``spliced``/``unspliced`` layers."""
    if isinstance(data, AnnData):
        if unspliced is not None:
            raise ValueError(
                "pass either an AnnData or two count matrices, not both")
        a = data.copy() if copy else data
        for key in (spliced_key, unspliced_key):
            if key not in a.layers:
                raise ValueError(f"AnnData is missing layers[{key!r}]")
        return a
    if unspliced is None:
        raise ValueError("unspliced is required when data is a matrix")
    S = _matrix_to_csr(data, "spliced")
    U = _matrix_to_csr(unspliced, "unspliced")
    if S.shape != U.shape:
        raise ValueError(f"S/U shape mismatch: {S.shape} vs {U.shape}")
    n_cells, n_genes = S.shape
    if var_names is None:
        var_names = [f"gene_{i}" for i in range(n_genes)]
    if obs_names is None:
        obs_names = [f"cell_{i}" for i in range(n_cells)]
    var_names = [str(x) for x in var_names]
    obs_names = [str(x) for x in obs_names]
    if len(var_names) != n_genes or len(obs_names) != n_cells:
        raise ValueError(
            "name lengths do not match matrix shape: "
            f"var_names={len(var_names)} vs genes={n_genes}, "
            f"obs_names={len(obs_names)} vs cells={n_cells}; "
            "the matrix must be cells x genes")
    a = AnnData(X=(S + U).tocsr())
    a.obs_names = obs_names
    a.var_names = var_names
    a.layers[spliced_key] = S
    a.layers[unspliced_key] = U
    return a


def run_velocity_pipeline(
    data,
    unspliced=None,
    *,
    spliced_key="spliced",
    unspliced_key="unspliced",
    var_names=None,
    obs_names=None,
    copy=False,
    # graph
    method="exact",
    n_top_genes: Optional[int] = 2000,
    n_pca=50,
    feature_n_neighbors=200,
    velocity_n_neighbors=30,
    connectivities=None,
    distances=None,
    feature_indices=None,
    feature_distances=None,
    velocity_indices=None,
    velocity_distances=None,
    x_pca=None,
    x_umap=None,
    neighbors=None,
    compute_umap=True,
    # training
    model_name="NB2D",
    max_epochs=600,
    min_epochs=0,
    lr=3e-3,
    n_genes=200,
    n_cells=200,
    gpu_batch_size=16384,
    l2_lambda=1e-4,
    smooth_lambda=1e-4,
    min_pcnt=0.02,
    min_nonzero_rate=0.01,
    dropout_rate=0.0,
    feature_extractor="v3",
    device=None,
    deterministic=True,
    # velocity
    moment_norm="per_layer",
    min_shared_counts=20,
    min_r2=0.01,
    min_gamma=0.01,
    max_genes=4000,
    exclude_ribo=False,
    field_smooth_w=0.5,
    libsize_correction=False,
    # evaluation helpers
    compute_velocity_graph=True,
    compute_velocity_embedding=True,
    # misc
    seed=0,
    n_threads=16,
    verbose=True,
    return_model=False,
):
    """Run the complete BurstKin velocity pipeline from raw S/U counts.

    Parameters
    ----------
    data
        AnnData with raw ``layers[spliced_key]`` / ``layers[unspliced_key]``,
        or a cells x genes spliced count matrix.
    unspliced
        Cells x genes unspliced count matrix, required when ``data`` is a
        matrix.
    var_names, obs_names
        Gene/cell names for matrix input.  Defaults to stable names.
    copy
        Copy an AnnData input instead of modifying it in place.
    method
        Graph construction mode passed to :func:`build_graph`: ``"exact"``,
        ``"scanpy"`` or ``"precomputed"``.
    n_top_genes, n_pca
        HVG count (PCA only) and PCA dimension.
    feature_n_neighbors, velocity_n_neighbors
        Training-feature kNN and velocity/moments kNN.
    connectivities, distances, feature_indices, feature_distances,
    velocity_indices, velocity_distances, x_pca, x_umap, neighbors
        Optional precomputed inputs; see :func:`build_graph`.
    compute_umap
        Compute UMAP when ``x_umap`` is not supplied.
    model_name
        ``"NB2D"`` or ``"BP3R"``.
    max_epochs, min_epochs, lr, n_genes, n_cells, gpu_batch_size,
    l2_lambda, smooth_lambda, min_pcnt, min_nonzero_rate, dropout_rate,
    feature_extractor, device
        Passed to :func:`train`.
    deterministic
        Set PyTorch deterministic algorithms and cuDNN flags.  For strict CUDA
        reproducibility set ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` before importing
        torch.
    moment_norm, min_shared_counts, min_r2, min_gamma, max_genes,
    exclude_ribo, field_smooth_w, libsize_correction
        Passed to :func:`burst_velocity`.
    compute_velocity_graph, compute_velocity_embedding
        Also build ``uns['velocity_graph']`` and, when a UMAP exists,
        ``obsm['velocity_umap']``.
    seed, n_threads
        Seed and prediction thread count.
    verbose
        Print progress.
    return_model
        Return ``(adata, model)`` instead of only ``adata``.

    Returns
    -------
    AnnData
        The processed object with ``layers['velocity']``,
        ``var['velocity_genes']``, graph/embedding and run metadata.
    """
    set_global_seed(int(seed))
    if deterministic:
        import torch
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    a = _resolve_input(
        data, unspliced, spliced_key=spliced_key,
        unspliced_key=unspliced_key, var_names=var_names,
        obs_names=obs_names, copy=copy)

    a = build_graph(
        a, method=method, n_top_genes=n_top_genes, n_pca=n_pca,
        feature_n_neighbors=feature_n_neighbors,
        velocity_n_neighbors=velocity_n_neighbors,
        connectivities=connectivities, distances=distances,
        feature_indices=feature_indices,
        feature_distances=feature_distances,
        velocity_indices=velocity_indices,
        velocity_distances=velocity_distances,
        x_pca=x_pca, x_umap=x_umap, neighbors=neighbors,
        compute_umap=compute_umap, random_state=int(seed),
        verbose=verbose)

    model = train(
        a, model_name=model_name, max_epochs=int(max_epochs),
        min_epochs=int(min_epochs), lr=float(lr), n_genes=int(n_genes),
        n_cells=int(n_cells), gpu_batch_size=int(gpu_batch_size),
        l2_lambda=float(l2_lambda), smooth_lambda=float(smooth_lambda),
        min_pcnt=float(min_pcnt), min_nonzero_rate=float(min_nonzero_rate),
        dropout_rate=float(dropout_rate),
        feature_extractor=feature_extractor, device=device,
        print_loss=bool(verbose))
    a = predict(
        a, model, all_genes=np.arange(a.n_vars), use_fast=True,
        fast_threads=_effective_threads(n_threads))
    a = burst_velocity(
        a, model_family=model_name, graph_key="connectivities",
        moment_norm=moment_norm, min_shared_counts=min_shared_counts,
        min_r2=min_r2, min_gamma=min_gamma, max_genes=max_genes,
        exclude_ribo=exclude_ribo, field_smooth_w=field_smooth_w,
        libsize_correction=libsize_correction, verbose=verbose)

    if compute_velocity_graph:
        velocity_graph(a, graph_key="connectivities")
    if compute_velocity_embedding:
        if "X_umap" in a.obsm:
            velocity_embedding(a, basis="umap")
        elif verbose:
            print("[run_velocity_pipeline] no X_umap; skipping "
                  "velocity_embedding")

    a.uns["burstkin_pipeline"] = dict(
        model=model_name,
        graph_method=method,
        n_top_genes=n_top_genes,
        n_pca=n_pca,
        feature_n_neighbors=feature_n_neighbors,
        velocity_n_neighbors=velocity_n_neighbors,
        max_epochs=int(max_epochs),
        min_pcnt=float(min_pcnt),
        moment_norm=moment_norm,
        min_shared_counts=min_shared_counts,
        min_r2=float(min_r2),
        min_gamma=float(min_gamma),
        max_genes=max_genes,
        field_smooth_w=float(field_smooth_w),
        libsize_correction=bool(libsize_correction),
        seed=int(seed),
        deterministic=bool(deterministic),
    )
    if return_model:
        return a, model
    return a
