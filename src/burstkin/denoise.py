# -*- coding: utf-8 -*-
"""Derived burst quantities and burst-model denoising.

The BP3 model has three per-cell rates ``kon``, ``koff`` and ``ksyn``.  The
public functions here turn them into the composite quantities used by the
paper:

* burst frequency ``F = kon * koff / (kon + koff)``
* burst size ``B = ksyn / koff``
* active-state probability ``pon = kon / (kon + koff)``
* model mean ``mu_norm = F * B = ksyn * pon`` (normalized scale)
* expected counts at the observed depth ``mu_count = mu_norm * lib / target_sum``
* synthesis flux ``flux = ksyn * pon * lib / target_sum``

Two depth conventions are used in the paper and are kept explicit here:

* ``mu_norm`` is the denoising / correlation / module value.  It is on the
  common library-size scale (the scale at which ``ksyn`` was estimated) and
  does not carry per-cell depth.
* ``mu_count`` (and ``flux``) add per-cell depth and are used when comparing
  with observed molecule counts (for example molecular cross-validation) or
  as the synthesis-flux velocity expectation.

All functions are pure with respect to their inputs unless ``write_layers`` is
requested.  Input layers may be dense or scipy sparse; outputs are dense
``float64`` arrays.
"""

import numpy as np
from scipy.sparse import issparse

__all__ = ["derived_parameters", "denoised_expression"]


_REQUIRED_LAYERS = ("kon", "koff", "ksyn")


def _resolve_gene_idx(adata, gene_idx):
    """Normalize ``gene_idx`` to integer positions and report whether it is all genes.

    Returns
    -------
    positions : ndarray of int
        Gene positions to select, in the order supplied.
    full : bool
        True when ``positions`` is exactly ``arange(adata.n_vars)``.  Layers can
        only be written back to AnnData when the full gene set is selected.
    """
    n_vars = int(adata.n_vars)
    if gene_idx is None:
        return np.arange(n_vars), True

    arr = np.asarray(gene_idx)
    if arr.ndim != 1:
        raise ValueError("gene_idx must be a 1D integer array or boolean mask")
    if arr.dtype == bool:
        if arr.size != n_vars:
            raise ValueError(
                f"boolean gene_idx has length {arr.size}, expected {n_vars}")
        pos = np.flatnonzero(arr)
    else:
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError("gene_idx must contain integer positions or booleans")
        pos = arr.astype(np.int64, copy=False)
        if pos.size and (pos.min() < 0 or pos.max() >= n_vars):
            raise IndexError(
                f"gene_idx out of range for {n_vars} genes "
                f"(min={pos.min()}, max={pos.max()})")
    full = pos.size == n_vars and np.array_equal(pos, np.arange(n_vars))
    return pos, full


def _layer_matrix(adata, key, gene_idx=None):
    """Return a layer as a dense float64 matrix, optionally selecting genes.

    Sparse layers are sliced (when a subset is requested) before densifying, so
    a small ``gene_idx`` does not densify the full matrix.
    """
    if key not in adata.layers:
        raise ValueError(
            f"missing required layer '{key}'; run burstkin.predict first")
    arr = adata.layers[key]
    if gene_idx is not None:
        arr = arr[:, gene_idx]
    if issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float64)


def _validate_param(name, arr):
    """Reject non-finite or non-positive kinetic parameters."""
    if not np.isfinite(arr).all():
        raise ValueError(f"layer '{name}' contains non-finite values")
    if (arr <= 0).any():
        raise ValueError(f"layer '{name}' must be strictly positive")


def _ensure_finite(name, arr):
    """Reject derived arrays that overflowed or produced NaNs."""
    if not np.isfinite(arr).all():
        raise ValueError(
            f"derived quantity '{name}' contains non-finite values; "
            "check the parameter layers and target_sum")


def _library_sizes(adata, library_size_key="library_size"):
    """Return per-cell library sizes from obs, falling back to summed counts."""
    if library_size_key in adata.obs:
        lib = np.asarray(adata.obs[library_size_key], dtype=np.float64).ravel()
        if lib.size != adata.n_obs:
            raise ValueError(
                f"obs['{library_size_key}'] has length {lib.size}, "
                f"expected {adata.n_obs}")
    elif "counts" in adata.layers:
        lib = np.asarray(adata.layers["counts"].sum(axis=1)).ravel().astype(np.float64)
    else:
        raise ValueError(
            f"obs['{library_size_key}'] or layers['counts'] is required "
            "to obtain library sizes")
    if not np.isfinite(lib).all():
        raise ValueError("library sizes contain non-finite values")
    if (lib <= 0).any():
        raise ValueError("library sizes must be strictly positive")
    return lib


def derived_parameters(adata, gene_idx=None, include_mu_norm=True):
    """Compute burst frequency, burst size and active-state probability.

    Parameters
    ----------
    adata : AnnData
        Must contain per-cell ``layers['kon']``, ``layers['koff']`` and
        ``layers['ksyn']`` (typically the output of :func:`burstkin.predict`).
    gene_idx : array-like of int or bool, optional
        Gene subset.  ``None`` selects all genes.  A boolean mask must have
        length ``adata.n_vars``.
    include_mu_norm : bool, default=True
        Also return ``mu_norm = F * B`` (equal to ``ksyn * pon``).

    Returns
    -------
    dict
        Arrays of shape ``(n_cells, n_selected_genes)``:

        ``F``
            Burst frequency ``kon * koff / (kon + koff)``.
        ``B``
            Burst size ``ksyn / koff``.
        ``pon``
            Active-state probability ``kon / (kon + koff)``.
        ``mu_norm``
            Model mean ``F * B`` when ``include_mu_norm=True``.

    Raises
    ------
    ValueError
        If a required layer is missing, an input is non-finite or
        non-positive, or ``gene_idx`` is invalid.
    """
    gene_idx, _ = _resolve_gene_idx(adata, gene_idx)
    kon = _layer_matrix(adata, "kon", gene_idx)
    koff = _layer_matrix(adata, "koff", gene_idx)
    ksyn = _layer_matrix(adata, "ksyn", gene_idx)
    for name, arr in zip(_REQUIRED_LAYERS, (kon, koff, ksyn)):
        _validate_param(name, arr)

    denom = kon + koff
    F = kon * koff / denom
    B = ksyn / koff
    pon = kon / denom

    out = {"F": F, "B": B, "pon": pon}
    if include_mu_norm:
        out["mu_norm"] = F * B
    for name, value in out.items():
        _ensure_finite(name, value)
    return out


def denoised_expression(adata, target_sum=None, library_size_key="library_size",
                        gene_idx=None, write_layers=False):
    """Burst-model denoised expression values.

    Parameters
    ----------
    adata : AnnData
        Must contain ``layers['kon'|'koff'|'ksyn']`` and either
        ``obs[library_size_key]`` or ``layers['counts']`` for depth.
    target_sum : float, optional
        Normalization target.  Defaults to the median library size.  This is
        the depth scale at which ``ksyn`` was estimated (``preprocess_data``
        normalizes to the median library size).
    library_size_key : str, default="library_size"
        Column of ``obs`` holding per-cell library sizes.  When absent, the
        row sums of ``layers['counts']`` are used.
    gene_idx : array-like of int or bool, optional
        Gene subset (see :func:`derived_parameters`).
    write_layers : bool, default=False
        Write ``layers['mu_norm']`` and ``layers['mu_count']`` into ``adata``.
        Only allowed when all genes are selected.

    Returns
    -------
    dict
        Dense ``float64`` arrays of shape ``(n_cells, n_selected_genes)``:

        ``mu_norm``
            Model mean on the normalized scale, ``F * B = ksyn * pon``.  This
            is the denoising value: no per-cell depth factor.
        ``mu_count``
            Expected counts at the observed depth,
            ``mu_norm * lib / target_sum``.
        ``pon``
            Active-state probability.
        ``flux``
            Synthesis flux, ``ksyn * pon * lib / target_sum``.  It equals
            ``mu_count`` by construction and is returned separately because
            it is the quantity used by burst velocity.

    Notes
    -----
    The functions in this module do not residualise depth.  For gene-gene
    correlation analyses on ``mu_norm``, the paper applies a depth residual
    (B-spline of ``log1p(lib)``) downstream; that step is intentionally not
    baked into the denoised value.
    """
    gene_idx, full = _resolve_gene_idx(adata, gene_idx)
    params = derived_parameters(adata, gene_idx=gene_idx, include_mu_norm=True)
    ksyn = _layer_matrix(adata, "ksyn", gene_idx)
    lib = _library_sizes(adata, library_size_key=library_size_key)

    if target_sum is None:
        target_sum = float(np.median(lib))
    target_sum = float(target_sum)
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be a finite positive number")

    scale = (lib / target_sum)[:, None]
    mu_norm = params["mu_norm"]
    mu_count = mu_norm * scale
    flux = ksyn * params["pon"] * scale
    _ensure_finite("mu_count", mu_count)
    _ensure_finite("flux", flux)

    if write_layers:
        if not full:
            raise ValueError(
                "write_layers=True requires all genes; "
                "layer shapes must match AnnData")
        adata.layers["mu_norm"] = mu_norm
        adata.layers["mu_count"] = mu_count

    return {
        "mu_norm": mu_norm,
        "mu_count": mu_count,
        "pon": params["pon"],
        "flux": flux,
    }
