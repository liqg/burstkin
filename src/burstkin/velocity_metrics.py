# -*- coding: utf-8 -*-
"""Velocity evaluation metrics.

The formulas follow the unitvelo / DeepVelo implementations used in the
velocity benchmark, with additional validation and neighbour handling:

* :func:`cross_boundary_correctness` (CBDir)
* :func:`inner_cluster_coh` (ICCoh)
* :func:`velocity_consistency`

Two cluster-level direction metrics work on a source x target transition or
direction matrix:

* :func:`lineage_consistency`
* :func:`top_target_accuracy`

A transition matrix can be a :class:`pandas.DataFrame` (source x target) or a
2D array plus index labels.  Rows are normalized to sum to one before scoring,
so the input may be raw transition weights or an already row-normalized
direction matrix.
"""

import numpy as np
import pandas as pd
from scipy.sparse import issparse

__all__ = [
    "cross_boundary_correctness",
    "inner_cluster_coh",
    "velocity_consistency",
    "lineage_consistency",
    "top_target_accuracy",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _dense_layer(adata, key):
    """Return a dense float64 layer."""
    if key not in adata.layers:
        raise ValueError(f"missing layer '{key}'")
    arr = adata.layers[key]
    if issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float64)


def _pad_neighbor_array(idx):
    """Convert a ragged/object neighbour array to a padded 2D integer array."""
    if isinstance(idx, np.ndarray) and idx.dtype != object:
        return np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return np.empty((0, 0), dtype=np.int64)
    width = max((len(np.asarray(x)) for x in idx), default=0)
    out = np.full((len(idx), width), -1, dtype=np.int64)
    for i, x in enumerate(idx):
        x = np.asarray(x, dtype=np.int64)
        out[i, :x.size] = x
    return out


def _neighbor_indices(adata, k=None):
    """Return per-cell neighbour index arrays.

    Preference order: ``uns['burstkin_neighbor_indices']`` (exact 30-NN),
    then ``uns['neighbors']['indices']`` (scanpy/scVelo), then the
    ``obsp['distances']`` rows ordered by increasing distance, then
    ``obsp['connectivities']`` rows ordered by decreasing weight.  Invalid,
    self and duplicate entries are removed.  Padded values (for example -1 or
    0-padding from scVelo) are handled safely.
    """
    n_obs = adata.n_obs
    idx = None
    if "burstkin_neighbor_indices" in adata.uns:
        idx = _pad_neighbor_array(adata.uns["burstkin_neighbor_indices"])
    elif "neighbors" in adata.uns and "indices" in adata.uns["neighbors"]:
        idx = _pad_neighbor_array(adata.uns["neighbors"]["indices"])
    elif "distances" in adata.obsp:
        D = adata.obsp["distances"].tocsr()
        idx = np.full((n_obs, min(k or 30, n_obs - 1)), -1, dtype=np.int64)
        for i in range(n_obs):
            lo, hi = D.indptr[i], D.indptr[i + 1]
            cols, vals = D.indices[lo:hi], D.data[lo:hi]
            order = np.argsort(vals, kind="stable")
            take = order[:idx.shape[1]]
            idx[i, :take.size] = cols[take]
    elif "connectivities" in adata.obsp:
        C = adata.obsp["connectivities"].tocsr()
        idx = np.full((n_obs, min(k or 30, n_obs - 1)), -1, dtype=np.int64)
        for i in range(n_obs):
            lo, hi = C.indptr[i], C.indptr[i + 1]
            cols, vals = C.indices[lo:hi], C.data[lo:hi]
            order = np.argsort(-vals, kind="stable")
            take = order[:idx.shape[1]]
            idx[i, :take.size] = cols[take]
    else:
        raise ValueError(
            "neighbour graph required: provide uns['neighbors']['indices'], "
            "obsp['distances'] or obsp['connectivities']")

    out = []
    for i in range(n_obs):
        row = idx[i]
        row = row[(row >= 0) & (row < n_obs) & (row != i)]
        # Remove duplicates while preserving the first (nearest) occurrence.
        _, pos = np.unique(row, return_index=True)
        out.append(row[np.sort(pos)])
    return out


def _velocity_embedding(adata, velocity_key, embedding_key, velocity_embedding_key):
    """Locate the velocity embedding in ``adata.obsm``.

    Tries the explicit key, the scVelo convention ``<velocity_key>_<basis>``,
    the generic ``velocity_embedding`` key and any key that starts with the
    velocity key.  Raises a clear error when no candidate exists.
    """
    if velocity_embedding_key is not None:
        if velocity_embedding_key not in adata.obsm:
            raise ValueError(
                f"velocity embedding '{velocity_embedding_key}' not in obsm")
        key = velocity_embedding_key
    else:
        basis = embedding_key[2:] if embedding_key.startswith("X_") else embedding_key
        candidates = [
            f"{velocity_key}_{basis}",
            f"{velocity_key}_umap",
            "velocity_embedding",
        ]
        candidates += [k for k in adata.obsm if k.startswith(velocity_key)]
        key = next((k for k in candidates if k in adata.obsm), None)
        if key is None:
            raise ValueError(
                "velocity embedding not found in obsm; pass "
                "velocity_embedding_key=... (tried: "
                + ", ".join(dict.fromkeys(candidates)) + ")")
    emb = np.asarray(adata.obsm[key], dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != adata.n_obs:
        raise ValueError(f"velocity embedding '{key}' has shape {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError(f"velocity embedding '{key}' contains non-finite values")
    return emb


def _edge_list(edges):
    """Normalize one edge or a sequence of edges to a list of pairs."""
    if isinstance(edges, tuple) and len(edges) == 2 and \
            not isinstance(edges[0], (tuple, list, np.ndarray)):
        return [edges]
    edges = list(edges)
    if len(edges) == 2 and not isinstance(edges[0], (tuple, list, np.ndarray)):
        # A bare two-element array such as np.array(["A", "B"]).
        return [tuple(edges)]
    return edges


def _cosine_rows(diff, vec):
    """Row-wise cosine similarity between displacements and one vector."""
    vec = np.asarray(vec, dtype=np.float64).ravel()
    dnorm = np.linalg.norm(diff, axis=1)
    vnorm = np.linalg.norm(vec)
    if vnorm == 0:
        return np.zeros(diff.shape[0], dtype=np.float64)
    denom = dnorm * vnorm
    out = np.zeros(diff.shape[0], dtype=np.float64)
    nz = denom > 0
    out[nz] = (diff[nz] @ vec) / denom[nz]
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------
# per-cell velocity metrics
# ---------------------------------------------------------------------------

def cross_boundary_correctness(adata, cluster_key, velocity_key, edges,
                               embedding_key="X_umap",
                               velocity_embedding_key=None, return_raw=False):
    """Cross-Boundary Direction Correctness (CBDir, unitvelo formula).

    For each cluster edge ``u -> v``, each cell in ``u`` is scored by the mean
    cosine similarity between its velocity embedding and the displacements to
    its neighbours that belong to ``v``.  Cells without a ``v`` neighbour are
    skipped.  The dataset score is the mean over edges.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[cluster_key]``, ``obsm[embedding_key]`` and a
        velocity embedding (see ``velocity_embedding_key``).  A neighbour
        graph is read from ``uns['neighbors']['indices']`` when available,
        otherwise from ``obsp['distances']`` or ``obsp['connectivities']``.
    cluster_key : str
        Cluster label column.
    velocity_key : str
        Name of the velocity layer; also the prefix of the default velocity
        embedding key.
    edges : sequence of (str, str)
        Directed cluster edges to score.
    embedding_key : str, default="X_umap"
        Expression embedding in ``obsm``.
    velocity_embedding_key : str, optional
        Explicit ``obsm`` key for the velocity embedding.  Defaults to
        ``<velocity_key>_<basis>`` (for example ``velocity_umap``), then
        ``velocity_embedding``.
    return_raw : bool, default=False
        If True, return only the per-edge dictionaries of per-cell scores.
        Otherwise return ``(scores, mean_score)``.

    Returns
    -------
    dict or tuple
        ``scores`` maps each edge to the mean per-cell CBDir.  Raw mode maps
        each edge to the list of per-cell scores.  Edges with no boundary
        neighbours are kept with ``NaN`` in the summary.
    """
    if embedding_key not in adata.obsm:
        raise ValueError(f"expression embedding '{embedding_key}' not in obsm")
    if cluster_key not in adata.obs:
        raise ValueError(f"cluster key '{cluster_key}' not in obs")
    x_emb = np.asarray(adata.obsm[embedding_key], dtype=np.float64)
    v_emb = _velocity_embedding(adata, velocity_key, embedding_key,
                                velocity_embedding_key)
    clusters = np.asarray(adata.obs[cluster_key].astype(str))
    nbrs = _neighbor_indices(adata)
    edges = _edge_list(edges)
    if not edges:
        raise ValueError("edges must contain at least one (source, target) pair")

    scores, all_scores = {}, {}
    for u, v in edges:
        u, v = str(u), str(v)
        sel = np.flatnonzero(clusters == u)
        type_score = []
        for i in sel:
            nodes = nbrs[i]
            nodes = nodes[clusters[nodes] == v]
            if nodes.size == 0:
                continue
            diff = x_emb[nodes] - x_emb[i]
            type_score.append(float(np.mean(_cosine_rows(diff, v_emb[i]))))
        all_scores[(u, v)] = type_score
        scores[(u, v)] = float(np.mean(type_score)) if type_score else float("nan")

    if return_raw:
        return all_scores
    vals = [s for s in scores.values() if np.isfinite(s)]
    mean_score = float(np.mean(vals)) if vals else float("nan")
    return scores, mean_score


def inner_cluster_coh(adata, cluster_key, velocity_key, return_raw=False):
    """In-Cluster Coherence (ICCoh, unitvelo formula).

    For each cluster, each cell's velocity is compared (cosine) with the
    velocities of its same-cluster neighbours.  The score is the mean over
    cluster means.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[cluster_key]``, ``layers[velocity_key]`` and a
        neighbour graph (see :func:`cross_boundary_correctness`).
    cluster_key : str
    velocity_key : str
    return_raw : bool, default=False
        If True, return per-cluster lists of per-cell scores.  Otherwise
        return ``(scores, mean_score)``.

    Returns
    -------
    dict or tuple
    """
    if cluster_key not in adata.obs:
        raise ValueError(f"cluster key '{cluster_key}' not in obs")
    velocities = np.nan_to_num(_dense_layer(adata, velocity_key))
    clusters = np.asarray(adata.obs[cluster_key].astype(str))
    nbrs = _neighbor_indices(adata)

    scores, all_scores = {}, {}
    for cat in np.unique(clusters):
        sel = np.flatnonzero(clusters == cat)
        cat_score = []
        for i in sel:
            nodes = nbrs[i]
            nodes = nodes[clusters[nodes] == cat]
            if nodes.size == 0:
                continue
            cat_score.append(float(np.mean(_cosine_rows(
                velocities[nodes], velocities[i]))))
        all_scores[cat] = cat_score
        scores[cat] = float(np.mean(cat_score)) if cat_score else float("nan")

    if return_raw:
        return all_scores
    vals = [s for s in scores.values() if np.isfinite(s)]
    mean_score = float(np.mean(vals)) if vals else float("nan")
    return scores, mean_score


def velocity_consistency(adata, velocity_key="velocity", scope_key="clusters"):
    """Per-cell cosine of velocity to its same-scope mean velocity.

    DeepVelo ``velocity_confidence`` with ``method='cosine'``: within each
    cluster, cosine similarity between a cell's velocity and the mean velocity
    direction of that cluster.

    Parameters
    ----------
    adata : AnnData
    velocity_key : str, default="velocity"
        Layer holding the velocity field.
    scope_key : str, default="clusters"
        ``obs`` column defining the scope (cluster).

    Returns
    -------
    ndarray, shape (n_obs,)
        Per-cell consistency in ``[-1, 1]``.
    """
    if scope_key not in adata.obs:
        raise ValueError(f"scope key '{scope_key}' not in obs")
    V = np.nan_to_num(_dense_layer(adata, velocity_key))
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    cl = np.asarray(adata.obs[scope_key].astype(str))
    out = np.zeros(adata.n_obs, dtype=np.float64)
    for c in np.unique(cl):
        m = Vn[cl == c].mean(axis=0)
        norm = np.linalg.norm(m)
        if norm > 0:
            m = m / norm
        out[cl == c] = Vn[cl == c] @ m
    return out


# ---------------------------------------------------------------------------
# lineage direction metrics
# ---------------------------------------------------------------------------

def _transition_frame(transition_matrix, index=None, columns=None,
                      index_labels=None, column_labels=None, labels=None):
    """Return a validated float DataFrame (source x target).

    ``index_labels`` / ``column_labels`` are accepted as aliases for
    ``index`` / ``columns`` to make array calls readable.  ``labels`` sets
    both when neither is supplied.
    """
    if index is None:
        index = index_labels if index_labels is not None else labels
    if columns is None:
        columns = column_labels if column_labels is not None else labels
    if isinstance(transition_matrix, pd.DataFrame):
        df = transition_matrix.astype(float)
        if index is not None or columns is not None:
            df = df.reindex(index=index, columns=columns)
    else:
        arr = np.asarray(transition_matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("transition_matrix must be a 2D array or DataFrame")
        if index is None:
            raise ValueError(
                "index labels are required when transition_matrix is an array")
        index = list(index)
        columns = list(columns) if columns is not None else list(index)
        if len(index) != arr.shape[0] or len(columns) != arr.shape[1]:
            raise ValueError(
                f"label lengths ({len(index)}, {len(columns)}) do not match "
                f"matrix shape {arr.shape}")
        df = pd.DataFrame(arr, index=index, columns=columns)
    if df.index.has_duplicates or df.columns.has_duplicates:
        raise ValueError("transition matrix labels must be unique")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("transition matrix contains non-finite values")
    if (df.to_numpy() < 0).any():
        raise ValueError("transition matrix must be non-negative")
    return df


def _normalize_rows(df):
    """Row-normalize a transition matrix; zero rows stay zero."""
    arr = df.to_numpy(dtype=np.float64, copy=True)
    rs = arr.sum(axis=1)
    nz = rs > 0
    arr[nz] /= rs[nz, None]
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


def _source_weights(weights, sources, all_sources):
    """Resolve source weights to a non-negative array over ``sources``."""
    if weights is None:
        return np.ones(len(sources), dtype=np.float64)
    if isinstance(weights, (pd.Series, dict)):
        w = np.array([float(weights[s]) for s in sources], dtype=np.float64)
    else:
        arr = np.asarray(weights, dtype=np.float64).ravel()
        if arr.size == len(all_sources):
            lookup = dict(zip(all_sources, arr))
            w = np.array([lookup[s] for s in sources], dtype=np.float64)
        elif arr.size == len(sources):
            w = arr.copy()
        else:
            raise ValueError(
                "weights must have one entry per source row or per defined source")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and non-negative")
    return w


def _lineage_sources(df, lineage, weights):
    """Return defined sources, normalized rows, descendant columns and weights."""
    if not isinstance(lineage, dict):
        raise ValueError("lineage must be a dict source -> iterable of descendants")
    norm = _normalize_rows(df)
    cols = set(norm.columns)
    sources, desc_sets, rows = [], [], []
    for src in norm.index:
        if src not in lineage:
            continue
        total = float(norm.loc[src].sum())
        if total <= 0:
            continue
        sources.append(src)
        desc_sets.append(set(lineage[src]) & cols)
        rows.append(norm.loc[src].to_numpy(dtype=np.float64))
    w = _source_weights(weights, sources, list(norm.index))
    return sources, desc_sets, np.asarray(rows), w


def lineage_consistency(transition_matrix, lineage, weights=None,
                        index=None, columns=None, labels=None):
    """Fraction of transition mass that points to known descendants.

    For every source cell type present in ``lineage``, the row-normalized
    transition mass falling on the source's known descendant types is
    computed.  The score is the weighted mean over sources (equal weights by
    default, reproducing the paper's direction-matrix score).

    Parameters
    ----------
    transition_matrix : DataFrame or 2D array
        Source x target transition / direction matrix.  Rows are normalized
        internally, so raw weights or row-normalized fractions are accepted.
    lineage : dict
        ``source -> set/list`` of known descendants (including intermediate
        steps).  Only sources present in the matrix are scored.
    weights : dict, pandas.Series, or array-like, optional
        Source weights (for example source cluster sizes).  A dict/Series is
        looked up by source label; an array may have one entry per matrix row
        or one entry per defined source.  Defaults to equal weights.
    index, columns : sequence, optional
        Labels for an array ``transition_matrix``.  ``columns`` defaults to
        ``index``.  Ignored for DataFrame input.
    labels : sequence, optional
        Convenience alias that sets both ``index`` and ``columns`` when they
        are not supplied.

    Returns
    -------
    float
        Weighted fraction in ``[0, 1]``, or ``NaN`` when no source is
        defined / has non-zero mass.
    """
    df = _transition_frame(transition_matrix, index=index, columns=columns,
                           labels=labels)
    sources, desc_sets, rows, w = _lineage_sources(df, lineage, weights)
    if not sources:
        return float("nan")
    pos = {c: j for j, c in enumerate(df.columns)}
    score = 0.0
    for row, desc, wi in zip(rows, desc_sets, w):
        if desc:
            score += wi * float(sum(row[pos[c]] for c in desc))
    total_w = float(w.sum())
    return float(score / total_w) if total_w > 0 else float("nan")


def top_target_accuracy(transition_matrix, lineage, weights=None,
                        index=None, columns=None, labels=None):
    """Fraction of sources whose dominant target is a known descendant.

    Parameters
    ----------
    transition_matrix : DataFrame or 2D array
        Source x target transition / direction matrix.
    lineage : dict
        ``source -> set/list`` of known descendants.
    weights : optional
        Source weights.  As in the paper's ``lineage_score``, the top-target
        accuracy itself is an unweighted fraction of defined sources; weights
        are used only to drop sources with zero weight.  When omitted every
        defined source with non-zero transition mass is scored.
    index, columns : sequence, optional
        Labels for array input (see :func:`lineage_consistency`).
    labels : sequence, optional
        Convenience alias that sets both ``index`` and ``columns``.

    Returns
    -------
    float
        ``NaN`` when no source is defined / has non-zero mass.
    """
    df = _transition_frame(transition_matrix, index=index, columns=columns,
                           labels=labels)
    sources, desc_sets, _, w = _lineage_sources(df, lineage, weights)
    keep = [(src, desc) for src, desc, wi in zip(sources, desc_sets, w)
            if wi > 0]
    if not keep:
        return float("nan")
    norm = _normalize_rows(df)
    correct = sum(1 for src, desc in keep if norm.loc[src].idxmax() in desc)
    return float(correct / len(keep))
