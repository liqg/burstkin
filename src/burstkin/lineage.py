# -*- coding: utf-8 -*-
"""Reusable lineage-graph scoring pieces.

This module contains the scale-free pieces of the paper's lineage-graph code:

* :func:`interweave_matrix` -- boundary interweaving between clusters
  (``I = min(pmat, pmat.T)`` from the kNN connectivities).
* :func:`enrichment_matrix` -- transition enrichment with a cluster-size
  correction (``E[i, j] = M[i, j] / weight[j]``).
* :func:`orient_edges` -- orient candidate edges by comparing the enrichment
  in the two directions.

The full PAGA + velocity + interweaving reconstruction pipeline (PAGA
permutation test, edge union rules, node layout and plotting) remains in the
analysis examples; it is deliberately not duplicated here.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

__all__ = ["interweave_matrix", "enrichment_matrix", "orient_edges"]


def interweave_matrix(connectivities, cluster_codes, n_clusters):
    """Boundary interweaving between clusters.

    ``pmat[a, b]`` is the mean fraction of a cell's kNN connectivity mass
    that cells of cluster ``a`` give to cluster ``b``.  The interweaving score
    is symmetric and requires contact in both directions:
    ``I[a, b] = min(pmat[a, b], pmat[b, a])``.  Diagonal entries are zero.

    The mean formulation is insensitive to cluster size, unlike PAGA's total
    cross-correlation mass.  Calibrated floors used in the paper: ``I >= 0.01``
    for a velocity-directed edge to also count as physical contact, and
    ``I >= 0.05`` for a strongly interwoven edge to stand alone.

    Parameters
    ----------
    connectivities : array-like or sparse matrix, shape (n_cells, n_cells)
        kNN connectivity graph (rows are cells; row sums are normalized
        internally).
    cluster_codes : array-like of int, shape (n_cells,)
        Cluster index for every cell, in ``[0, n_clusters)``.
    n_clusters : int
        Number of clusters.

    Returns
    -------
    I : ndarray, shape (n_clusters, n_clusters)
        Symmetric interweaving score with zero diagonal.
    pmat : ndarray, shape (n_clusters, n_clusters)
        Directed neighbourhood mass; rows are sources, columns targets.
    """
    conn = sp.csr_matrix(connectivities, dtype=np.float64)
    n_cells = conn.shape[0]
    if conn.shape[0] != conn.shape[1]:
        raise ValueError("connectivities must be a square cell x cell matrix")
    codes = np.asarray(cluster_codes)
    if codes.ndim != 1 or codes.size != n_cells:
        raise ValueError(
            f"cluster_codes has shape {codes.shape}, expected ({n_cells},)")
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError("cluster_codes must be integer cluster indices")
    n_clusters = int(n_clusters)
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    if codes.size and (codes.min() < 0 or codes.max() >= n_clusters):
        raise IndexError("cluster_codes out of range for n_clusters")

    counts = np.bincount(codes, minlength=n_clusters).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("every cluster must contain at least one cell")

    C = sp.csr_matrix(
        (np.ones(n_cells), (np.arange(n_cells), codes)),
        shape=(n_cells, n_clusters), dtype=np.float64)
    W = np.asarray(conn.sum(axis=1)).ravel()
    W[W == 0] = 1.0
    F = (sp.diags(1.0 / W) @ conn @ C).toarray()      # [n_cells, n_clusters]
    pmat = (C.T @ F) / counts[:, None]
    I = np.minimum(pmat, pmat.T)
    np.fill_diagonal(I, 0.0)
    return np.asarray(I), np.asarray(pmat)


def _square_frame(transition_matrix, cluster_names, name="transition_matrix"):
    """Return a square float DataFrame and the cluster labels."""
    if isinstance(transition_matrix, pd.DataFrame):
        df = transition_matrix.astype(float)
        if cluster_names is not None:
            names = list(cluster_names)
            df = df.reindex(index=names, columns=names)
    else:
        arr = np.asarray(transition_matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 2D array or DataFrame")
        if cluster_names is None:
            raise ValueError(
                f"cluster_names are required when {name} is an array")
        names = list(cluster_names)
        if arr.shape != (len(names), len(names)):
            raise ValueError(
                f"{name} shape {arr.shape} does not match "
                f"{len(names)} cluster names")
        df = pd.DataFrame(arr, index=names, columns=names)
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"{name} must be square (source x target)")
    if df.index.has_duplicates or df.columns.has_duplicates:
        raise ValueError("cluster labels must be unique")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"{name} contains non-finite values")
    if (df.to_numpy() < 0).any():
        raise ValueError(f"{name} must be non-negative")
    return df


def _cluster_weights(source_weights, names):
    """Resolve per-cluster weights to an array aligned with ``names``."""
    if isinstance(source_weights, (pd.Series, dict)):
        missing = [c for c in names if c not in source_weights]
        if missing:
            raise ValueError(f"weights missing clusters: {missing}")
        w = np.array([float(source_weights[c]) for c in names], dtype=np.float64)
    else:
        w = np.asarray(source_weights, dtype=np.float64).ravel()
        if w.size != len(names):
            raise ValueError(
                f"weights have length {w.size}, expected {len(names)}")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and non-negative")
    return w


def enrichment_matrix(transition_matrix, source_weights, cluster_names=None):
    """Cluster-size-corrected transition enrichment.

    ``E[i, j] = M[i, j] / w[j]``, where ``w`` is a per-cluster weight
    (normally the cell fraction or cell count of every cluster).  This removes
    the target-size bias of raw transition mass.  Columns with zero weight
    are set to zero rather than producing infinities.

    Parameters
    ----------
    transition_matrix : DataFrame or 2D array
        Source x target transition (or direction) matrix.  Rows are sources.
    source_weights : dict, pandas.Series, or array-like
        Per-cluster weight, normally the target-cluster cell fraction.  A
        dict/Series is looked up by cluster label; an array is aligned with
        ``cluster_names`` (or with the DataFrame row/column order).
    cluster_names : sequence, optional
        Required for array input; ignored for DataFrame input (the DataFrame
        labels are used).

    Returns
    -------
    pandas.DataFrame
        Enrichment matrix with the same source index and target columns as
        the input.
    """
    df = _square_frame(transition_matrix, cluster_names)
    names = list(df.columns)
    if list(df.index) != names:
        # A square matrix with different row/column ordering is ambiguous for
        # the symmetric enrichment correction.
        df = df.reindex(index=names, columns=names)
        if not np.isfinite(df.to_numpy()).all():
            raise ValueError(
                "transition matrix rows and columns have different cluster labels")
    w = _cluster_weights(source_weights, names)

    E = df.to_numpy(dtype=np.float64, copy=True)
    nz = w > 0
    E[:, nz] /= w[nz][None, :]
    E[:, ~nz] = 0.0
    return pd.DataFrame(E, index=names, columns=names)


def _edge_weight(edge):
    """Split an edge tuple into (a, b, weight or None)."""
    if isinstance(edge, (tuple, list)):
        if len(edge) == 2:
            return edge[0], edge[1], None
        if len(edge) >= 3:
            return edge[0], edge[1], edge[2]
    raise ValueError(
        "each edge must be a (source, target) or (source, target, weight) tuple")


def orient_edges(edges, transition_matrix, ratio=1.3, min_enrichment=1.0,
                 cluster_names=None):
    """Orient candidate edges by comparing forward and reverse enrichment.

    An edge is oriented ``a -> b`` when ``E[a, b] >= ratio * E[b, a]`` and
    ``E[a, b] >= min_enrichment``; the reverse case is analogous.  Otherwise
    the edge is returned as undirected (``directed=False``), keeping the input
    order for ``src``/``dst``.

    Parameters
    ----------
    edges : dict or sequence
        Candidate edges.  A dict maps ``(source, target)`` to a weight (the
        paper's PAGA/enrichment weight); a sequence can contain
        ``(source, target)`` or ``(source, target, weight)`` tuples.  Sources
        and targets may be cluster labels or positional indices.
    transition_matrix : DataFrame or 2D array
        Source x target **enrichment** matrix (typically the output of
        :func:`enrichment_matrix`), or an already size-normalized direction
        matrix.  For a raw transition matrix, call
        :func:`enrichment_matrix` first.
    ratio : float, default=1.3
        Minimum forward/reverse enrichment ratio for a directed edge.
    min_enrichment : float, default=1.0
        Minimum enrichment of the chosen direction (the paper's ``DIR_MIN_E``;
        1.0 means at least chance level under a uniform-target null).
    cluster_names : sequence, optional
        Labels for array input.

    Returns
    -------
    list of dict
        One entry per candidate edge with keys ``src``, ``dst``, ``w``
        (the input weight when supplied, otherwise ``max(E[a, b], E[b, a])``),
        ``directed`` (bool), and the two directional enrichments
        ``e_forward`` / ``e_reverse``.
    """
    ratio = float(ratio)
    min_enrichment = float(min_enrichment)
    if not np.isfinite(ratio) or ratio < 1.0:
        raise ValueError("ratio must be finite and >= 1")
    if not np.isfinite(min_enrichment) or min_enrichment < 0:
        raise ValueError("min_enrichment must be finite and non-negative")

    df = _square_frame(transition_matrix, cluster_names)
    labels = list(df.index)
    label_set = set(labels)

    def _resolve(x):
        if x in label_set:
            return x
        if isinstance(x, (int, np.integer)) and 0 <= int(x) < len(labels):
            return labels[int(x)]
        raise KeyError(f"edge endpoint {x!r} is not a cluster label")

    if isinstance(edges, dict):
        edge_items = [(a, b, w) for (a, b), w in edges.items()]
    else:
        edge_items = [_edge_weight(e) for e in edges]

    out = []
    for a, b, w_in in edge_items:
        a, b = _resolve(a), _resolve(b)
        e_ab = float(df.loc[a, b])
        e_ba = float(df.loc[b, a])
        if e_ab >= e_ba * ratio and e_ab >= min_enrichment:
            src, dst, directed = a, b, True
        elif e_ba >= e_ab * ratio and e_ba >= min_enrichment:
            src, dst, directed = b, a, True
        else:
            src, dst, directed = a, b, False
        weight = float(w_in) if w_in is not None else max(e_ab, e_ba)
        out.append({
            "src": src,
            "dst": dst,
            "w": weight,
            "directed": directed,
            "e_forward": e_ab,
            "e_reverse": e_ba,
        })
    return out
