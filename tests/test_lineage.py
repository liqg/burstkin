# -*- coding: utf-8 -*-
"""Tests for interweaving, enrichment and edge orientation."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import burstkin


def _block_connectivity():
    """Two clusters with strong internal and weak inter-cluster contact."""
    codes = np.array([0, 0, 1, 1, 2, 2])
    n = codes.size
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            same = codes[i] == codes[j]
            boundary = {codes[i], codes[j]} == {0, 1}
            if same or boundary:
                rows.append(i)
                cols.append(j)
                vals.append(1.0 if same else 0.5)
    conn = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return conn, codes


def test_interweave_matrix():
    conn, codes = _block_connectivity()
    I, pmat = burstkin.interweave_matrix(conn, codes, 3)

    assert I.shape == (3, 3)
    assert pmat.shape == (3, 3)
    np.testing.assert_allclose(I, I.T)
    np.testing.assert_allclose(np.diag(I), 0.0)
    assert I[0, 1] > 0.0
    assert I[0, 2] == pytest.approx(0.0)
    assert I[1, 2] == pytest.approx(0.0)
    # Rows with connectivity sum to one.
    np.testing.assert_allclose(pmat.sum(axis=1), 1.0)

    with pytest.raises(IndexError):
        burstkin.interweave_matrix(conn, codes, 2)
    bad = codes.copy()
    bad[0] = 2
    bad[1] = 2
    with pytest.raises(ValueError, match="at least one cell"):
        burstkin.interweave_matrix(conn, bad, 3)


def test_enrichment_matrix():
    M = pd.DataFrame([[1.0, 3.0], [2.0, 2.0]],
                     index=["A", "B"], columns=["A", "B"])
    E = burstkin.enrichment_matrix(M, {"A": 2.0, "B": 4.0})
    expected = pd.DataFrame([[0.5, 0.75], [1.0, 0.5]],
                            index=["A", "B"], columns=["A", "B"])
    pd.testing.assert_frame_equal(E, expected)

    E_arr = burstkin.enrichment_matrix(M.to_numpy(), [2.0, 4.0],
                                       cluster_names=["A", "B"])
    pd.testing.assert_frame_equal(E_arr, expected)

    E_zero = burstkin.enrichment_matrix(M, [0.0, 4.0])
    assert E_zero.loc["A", "A"] == 0.0
    assert E_zero.loc["B", "A"] == 0.0

    with pytest.raises(ValueError, match="weights"):
        burstkin.enrichment_matrix(M, [1.0])
    with pytest.raises(ValueError, match="cluster_names"):
        burstkin.enrichment_matrix(M.to_numpy(), [1.0, 1.0])
    with pytest.raises(ValueError, match="negative"):
        burstkin.enrichment_matrix([[-1.0, 0.0], [0.0, 1.0]], [1.0, 1.0],
                                   cluster_names=["A", "B"])


def test_orient_edges_forward_reverse_and_ambiguous():
    forward = pd.DataFrame([[0.0, 3.0], [1.0, 0.0]],
                           index=["A", "B"], columns=["A", "B"])
    out = burstkin.orient_edges([("A", "B")], forward)
    assert out[0]["src"] == "A"
    assert out[0]["dst"] == "B"
    assert out[0]["directed"] is True
    assert out[0]["w"] == pytest.approx(3.0)
    assert out[0]["e_forward"] == pytest.approx(3.0)
    assert out[0]["e_reverse"] == pytest.approx(1.0)

    reverse = pd.DataFrame([[0.0, 1.0], [3.0, 0.0]],
                           index=["A", "B"], columns=["A", "B"])
    out = burstkin.orient_edges([(0, 1)], reverse)
    assert out[0]["src"] == "B"
    assert out[0]["dst"] == "A"
    assert out[0]["directed"] is True

    ambiguous = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]],
                             index=["A", "B"], columns=["A", "B"])
    out = burstkin.orient_edges([("A", "B")], ambiguous)
    assert out[0]["directed"] is False
    assert out[0]["src"] == "A"
    assert out[0]["dst"] == "B"

    # min_enrichment rejects a direction even when the ratio is large.
    out = burstkin.orient_edges([("A", "B")], forward, min_enrichment=4.0)
    assert out[0]["directed"] is False

    # Dict edges keep their input weight.
    out = burstkin.orient_edges({("A", "B"): 7.5}, forward)
    assert out[0]["w"] == pytest.approx(7.5)


def test_orient_edges_validation():
    E = pd.DataFrame([[0.0, 3.0], [1.0, 0.0]],
                     index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="ratio"):
        burstkin.orient_edges([("A", "B")], E, ratio=0.9)
    with pytest.raises(ValueError, match="min_enrichment"):
        burstkin.orient_edges([("A", "B")], E, min_enrichment=-1.0)
    with pytest.raises(KeyError):
        burstkin.orient_edges([("A", "Z")], E)
    with pytest.raises(ValueError, match="cluster_names"):
        burstkin.orient_edges([(0, 1)], E.to_numpy())
