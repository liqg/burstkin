# -*- coding: utf-8 -*-
"""Tests for the one-call, HVG-only burst_velo pipeline."""

import importlib
import inspect

import numpy as np
import pytest
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData

import burstkin
from burstkin.burst_velo import _mt_ribo_gene_mask, _select_hvg
from burstkin.models import sckModel

N_CELLS = 120
N_GENES = 80

# Deliberately tiny training/velocity settings so the suite stays fast.  UMAP
# and clustering are disabled here; the dedicated downstream tests below run
# them on one shared object.
FAST = dict(
    n_hvg=30,
    n_pcs=5,
    n_neighbors=10,
    velocity_n_neighbors=10,
    max_epochs=1,
    n_genes=5,
    n_cells=20,
    max_genes=10,
    device="cpu",
    verbose=False,
    compute_umap=False,
    compute_clusters=False,
)

# Full downstream output.  The negative velocity thresholds force genes into
# the velocity gate on synthetic counts, so scVelo has a non-empty gene set.
FULL = dict(
    FAST,
    compute_umap=True,
    compute_clusters=True,
    leiden_resolutions=[0.5],
    velocity_kwargs={
        "min_r2": -np.inf,
        "min_gamma": -np.inf,
        "min_ratio_g": -np.inf,
    },
)


def _make_counts(seed=0, proportional_spike=False):
    """Poisson spliced/unspliced counts (cells x genes)."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 1.5, size=(N_CELLS, N_GENES))
    size = np.exp(rng.normal(0.0, 0.4, size=(N_CELLS, 1)))
    spliced = rng.poisson(base * size).astype(np.float32)
    unspliced = rng.poisson(0.5 * base * size).astype(np.float32)
    if proportional_spike:
        # Assign a constant *fraction* (4/5) of each cell's counts to the
        # last gene.  After library-size normalization that gene is constant
        # across cells (so it is not an HVG), while the full library size is
        # 5x the HVG-only total.  This makes it possible to detect a wrapper
        # that incorrectly recomputes library size after HVG subsetting.
        base_spl = spliced.copy()
        base_uns = unspliced.copy()
        base_spl[:, -1] = 0.0
        base_uns[:, -1] = 0.0
        base_total = (np.asarray(base_spl.sum(axis=1)).ravel()
                      + np.asarray(base_uns.sum(axis=1)).ravel())
        spliced[:, -1] = 4.0 * base_total
        unspliced[:, -1] = 0.0
    return spliced, unspliced


@pytest.fixture(scope="module")
def counts():
    return _make_counts()


@pytest.fixture(scope="module")
def full_output(counts):
    """One shared object with UMAP, Leiden and velocity graph/embedding."""
    spliced, unspliced = counts
    return burstkin.burst_velo(
        sp.csr_matrix(spliced), sp.csr_matrix(unspliced), **FULL)


def _anndata(spliced, unspliced):
    adata = AnnData(X=sp.csr_matrix(spliced + unspliced))
    adata.layers["spliced"] = sp.csr_matrix(spliced)
    adata.layers["unspliced"] = sp.csr_matrix(unspliced)
    adata.obs_names = [f"cell{i}" for i in range(N_CELLS)]
    adata.var_names = [f"gene{i}" for i in range(N_GENES)]
    return adata


def _full_library(spliced, unspliced):
    return (np.asarray(spliced.sum(axis=1)).ravel()
            + np.asarray(unspliced.sum(axis=1)).ravel())


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_top_level_export():
    module = importlib.import_module("burstkin.burst_velo")
    assert burstkin.burst_velo is module.burst_velo


def test_default_signature_and_no_paga():
    params = inspect.signature(burstkin.burst_velo).parameters
    assert params["n_pcs"].default == 50
    assert params["n_hvg"].default == 3000
    assert params["min_shared_counts"].default == 20
    assert params["hvg_min_shared_counts"].default is None
    assert params["exclude_mt_ribo"].default is True
    assert params["model"].default == "NB2D"
    assert params["n_neighbors"].default == 100
    assert params["velocity_n_neighbors"].default == 30
    assert params["max_epochs"].default == 600
    assert params["max_genes"].default == 700
    assert params["libsize_correction"].default is True
    assert params["compute_umap"].default is True
    assert params["compute_clusters"].default is True
    assert params["leiden_resolution"].default == 1.0
    # PAGA is caller-side only: there must be no wrapper switch for it.
    assert "compute_paga" not in params


def test_general_pipeline_defaults_match_wrapper():
    """Exact 100-NN features, exact 30-NN velocity, and 3,000 HVGs."""
    pre = inspect.signature(burstkin.preprocess_data).parameters
    assert pre["n_neighbors"].default == 100
    assert pre["n_top_genes"].default == 3000
    assert pre["velocity_n_neighbors"].default == 30
    means = inspect.signature(burstkin.compute_neighbor_means).parameters
    assert means["n_neighbor"].default == 30
    vel = inspect.signature(burstkin.compute_burst_velocity).parameters
    assert vel["n_top_genes"].default == 3000


def test_exact_knn_matches_sklearn_and_excludes_self():
    from sklearn.neighbors import NearestNeighbors
    from burstkin.data import exact_knn

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    indices, distances = exact_knn(X, 7)
    nn = NearestNeighbors(n_neighbors=8, algorithm="brute").fit(X)
    ref_dist, ref_idx = nn.kneighbors(X)
    for i in range(X.shape[0]):
        assert i not in indices[i]
        assert np.array_equal(indices[i], ref_idx[i, 1:8])
        assert np.allclose(distances[i], ref_dist[i, 1:8])


def test_exact_binary_connectivities_are_symmetric_with_self():
    from burstkin.data import binary_connectivities_from_knn

    indices = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)
    conn = binary_connectivities_from_knn(indices, n_obs=3)
    assert np.allclose(conn.diagonal(), 1.0)
    assert (conn != conn.T).nnz == 0
    assert conn[0, 1] == 1.0 and conn[1, 0] == 1.0
    assert conn[0, 2] == 1.0 and conn[1, 2] == 1.0


def test_mt_ribo_gene_mask():
    names = ["mt-nd1", "MT-CO1", "mt_co2", "rpl5a", "RPS6", "mrpl2",
             "rps6kb1a", "rpsa", "GeneA"]
    mt, ribo = _mt_ribo_gene_mask(names)
    assert mt.tolist() == [True, True, True, False, False, False, False,
                           False, False]
    assert ribo.tolist() == [False, False, False, True, True, True, False,
                             False, False]


def test_exclude_mask_applies_before_hvg_selection():
    """An excluded MT/ribo gene cannot re-enter through HVG selection."""
    S = sp.csr_matrix(np.full((12, 3), 10.0, dtype=np.float32))
    U = sp.csr_matrix(np.full((12, 3), 10.0, dtype=np.float32))
    idx, mask, n_available = _select_hvg(
        S, U, n_hvg=None, target_sum=100.0, verbose=False,
        exclude_mask=np.array([False, True, False]))
    assert n_available == 2
    assert set(idx.tolist()) == {0, 2}
    assert not mask[1]


def test_shared_count_prefilter_applies_before_hvg_selection():
    """Shared-count prefilter removes genes before the HVG universe is built."""
    S = sp.csr_matrix(np.full((12, 4), 10.0, dtype=np.float32))
    U = sp.csr_matrix(np.array(
        [[10, 10, 10, 0]] * 12, dtype=np.float32))
    idx_all, _, n_all = _select_hvg(
        S, U, n_hvg=None, target_sum=100.0, verbose=False)
    idx_shared, mask, n_shared = _select_hvg(
        S, U, n_hvg=None, target_sum=100.0, verbose=False,
        min_shared_counts=10)
    assert n_all == 4
    assert n_shared == 3
    assert set(idx_all.tolist()) == {0, 1, 2, 3}
    assert set(idx_shared.tolist()) == {0, 1, 2}
    assert not mask[3]


def test_anndata_input_nb2d_outputs(counts):
    spliced, unspliced = counts
    adata_in = _anndata(spliced, unspliced)
    original_layers = list(adata_in.layers)
    original_x = adata_in.X.copy()

    out, model = burstkin.burst_velo(
        adata_in, return_model=True, **FAST)

    assert isinstance(out, AnnData)
    assert isinstance(model, sckModel)
    assert model.name == "NB2D"
    assert out.shape == (N_CELLS, 30)

    required_layers = {
        "counts", "spliced", "unspliced", "dense_expr", "neighbor_means",
        "r", "b", "kon", "koff", "ksyn", "velocity", "Ms", "Mu",
    }
    assert required_layers.issubset(set(out.layers))
    for key in ("r", "b", "kon", "koff", "ksyn", "velocity"):
        assert out.layers[key].shape == out.shape

    counts_layer = out.layers["counts"].toarray()
    assert np.allclose(
        counts_layer,
        out.layers["spliced"].toarray() + out.layers["unspliced"].toarray())

    r = out.layers["r"]
    b = out.layers["b"]
    kon = out.layers["kon"]
    koff = out.layers["koff"]
    ksyn = out.layers["ksyn"]
    assert np.allclose(kon, np.sqrt(1.0 + r) - 1.0, atol=1e-6)
    assert np.allclose(koff, 1.0)
    pon = kon / (kon + koff)
    assert np.allclose(ksyn, r * b / np.maximum(pon, 1e-8),
                       rtol=1e-5, atol=1e-5)

    assert out.obs["velocity"].shape == (N_CELLS,)
    for key in ("velocity_genes", "velocity_r2", "velocity_gamma",
                "velocity_std", "velocity_hvg", "velocity_predicted",
                "velocity_candidate", "velocity_degenerate",
                "velocity_detected_spliced", "velocity_detected_unspliced",
                "velocity_shared_counts", "velocity_shared_pass",
                "velocity_lib_r2", "velocity_ratio_g"):
        assert key in out.var

    # Metadata required by train/predict/velocity.
    for key in ("neighbor_indices", "neighbor_distances",
                "feature_n_neighbors", "feature_graph_n_neighbors"):
        assert key in out.uns
    assert "X_pca" in out.obsm
    assert out.uns["feature_n_neighbors"] == 10
    assert out.uns["feature_graph_n_neighbors"] == 10
    assert out.uns["neighbor_means_neighbors"] == 10
    assert out.uns["graph_method"] == "exact_brute"
    assert out.uns["burstkin_neighbor_indices"].shape == (N_CELLS, 10)
    assert out.uns["burstkin_neighbor_distances"].shape == (N_CELLS, 10)
    conn = out.obsp["burstkin_connectivities"]
    assert np.allclose(conn.diagonal(), 1.0)
    assert (conn != conn.T).nnz == 0
    assert out.uns["burst_velo_hvg_mask"].shape == (N_GENES,)
    assert int(out.uns["burst_velo_hvg_mask"].sum()) == 30
    assert out.uns["burst_velo_full_var_names"].shape == (N_GENES,)

    # Library size is the selected-HVG total, not the full-input total.
    hvg_lib = np.asarray(out.layers["counts"].sum(axis=1)).ravel()
    full_lib = _full_library(spliced, unspliced)
    assert np.allclose(out.obs["library_size"].values, hvg_lib)
    assert not np.allclose(hvg_lib, full_lib)
    assert np.isclose(out.uns["burstkin_target_sum"], np.median(hvg_lib))

    meta = out.uns["burst_velo"]
    assert meta["model"] == "NB2D"
    assert meta["libsize_correction"] is True
    assert meta["n_pcs"] == 5
    assert meta["n_hvg"] == 30
    assert meta["n_hvg_selected"] == 30
    assert meta["max_genes"] == 10
    assert meta["max_epochs"] == 1
    assert meta["n_neighbors"] == 10
    assert meta["velocity_n_neighbors"] == 10
    assert meta["compute_umap"] is False
    assert meta["compute_clusters"] is False
    assert meta["leiden_resolution"] == 1.0
    assert meta["leiden_resolutions"] == []
    assert meta["n_clusters"] is None
    assert meta["velocity_graph_method"] in {"scvelo", "local_projection"}
    assert meta["input_shape"] == [N_CELLS, N_GENES]
    assert len(meta["hvg_names"]) == 30
    assert meta["elapsed_seconds"] >= 0
    assert np.isclose(meta["target_sum"], np.median(hvg_lib))

    # The velocity graph is always produced, even without UMAP/Leiden.
    assert out.uns["velocity_graph"].shape == (N_CELLS, N_CELLS)
    assert out.uns["velocity_graph_neg"].shape == (N_CELLS, N_CELLS)

    # The input AnnData must not be mutated.
    assert list(adata_in.layers) == original_layers
    assert (adata_in.X != original_x).nnz == 0
    assert adata_in.shape == (N_CELLS, N_GENES)


def test_full_downstream_output(full_output):
    out = full_output
    assert out.obs["leiden"].dtype.name == "category"
    assert out.obs["clusters"].dtype.name == "category"
    assert (out.obs["leiden"].astype(str).values
            == out.obs["clusters"].astype(str).values).all()
    assert "leiden_res_0.5" in out.obs

    meta = out.uns["burst_velo"]
    assert meta["compute_umap"] is True
    assert meta["compute_clusters"] is True
    assert meta["leiden_resolution"] == 1.0
    assert meta["leiden_resolutions"] == [0.5]
    assert meta["n_clusters"] == int(out.obs["leiden"].nunique())
    assert set(meta["leiden_columns"]) == {
        "leiden", "clusters", "leiden_res_0.5"}
    assert meta["velocity_graph_method"] in {"scvelo", "local_projection"}
    assert meta["velocity_embedding_method"] in {
        "scvelo", "local_projection"}

    # UMAP and its velocity embedding.
    assert "X_umap" in out.obsm
    assert out.obsm["X_umap"].shape == (N_CELLS, 2)
    assert np.isfinite(out.obsm["X_umap"]).all()
    assert "velocity_umap" in out.obsm
    assert out.obsm["velocity_umap"].shape == (N_CELLS, 2)
    assert np.isfinite(out.obsm["velocity_umap"]).all()

    # Graphs used by the downstream metrics.
    assert "connectivities" in out.obsp
    assert "distances" in out.obsp
    assert out.obsp["connectivities"].shape == (N_CELLS, N_CELLS)
    assert "neighbors" in out.uns
    assert out.uns["neighbors"]["params"]["n_neighbors"] == 10
    assert "velocity_graph" in out.uns
    assert _dense(out.uns["velocity_graph"]).shape == (N_CELLS, N_CELLS)
    assert "Ms" in out.layers and "Mu" in out.layers
    assert int(out.var["velocity_genes"].sum()) > 0

    # PAGA is not part of the wrapper.
    assert "paga" not in out.uns


def test_downstream_direction_metrics(full_output):
    out = full_output
    iccoh_scores, iccoh_mean = burstkin.inner_cluster_coh(
        out, "leiden", "velocity")
    assert len(iccoh_scores) == out.obs["leiden"].nunique()
    assert isinstance(iccoh_mean, float)

    categories = list(out.obs["leiden"].cat.categories)
    if len(categories) >= 2:
        cbd_scores, cbd_mean = burstkin.cross_boundary_correctness(
            out, "leiden", "velocity",
            edges=[(categories[0], categories[1])])
        assert (categories[0], categories[1]) in cbd_scores
        assert isinstance(cbd_mean, float)

    interweave, pmat = burstkin.interweave_matrix(
        out.obsp["connectivities"], out.obs["leiden"].cat.codes,
        len(categories))
    assert interweave.shape == (len(categories), len(categories))
    assert pmat.shape == (len(categories), len(categories))
    assert np.isfinite(interweave).all()


def test_paga_on_selected_clusters_caller_side(full_output):
    """Caller-side PAGA snippets from the module docstring (not a wrapper feature)."""
    out = full_output
    categories = list(out.obs["leiden"].cat.categories)
    if len(categories) < 2:
        pytest.skip("PAGA subset test needs at least two Leiden clusters")
    selected = categories[:2]

    # All clusters.
    all_ad = out.copy()
    sc.tl.paga(all_ad, groups="leiden")
    paga_all = _dense(all_ad.uns["paga"]["connectivities"])
    assert paga_all.shape == (len(categories), len(categories))
    assert np.isfinite(paga_all).all()

    # Selected clusters: subset, copy, then PAGA on the subset.  The copy
    # retains obsp['connectivities'], so no neighbour rebuild is needed.
    sub = out[out.obs["leiden"].isin(selected)].copy()
    assert sub.obsp["connectivities"].shape == (sub.n_obs, sub.n_obs)
    sc.tl.paga(sub, groups="leiden")
    paga_sub = _dense(sub.uns["paga"]["connectivities"])
    assert paga_sub.shape == (2, 2)
    assert np.isfinite(paga_sub).all()

    # Optional full-graph-context variant: read only the selected block.
    ad = out.copy()
    ad.obs["paga_group"] = np.where(
        ad.obs["leiden"].isin(selected),
        ad.obs["leiden"].astype(str), "other")
    ad.obs["paga_group"] = ad.obs["paga_group"].astype("category")
    sc.tl.paga(ad, groups="paga_group")
    paga_context = _dense(ad.uns["paga"]["connectivities"])
    assert paga_context.shape == (3, 3)
    idx = [ad.obs["paga_group"].cat.categories.get_loc(g)
           for g in selected]
    block = paga_context[np.ix_(idx, idx)]
    assert block.shape == (2, 2)
    assert np.isfinite(block).all()


def test_local_projection_fallbacks(full_output):
    """The documented scVelo-free graph/embedding fallbacks are usable."""
    from burstkin.burst_velo import (_fallback_velocity_embedding,
                                     _fallback_velocity_graph)

    out = full_output.copy()
    _fallback_velocity_graph(out)
    assert out.uns["velocity_graph"].shape == (N_CELLS, N_CELLS)
    assert np.isfinite(out.uns["velocity_graph"].data).all()
    assert np.isfinite(out.uns["velocity_graph_neg"].data).all()

    _fallback_velocity_embedding(out)
    emb = out.obsm["velocity_umap"]
    assert emb.shape == (N_CELLS, 2)
    assert np.isfinite(emb).all()
    assert (np.abs(emb).sum(axis=1) > 0).any()

    # No velocity genes -> empty graph and zero embedding, never NaN.
    empty = full_output.copy()
    empty.var["velocity_genes"] = False
    _fallback_velocity_graph(empty)
    assert empty.uns["velocity_graph"].nnz == 0
    assert empty.uns["velocity_graph_neg"].nnz == 0
    _fallback_velocity_embedding(empty)
    assert not np.any(empty.obsm["velocity_umap"])


def test_scvelo_failure_uses_local_projection(full_output, monkeypatch):
    """Wrapper integration: scVelo errors switch to the documented fallback."""
    import scvelo as scv

    # ``import burstkin.burst_velo as x`` returns the exported function
    # because the package attribute shadows the submodule name.
    burst_velo_module = importlib.import_module("burstkin.burst_velo")

    out = full_output.copy()

    def _raise(*args, **kwargs):
        raise RuntimeError("forced scVelo failure")

    monkeypatch.setattr(scv.tl, "velocity_graph", _raise)
    method = burst_velo_module._compute_velocity_graph(
        out, n_neighbors=10, verbose=False)
    assert method == "local_projection"
    assert out.uns["velocity_graph"].shape == (N_CELLS, N_CELLS)

    monkeypatch.setattr(scv.tl, "velocity_embedding", _raise)
    method = burst_velo_module._compute_velocity_embedding(
        out, verbose=False)
    assert method == "local_projection"
    assert out.obsm["velocity_umap"].shape == (N_CELLS, 2)
    assert np.isfinite(out.obsm["velocity_umap"]).all()


def test_matrix_sparse_input_default_names(counts):
    spliced, unspliced = counts
    out = burstkin.burst_velo(
        sp.csr_matrix(spliced), sp.csr_matrix(unspliced), **FAST)

    assert out.shape == (N_CELLS, 30)
    assert out.obs_names[0] == "cell_0"
    assert str(out.var_names[0]).startswith("gene_")
    assert list(out.uns["burst_velo_full_var_names"][:3]) == [
        "gene_0", "gene_1", "gene_2"]
    assert out.uns["burst_velo"]["input_shape"] == [N_CELLS, N_GENES]


def test_bp3r_dense_matrix_input(counts):
    spliced, unspliced = counts
    genes = [f"g{i}" for i in range(N_GENES)]
    cells = [f"c{i}" for i in range(N_CELLS)]

    out = burstkin.burst_velo(
        spliced, unspliced, model="BP3R", var_names=genes,
        obs_names=cells, **FAST)

    assert out.uns["burst_velo"]["model"] == "BP3R"
    for key in ("kon", "koff", "ksyn", "velocity"):
        assert key in out.layers
        assert out.layers[key].shape == out.shape
    assert "r" not in out.layers
    assert "b" not in out.layers
    assert out.obs_names[0] == "c0"
    assert set(str(g) for g in out.var_names).issubset(set(genes))


def test_library_size_uses_selected_hvgs():
    spliced, unspliced = _make_counts(proportional_spike=True)
    full_lib = _full_library(spliced, unspliced)
    full_median = float(np.median(full_lib))

    out = burstkin.burst_velo(
        sp.csr_matrix(spliced), sp.csr_matrix(unspliced),
        **dict(FAST, n_hvg=20, max_genes=None))

    hvg_lib = np.asarray(out.layers["counts"].sum(axis=1)).ravel()
    hvg_median = float(np.median(hvg_lib))
    assert np.allclose(out.obs["library_size"].values, hvg_lib)
    assert np.isclose(out.uns["burstkin_target_sum"], hvg_median)
    assert np.isclose(out.uns["burst_velo"]["target_sum"], hvg_median)

    # Non-HVG counts do not enter the depth factor: the spike gene carries
    # 4/5 of every cell's counts but is not selected as an HVG.
    assert hvg_median < full_median
    assert not np.isclose(hvg_median, full_median)
    assert "gene_79" not in out.var_names

    assert out.uns["burst_velo"]["max_genes"] is None
    assert out.uns["burst_velo"]["max_genes_effective"] == out.n_vars


def test_explicit_library_size_is_used_as_given(counts):
    spliced, unspliced = counts
    custom = _full_library(spliced, unspliced)

    out = burstkin.burst_velo(
        sp.csr_matrix(spliced), sp.csr_matrix(unspliced),
        library_size=custom, **FAST)

    assert np.allclose(out.obs["library_size"].values, custom)
    assert np.isclose(out.uns["burstkin_target_sum"], np.median(custom))
    assert np.isclose(out.uns["burst_velo"]["target_sum"],
                      np.median(custom))


def test_n_hvg_cap_and_max_genes_none(counts):
    spliced, unspliced = counts
    n_expressed = int(np.sum(
        (np.asarray(spliced.sum(axis=0)).ravel()
         + np.asarray(unspliced.sum(axis=0)).ravel()) > 0))

    with pytest.warns(UserWarning, match="n_hvg"):
        out = burstkin.burst_velo(
            sp.csr_matrix(spliced), sp.csr_matrix(unspliced),
            **dict(FAST, n_hvg=10_000, max_genes=None))

    assert out.n_vars == n_expressed
    meta = out.uns["burst_velo"]
    assert meta["n_hvg"] == 10_000
    assert meta["n_hvg_selected"] == n_expressed
    assert meta["max_genes"] is None
    assert meta["max_genes_effective"] == out.n_vars
    assert int(out.uns["burst_velo_hvg_mask"].sum()) == n_expressed


def test_neighbor_sizes_cap_on_tiny_inputs():
    spliced, unspliced = _make_counts()
    tiny = slice(0, 8)
    with pytest.warns(UserWarning, match="n_neighbors"):
        out = burstkin.burst_velo(
            sp.csr_matrix(spliced[tiny]),
            sp.csr_matrix(unspliced[tiny]),
            **dict(FAST, n_neighbors=50, velocity_n_neighbors=50,
                   n_cells=8))
    assert out.uns["burst_velo"]["n_neighbors"] == 7
    assert out.uns["burst_velo"]["velocity_n_neighbors"] == 7
    assert out.uns["neighbors"]["params"]["n_neighbors"] == 7


def test_input_validation_errors(counts):
    spliced, unspliced = counts

    with pytest.raises(ValueError, match="same shape"):
        burstkin.burst_velo(spliced, unspliced[:, :10], **FAST)

    negative = unspliced.copy()
    negative[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        burstkin.burst_velo(spliced, negative, **FAST)

    nonfinite = unspliced.copy()
    nonfinite[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        burstkin.burst_velo(spliced, nonfinite, **FAST)

    empty_cell = unspliced.copy()
    empty_cell[0, :] = 0.0
    spliced_empty = spliced.copy()
    spliced_empty[0, :] = 0.0
    with pytest.raises(ValueError, match="all-zero cells"):
        burstkin.burst_velo(spliced_empty, empty_cell, **FAST)

    with pytest.raises(ValueError, match="missing required layer"):
        burstkin.burst_velo(AnnData(X=sp.csr_matrix(spliced)), **FAST)

    with pytest.raises(ValueError, match="unspliced is required"):
        burstkin.burst_velo(spliced, None, **FAST)

    with pytest.raises(ValueError, match="unspliced must be None"):
        burstkin.burst_velo(_anndata(spliced, unspliced), unspliced, **FAST)

    # Names matching the cell axis indicate a transposed (genes x cells)
    # matrix; this must fail instead of silently transposing.
    with pytest.raises(ValueError, match="cells x genes"):
        burstkin.burst_velo(
            spliced, unspliced,
            var_names=[f"cell{i}" for i in range(N_CELLS)], **FAST)

    # New downstream options are validated.
    with pytest.raises(TypeError, match="compute_umap"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, compute_umap="yes"))
    with pytest.raises(ValueError, match="compute_clusters"):
        burstkin.burst_velo(
            spliced, unspliced,
            **dict(FAST, compute_clusters=False, leiden_resolutions=[0.5]))
    with pytest.raises(ValueError, match="leiden_resolution"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, leiden_resolution=0.0))
    with pytest.raises(ValueError, match="min_shared_counts"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, min_shared_counts=-1))
    with pytest.raises(TypeError, match="min_shared_counts"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, min_shared_counts=2.5))
    with pytest.raises(TypeError, match="libsize_correction"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, libsize_correction="yes"))
    with pytest.raises(TypeError, match="compute_paga"):
        burstkin.burst_velo(spliced, unspliced,
                            **dict(FAST, compute_paga=True))
