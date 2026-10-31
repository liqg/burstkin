# -*- coding: utf-8 -*-
"""Fast block-wise prediction for all burstkin predictor variants.

Differences from ``predict.predict``:

* gene blocks are processed against all cells instead of per-gene batches;
* the KNN neighbourhood is gathered once per (cell, gene-block) tile, so the
  expression matrix is read with row-contiguous accesses instead of one
  strided gather per gene;
* all 26 (V1) or 31 (V3) features are computed in one Numba pass; zeros (the
  minimum in log1p space) are compacted away and only the non-zero values are
  sorted, one single-array quicksort per (cell, gene) for the common
  uniform-weight case;
* the MLP runs as a separate batched Numba kernel (8 rows per inner loop), so
  the 26/31 -> 32 -> 32 -> 32 -> N network (N = 2/3/4) costs a few seconds for
  130M rows instead of ~6.8 s scalar / ~16 s torch CPU;
* kinetic parameters are written directly into float32 memmaps, one gene block
  at a time, so peak memory is the expression matrix, one feature tile and page
  cache.

Supported heads (raw head layout -> physical outputs)
-----------------------------------------------------
* ``BP3K``: raw ``[logit p_on, log kon, log ksyn]`` ->
  ``kon``, ``koff = kon * exp(-logit p_on)``, ``ksyn``;
* ``BP3D``: raw ``[log F, log B, logit p_on]``.  The physical parameters are
  reconstructed exactly as ``DirectBurstPredictor3.forward`` does:
  ``kon = F/(1-p_on)``, ``koff = F/p_on``, ``ksyn = B*koff``;
* ``BP3R``: raw ``[log mu_norm, log r = log(F/B), logit p_on]``.  The two
  mean/ratio coordinates are converted to log F/log B and then to
  ``kon``, ``koff`` and ``ksyn`` exactly as ``RatioBurstPredictor3.forward``;
* ``NB2D``/``NB2R``: raw ``[log r, log b]`` -> ``r``, ``b``.  The two
  variants only change the loss regularisation axes, so the predictor and
  its raw layout are identical.

Custom predictor classes and custom feature dimensions are rejected by
``support_status`` so the caller falls back to the production ``predict``
explicitly.

The production feature extractor normalises Gaussian distance weights and
falls back to uniform weights when their raw sum is ``<= 1e-10``.  Uniform
cells use a rank-based weighted-quantile path that is equivalent to the
per-element cumulative-weight interpolation.  Non-uniform cells use a
tie-invariant weighted quantile: tied values are merged, their weights are
summed, and interpolation runs on the unique values with
``np.interp``-compatible right-continuous handling of duplicate cumulative
weights.  This matches the production ``features._get_weighted_quantiles``
path (V1 and V3 share it) and removes the previous dependence on the arbitrary
``np.argsort`` tie order.  The five V3 shape features (zero fraction, Fano,
CV^2, skewness, excess kurtosis) are computed in the same pass, element-wise
consistent with ``PointFeatureExtractorV3``.  When at most 64 cells are
non-uniform, they are additionally recomputed with the resolved production
extractor and the torch model, which removes the residual float32/fast-MLP
difference for those cells.
"""
import os
import tempfile
import time

import numpy as np
import numba as nb
from numba import njit, prange

_LOG_PARAM_MIN = -9.0
_LOG_PARAM_MAX = 7.0
_Q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# Raw-head mappings understood by the fused MLP kernel.
OUTPUT_BP3 = 0    # raw = [logit p_on, log kon, log ksyn]
OUTPUT_BP3D = 1   # raw = [log F, log B, logit p_on]
OUTPUT_NB2 = 2    # raw = [log r, log b]
OUTPUT_BP3R = 3   # raw = [log mu_norm, log r = log(F/B), logit p_on]


# --------------------------------------------------------------------------
# sorting helpers
# --------------------------------------------------------------------------
@njit(inline="always")
def _ins(v, lo, hi):
    for i in range(lo + 1, hi + 1):
        kv = v[i]
        j = i - 1
        while j >= lo and v[j] > kv:
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = kv


@njit(inline="always")
def _qsort(v, lo, hi, stack):
    if hi - lo < 16:
        if hi > lo:
            _ins(v, lo, hi)
        return
    stack[0] = lo
    stack[1] = hi
    sp = 2
    while sp > 0:
        sp -= 1
        hi = stack[sp]
        sp -= 1
        lo = stack[sp]
        while hi - lo > 15:
            mid = (lo + hi) >> 1
            if v[mid] < v[lo]:
                v[mid], v[lo] = v[lo], v[mid]
            if v[hi] < v[lo]:
                v[hi], v[lo] = v[lo], v[hi]
            if v[hi] < v[mid]:
                v[hi], v[mid] = v[mid], v[hi]
            pivot = v[mid]
            i = lo
            j = hi
            while i <= j:
                while v[i] < pivot:
                    i += 1
                while v[j] > pivot:
                    j -= 1
                if i <= j:
                    v[i], v[j] = v[j], v[i]
                    i += 1
                    j -= 1
            if j - lo < hi - i:
                if i < hi:
                    stack[sp] = i
                    stack[sp + 1] = hi
                    sp += 2
                hi = j
            else:
                if lo < j:
                    stack[sp] = lo
                    stack[sp + 1] = j
                    sp += 2
                lo = i
        if hi > lo:
            _ins(v, lo, hi)


@njit(inline="always")
def _ins2(v, w, lo, hi):
    for i in range(lo + 1, hi + 1):
        kv = v[i]
        kw = w[i]
        j = i - 1
        while j >= lo and v[j] > kv:
            v[j + 1] = v[j]
            w[j + 1] = w[j]
            j -= 1
        v[j + 1] = kv
        w[j + 1] = kw


@njit(inline="always")
def _qsort2(v, w, lo, hi, stack):
    if hi - lo < 16:
        if hi > lo:
            _ins2(v, w, lo, hi)
        return
    stack[0] = lo
    stack[1] = hi
    sp = 2
    while sp > 0:
        sp -= 1
        hi = stack[sp]
        sp -= 1
        lo = stack[sp]
        while hi - lo > 15:
            mid = (lo + hi) >> 1
            if v[mid] < v[lo]:
                v[mid], v[lo] = v[lo], v[mid]
                w[mid], w[lo] = w[lo], w[mid]
            if v[hi] < v[lo]:
                v[hi], v[lo] = v[lo], v[hi]
                w[hi], w[lo] = w[lo], w[hi]
            if v[hi] < v[mid]:
                v[hi], v[mid] = v[mid], v[hi]
                w[hi], w[mid] = w[mid], w[hi]
            pivot = v[mid]
            i = lo
            j = hi
            while i <= j:
                while v[i] < pivot:
                    i += 1
                while v[j] > pivot:
                    j -= 1
                if i <= j:
                    v[i], v[j] = v[j], v[i]
                    w[i], w[j] = w[j], w[i]
                    i += 1
                    j -= 1
            if j - lo < hi - i:
                if i < hi:
                    stack[sp] = i
                    stack[sp + 1] = hi
                    sp += 2
                hi = j
            else:
                if lo < j:
                    stack[sp] = lo
                    stack[sp + 1] = j
                    sp += 2
                lo = i
        if hi > lo:
            _ins2(v, w, lo, hi)


# --------------------------------------------------------------------------
# feature kernel: (n_cells, B, 26) for V1, (n_cells, B, 31) for V3
# --------------------------------------------------------------------------
@njit(inline="always")
def _write_shape_features(f, j, K, nzero, s_cnt, s2_cnt, s3_cnt, s4_cnt):
    """Write the five V3 shape features (indices 26-30).

    Mirrors ``_extract_point_features_core_v3`` element-wise: all statistics
    are unweighted and computed in count space over the same K neighbours.
    Central moments are expanded from raw power sums, which is algebraically
    identical to production's ``mean((x - mean) ** p)``.
    """
    invK = 1.0 / K
    m = s_cnt * invK
    var = (s2_cnt - s_cnt * s_cnt * invK) / (K - 1)
    if var < 0.0:
        var = 0.0
    s = np.sqrt(var)
    f[j, 26] = nzero * invK
    fano = var / max(m, 1e-8)
    cv2 = var / max(m * m, 1e-8)
    f[j, 27] = np.log1p(max(fano, 0.0))
    f[j, 28] = np.log1p(max(cv2, 0.0))
    skew = 0.0
    exkurt = 0.0
    if K > 2 and s > 1e-12:
        m2 = s2_cnt * invK
        m3 = s3_cnt * invK - 3.0 * m * m2 + 2.0 * m * m * m
        m4 = (s4_cnt * invK - 4.0 * m * s3_cnt * invK
              + 6.0 * m * m * m2 - 3.0 * m * m * m * m)
        skew = m3 / (s * s * s)
        exkurt = m4 / (s * s * s * s) - 3.0
    f[j, 29] = np.sign(skew) * np.log1p(abs(skew))
    f[j, 30] = np.sign(exkurt) * np.log1p(abs(exkurt))


@njit(parallel=True, cache=True)
def _features_block_kernel(X, nbr_idx, nbr_w, uniform, g0, g1, libz, prev, out):
    n_cells = X.shape[0]
    K = nbr_idx.shape[1]
    B = g1 - g0
    K1 = K - 1
    invK = 1.0 / K
    want_shape = out.shape[2] == 31

    for i in prange(n_cells):
        nb_row = nbr_idx[i]
        V = np.empty((B, K), dtype=np.float32)
        # transposed gather: V[j, k] = X[neighbour_k, gene_j]
        for k in range(K):
            row = nb_row[k]
            for j in range(B):
                V[j, k] = X[row, g0 + j]

        val = np.empty(K, dtype=np.float32)
        wv = np.empty(K, dtype=np.float64)
        stack = np.empty(128, dtype=np.int64)
        f = out[i]

        if uniform[i]:
            for j in range(B):
                nz = 0
                s_cnt = 0.0
                s2_cnt = 0.0
                s3_cnt = 0.0
                s4_cnt = 0.0
                sx = 0.0
                sd = 0.0
                sd2 = 0.0
                off0 = V[j, 0]
                for k in range(K):
                    x = V[j, k]
                    if x != 0.0:
                        val[nz] = x
                        nz += 1
                        e = np.exp(x) - 1.0
                        s_cnt += e
                        e2 = e * e
                        s2_cnt += e2
                        sx += x
                        if want_shape:
                            s3_cnt += e2 * e
                            s4_cnt += e2 * e2
                    d = x - off0
                    sd += d
                    sd2 += d * d
                _qsort(val, 0, nz - 1, stack)
                nzero = K - nz

                m_counts = s_cnt * invK
                var_counts = (s2_cnt - s_cnt * s_cnt * invK) / K1
                if var_counts < 0.0:
                    var_counts = 0.0
                f[j, 0] = np.log1p(m_counts)
                f[j, 1] = np.log1p(np.sqrt(var_counts))

                for qi in range(10):
                    idx = _Q[qi] * K1
                    lo = int(np.floor(idx))
                    hi = int(np.ceil(idx))
                    frac = idx - lo
                    vlo = 0.0 if lo < nzero else val[lo - nzero]
                    vhi = 0.0 if hi < nzero else val[hi - nzero]
                    f[j, 2 + qi] = (1.0 - frac) * vlo + frac * vhi

                wavg = sx * invK
                # Shifted one-pass variance: avoids the cancellation of
                # E[x^2] - E[x]^2 when a neighbourhood is nearly constant.
                wd = sd * invK
                wvar = sd2 * invK - wd * wd
                if wvar < 0.0:
                    wvar = 0.0
                f[j, 12] = wavg
                f[j, 13] = np.sqrt(wvar)

                # uniform weights: cumulative weight after rank r is (r+1)/K
                for qi in range(10):
                    u = _Q[qi] * K
                    if u <= 1.0:
                        p = 0
                        f[j, 14 + qi] = 0.0 if p < nzero else val[p - nzero]
                    else:
                        r = int(np.ceil(u)) - 1
                        if abs(u - round(u)) < 1e-9:
                            p = r
                            f[j, 14 + qi] = 0.0 if p < nzero else val[p - nzero]
                        else:
                            p0 = r - 1
                            p1 = r
                            v0 = 0.0 if p0 < nzero else val[p0 - nzero]
                            v1 = 0.0 if p1 < nzero else val[p1 - nzero]
                            frac = u - r
                            f[j, 14 + qi] = (1.0 - frac) * v0 + frac * v1

                f[j, 24] = libz[i]
                f[j, 25] = prev[g0 + j]
                if want_shape:
                    _write_shape_features(f, j, K, nzero, s_cnt, s2_cnt,
                                          s3_cnt, s4_cnt)
        else:
            w_row = nbr_w[i]
            for j in range(B):
                nz = 0
                nzero = 0
                w0 = 0.0
                s_cnt = 0.0
                s2_cnt = 0.0
                s3_cnt = 0.0
                s4_cnt = 0.0
                wsum = 0.0
                wsd = 0.0
                wsd2 = 0.0
                dmax2 = 0.0
                off0 = V[j, 0]
                for k in range(K):
                    x = V[j, k]
                    d = x - off0
                    wsd += w_row[k] * d
                    wsd2 += w_row[k] * d * d
                    if d * d > dmax2:
                        dmax2 = d * d
                    if x != 0.0:
                        val[nz] = x
                        wv[nz] = w_row[k]
                        nz += 1
                        e = np.exp(x) - 1.0
                        s_cnt += e
                        e2 = e * e
                        s2_cnt += e2
                        wsum += w_row[k] * x
                        if want_shape:
                            s3_cnt += e2 * e
                            s4_cnt += e2 * e2
                    else:
                        nzero += 1
                        w0 += w_row[k]
                _qsort2(val, wv, 0, nz - 1, stack)

                m_counts = s_cnt * invK
                var_counts = (s2_cnt - s_cnt * s_cnt * invK) / K1
                if var_counts < 0.0:
                    var_counts = 0.0
                f[j, 0] = np.log1p(m_counts)
                f[j, 1] = np.log1p(np.sqrt(var_counts))

                for qi in range(10):
                    idx = _Q[qi] * K1
                    lo = int(np.floor(idx))
                    hi = int(np.ceil(idx))
                    frac = idx - lo
                    vlo = 0.0 if lo < nzero else val[lo - nzero]
                    vhi = 0.0 if hi < nzero else val[hi - nzero]
                    f[j, 2 + qi] = (1.0 - frac) * vlo + frac * vhi

                wavg = wsum
                # Shifted one-pass variance (weights are normalised to sum 1).
                wvar = wsd2 - wsd * wsd
                if wvar < 1e-5 * dmax2:
                    # Severe cancellation: the weighted distribution is
                    # effectively concentrated on one value and the one-pass
                    # estimate is dominated by rounding.  Recompute with the
                    # centred two-pass formula used by production.
                    wvar = 0.0
                    for k in range(K):
                        dev = np.float64(V[j, k]) - np.float64(wavg)
                        wvar += np.float64(w_row[k]) * dev * dev
                if wvar < 0.0:
                    wvar = 0.0
                f[j, 12] = wavg
                f[j, 13] = np.sqrt(wvar)

                # Tie-invariant weighted quantiles: merge equal values and sum
                # their weights.  Reuse ``val``/``wv`` in place: the sorted
                # non-zero values are compacted to their unique values and the
                # corresponding weights to the summed weights.
                m = 0
                for jj in range(nz):
                    xj = val[jj]
                    wj = wv[jj]
                    if m > 0 and xj == val[m - 1]:
                        wv[m - 1] += wj
                    else:
                        val[m] = xj
                        wv[m] = wj
                        m += 1
                if nzero > 0:
                    # Insert the merged zero node at the front (all zeros are
                    # equal, so their weights are already summed in w0).
                    for jj in range(m, 0, -1):
                        val[jj] = val[jj - 1]
                        wv[jj] = wv[jj - 1]
                    val[0] = 0.0
                    wv[0] = w0
                    m += 1

                total = 0.0
                for jj in range(m):
                    total += wv[jj]
                    wv[jj] = total
                if total > 0.0 and np.isfinite(total):
                    for jj in range(m):
                        wv[jj] /= total
                else:
                    # Defensive fallback (unreachable: prepare_weights maps
                    # all-zero raw weights to the uniform branch).
                    for jj in range(m):
                        wv[jj] = (jj + 1.0) / m

                # np.interp-compatible interpolation: right-continuous at
                # duplicate cumulative weights (last duplicate wins), and the
                # right boundary returns the largest value.
                kk = 0
                for qi in range(10):
                    target = _Q[qi]
                    if target < wv[0]:
                        f[j, 14 + qi] = val[0]
                    elif target >= wv[m - 1]:
                        f[j, 14 + qi] = val[m - 1]
                    else:
                        while kk + 1 < m and wv[kk + 1] <= target:
                            kk += 1
                        x0 = wv[kk]
                        x1 = wv[kk + 1]
                        y0 = val[kk]
                        y1 = val[kk + 1]
                        f[j, 14 + qi] = y0 + (y1 - y0) * \
                            (target - x0) / (x1 - x0)

                f[j, 24] = libz[i]
                f[j, 25] = prev[g0 + j]
                if want_shape:
                    _write_shape_features(f, j, K, nzero, s_cnt, s2_cnt,
                                          s3_cnt, s4_cnt)


# --------------------------------------------------------------------------
# batched MLP kernel
# --------------------------------------------------------------------------
@njit(inline="always")
def _softplus(x):
    if x > 20.0:
        return x
    return np.log1p(np.exp(x))


@njit(inline="always")
def _clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(inline="always")
def _sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    z = np.exp(x)
    return z / (1.0 + z)


@njit(inline="always")
def _write_params_bp3(raw, out_kon, out_koff, out_ksyn, cell, gene):
    """BP3 raw head: [logit p_on, log kon, log ksyn]."""
    log_kon = _clamp(raw[1], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_ksyn = _clamp(raw[2], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_koff = _clamp(log_kon - raw[0], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    out_kon[cell, gene] = np.exp(log_kon)
    out_koff[cell, gene] = np.exp(log_koff)
    out_ksyn[cell, gene] = np.exp(log_ksyn)


@njit(inline="always")
def _write_params_bp3d(raw, out_kon, out_koff, out_ksyn, cell, gene):
    """BP3D raw head: [log F, log B, logit p_on].

    Mirrors ``DirectBurstPredictor3.forward`` exactly: F, B and p_on are
    clamped to the model's ranges, then
    ``kon = F/(1-p_on)``, ``koff = F/p_on`` and ``ksyn = B*koff``.
    """
    log_f = _clamp(raw[0], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_b = _clamp(raw[1], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    logit_pon = _clamp(raw[2], -12.0, 12.0)
    pon = _clamp(_sigmoid(logit_pon), 1e-5, 1.0 - 1e-5)
    log_kon = log_f - np.log1p(-pon)
    log_koff = log_f - np.log(pon)
    log_ksyn = log_b + log_koff
    log_kon = _clamp(log_kon, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_koff = _clamp(log_koff, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_ksyn = _clamp(log_ksyn, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    out_kon[cell, gene] = np.exp(log_kon)
    out_koff[cell, gene] = np.exp(log_koff)
    out_ksyn[cell, gene] = np.exp(log_ksyn)


@njit(inline="always")
def _write_params_bp3r(raw, out_kon, out_koff, out_ksyn, cell, gene):
    """BP3R raw head: [log mu_norm, log r = log(F/B), logit p_on].

    Mirrors ``RatioBurstPredictor3.forward`` exactly: the two mean/ratio
    coordinates are converted to log F/log B, then to physical rates.
    """
    log_mu = _clamp(raw[0], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_r = _clamp(raw[1], _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_f = _clamp(0.5 * (log_mu + log_r), _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_b = _clamp(0.5 * (log_mu - log_r), _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    logit_pon = _clamp(raw[2], -12.0, 12.0)
    pon = _clamp(_sigmoid(logit_pon), 1e-5, 1.0 - 1e-5)
    log_kon = log_f - np.log1p(-pon)
    log_koff = log_f - np.log(pon)
    log_ksyn = log_b + log_koff
    log_kon = _clamp(log_kon, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_koff = _clamp(log_koff, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    log_ksyn = _clamp(log_ksyn, _LOG_PARAM_MIN, _LOG_PARAM_MAX)
    out_kon[cell, gene] = np.exp(log_kon)
    out_koff[cell, gene] = np.exp(log_koff)
    out_ksyn[cell, gene] = np.exp(log_ksyn)


@njit(inline="always")
def _write_params_nb2(raw, out_r, out_b, cell, gene):
    """NB2 raw head: [log r, log b]."""
    out_r[cell, gene] = np.exp(_clamp(raw[0], _LOG_PARAM_MIN, _LOG_PARAM_MAX))
    out_b[cell, gene] = np.exp(_clamp(raw[1], _LOG_PARAM_MIN, _LOG_PARAM_MAX))


@njit(inline="always")
def _write_params(raw, out0, out1, out2, out_gate, cell, gene,
                  head_kind, n_params, write_gate):
    """Dispatch the raw head outputs to the physical parameter layers.

    ``out0``/``out1``/``out2`` hold the kinetic parameters in
    ``param_names`` order (BP3 family: kon, koff, ksyn; NB2 family: r, b).
    ``out2`` is unused (and may be a dummy) for the NB2 family.  The optional
    gate is the raw output at index ``n_params``, written as ``sigmoid``.
    """
    if head_kind == OUTPUT_BP3D:
        _write_params_bp3d(raw, out0, out1, out2, cell, gene)
    elif head_kind == OUTPUT_BP3R:
        _write_params_bp3r(raw, out0, out1, out2, cell, gene)
    elif head_kind == OUTPUT_NB2:
        _write_params_nb2(raw, out0, out1, cell, gene)
    else:
        _write_params_bp3(raw, out0, out1, out2, cell, gene)
    if write_gate:
        out_gate[cell, gene] = _sigmoid(raw[n_params])


@njit(inline="always")
def _linear(x, w, b, out):
    n_out = w.shape[0]
    n_in = w.shape[1]
    for o in range(n_out):
        s = b[o]
        for k in range(n_in):
            s += w[o, k] * x[k]
        out[o] = s


@njit(parallel=True, cache=True, fastmath=True)
def _mlp_block_kernel(feats, n_rows, B, g0, n_in,
                      w1, b1, w2, b2, w3, b3, w4, b4,
                      out0, out1, out2, out_gate,
                      head_kind, n_params, write_gate):
    """Apply the 3-layer MLP to ``n_rows`` rows, 8 rows per inner loop.

    The trunk width and output dimension are taken from the weight shapes, so
    the same kernel serves every variant:

    ==================  =========  ======  ==============================
    family              n_params   n_out   physical outputs
    ==================  =========  ======  ==============================
    BP3 / BP3D / BP3R   3          3       kon, koff, ksyn
    ZBP3 / ZBP3D        3          4       kon, koff, ksyn, zi_pi
    NB2 / NB2D / NB2R   2          2       r, b
    ZNB2 / ZNB2D        2          3       r, b, zi_pi
    ==================  =========  ======  ==============================

    ``n_in`` is 26 (V1) or 31 (V3); ``head_kind`` selects the raw-head
    mapping (:data:`OUTPUT_BP3`, :data:`OUTPUT_BP3D`, :data:`OUTPUT_NB2`).
    ``out2`` is a dummy array for the NB2 family; ``out_gate`` is a dummy
    array when ``write_gate`` is False.
    """
    hidden = w1.shape[0]
    n_out = w4.shape[0]
    n_groups = n_rows // 8
    for gr in prange(n_groups):
        i0 = gr * 8
        h1 = np.empty((8, hidden), dtype=np.float32)
        h2 = np.empty((8, hidden), dtype=np.float32)
        h3 = np.empty((8, hidden), dtype=np.float32)
        for o in range(hidden):
            s0 = b1[o]
            s1 = s0
            s2 = s0
            s3 = s0
            s4 = s0
            s5 = s0
            s6 = s0
            s7 = s0
            for k in range(n_in):
                wk = w1[o, k]
                s0 += wk * feats[i0, k]
                s1 += wk * feats[i0 + 1, k]
                s2 += wk * feats[i0 + 2, k]
                s3 += wk * feats[i0 + 3, k]
                s4 += wk * feats[i0 + 4, k]
                s5 += wk * feats[i0 + 5, k]
                s6 += wk * feats[i0 + 6, k]
                s7 += wk * feats[i0 + 7, k]
            h1[0, o] = _softplus(s0)
            h1[1, o] = _softplus(s1)
            h1[2, o] = _softplus(s2)
            h1[3, o] = _softplus(s3)
            h1[4, o] = _softplus(s4)
            h1[5, o] = _softplus(s5)
            h1[6, o] = _softplus(s6)
            h1[7, o] = _softplus(s7)
        for o in range(hidden):
            s0 = b2[o]
            s1 = s0
            s2 = s0
            s3 = s0
            s4 = s0
            s5 = s0
            s6 = s0
            s7 = s0
            for k in range(hidden):
                wk = w2[o, k]
                s0 += wk * h1[0, k]
                s1 += wk * h1[1, k]
                s2 += wk * h1[2, k]
                s3 += wk * h1[3, k]
                s4 += wk * h1[4, k]
                s5 += wk * h1[5, k]
                s6 += wk * h1[6, k]
                s7 += wk * h1[7, k]
            h2[0, o] = _softplus(s0)
            h2[1, o] = _softplus(s1)
            h2[2, o] = _softplus(s2)
            h2[3, o] = _softplus(s3)
            h2[4, o] = _softplus(s4)
            h2[5, o] = _softplus(s5)
            h2[6, o] = _softplus(s6)
            h2[7, o] = _softplus(s7)
        for o in range(hidden):
            s0 = b3[o]
            s1 = s0
            s2 = s0
            s3 = s0
            s4 = s0
            s5 = s0
            s6 = s0
            s7 = s0
            for k in range(hidden):
                wk = w3[o, k]
                s0 += wk * h2[0, k]
                s1 += wk * h2[1, k]
                s2 += wk * h2[2, k]
                s3 += wk * h2[3, k]
                s4 += wk * h2[4, k]
                s5 += wk * h2[5, k]
                s6 += wk * h2[6, k]
                s7 += wk * h2[7, k]
            h3[0, o] = s0
            h3[1, o] = s1
            h3[2, o] = s2
            h3[3, o] = s3
            h3[4, o] = s4
            h3[5, o] = s5
            h3[6, o] = s6
            h3[7, o] = s7
        for r in range(8):
            raw = np.empty(4, dtype=np.float32)
            for o in range(n_out):
                s = b4[o]
                for k in range(hidden):
                    s += w4[o, k] * h3[r, k]
                raw[o] = s
            row = i0 + r
            cell = row // B
            gene = g0 + row - cell * B
            _write_params(raw, out0, out1, out2, out_gate, cell, gene,
                          head_kind, n_params, write_gate)

    # scalar tail (B not divisible by 8)
    for row in range(n_groups * 8, n_rows):
        h1 = np.empty(hidden, dtype=np.float32)
        h2 = np.empty(hidden, dtype=np.float32)
        h3 = np.empty(hidden, dtype=np.float32)
        raw = np.empty(4, dtype=np.float32)
        _linear(feats[row], w1, b1, h1)
        for o in range(hidden):
            h1[o] = _softplus(h1[o])
        _linear(h1, w2, b2, h2)
        for o in range(hidden):
            h2[o] = _softplus(h2[o])
        # last trunk layer is linear (no Softplus)
        _linear(h2, w3, b3, h3)
        _linear(h3, w4, b4, raw)
        cell = row // B
        gene = g0 + row - cell * B
        _write_params(raw, out0, out1, out2, out_gate, cell, gene,
                      head_kind, n_params, write_gate)


# --------------------------------------------------------------------------
# setup helpers
# --------------------------------------------------------------------------
def prepare_weights(neighbor_distances, sigma=1.0):
    """Gaussian weights with the production uniform fallback.

    Returns ``(normalized float32 weights, bool uniform mask)``.  The mask
    covers both the raw-sum fallback and exactly uniform normalized weights;
    those cells take the same legacy rank-based weighted-quantile path as the
    production extractor.  The test is evaluated in float64 before casting to
    float32 so both paths agree on which cells are uniform.
    """
    d = np.asarray(neighbor_distances, dtype=np.float64)
    w = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    s = w.sum(axis=1)
    fallback = s <= 1e-10
    w[~fallback] /= s[~fallback, None]
    w[fallback] = 1.0 / w.shape[1]
    uniform = fallback | (w.max(axis=1) == w.min(axis=1))
    return w.astype(np.float32), uniform


_SUPPORTED_FEATURE_DIMS = (26, 31)
_SUPPORTED_HIDDEN_DIM = 32

# Concrete predictor class -> (raw head kind, has zero-inflation gate,
# kinetic parameter names).  Only the five public model names are supported;
# custom classes deliberately fall back to the production path.
_MODEL_SPECS = {
    "BetaPoissonPredictor3": (OUTPUT_BP3, False, ("kon", "koff", "ksyn")),
    "DirectBurstPredictor3": (OUTPUT_BP3D, False, ("kon", "koff", "ksyn")),
    "RatioBurstPredictor3": (OUTPUT_BP3R, False, ("kon", "koff", "ksyn")),
    "DirectNegativeBinomialPredictor2": (OUTPUT_NB2, False, ("r", "b")),
    "NB2RDirectPredictor": (OUTPUT_NB2, False, ("r", "b")),
}

_HEAD_ALIASES = {
    "bp3k": OUTPUT_BP3,
    "bp3d": OUTPUT_BP3D,
    "bp3r": OUTPUT_BP3R,
    "nb2d": OUTPUT_NB2,
    "nb2r": OUTPUT_NB2,
}


def _model_spec(model_obj):
    """Validate the predictor architecture and return ``(spec, reason)``.

    ``spec`` is ``None`` for unsupported architectures, with ``reason``
    explaining why.  Supported specs carry the raw head kind, gate flag,
    kinetic parameter names, hidden width and class name.
    """
    m = getattr(model_obj, "model", None)
    if m is None:
        return None, "model_obj has no .model attribute"
    if not hasattr(m, "trunk"):
        return None, f"{type(m).__name__} has no shared burstkin trunk"
    cls_name = type(m).__name__
    entry = _MODEL_SPECS.get(cls_name)
    if entry is None:
        return None, (f"unsupported model class {cls_name}; fast path supports "
                      f"the five public burstkin models")
    head_kind, has_gate, param_names = entry
    found_names = tuple(getattr(m, "param_names", ()))
    if found_names != param_names:
        return None, (f"{cls_name} has param_names={found_names!r}, "
                      f"expected {param_names!r}")
    if bool(getattr(m, "has_zero_inflation", False)) != has_gate:
        return None, (f"{cls_name} has has_zero_inflation="
                      f"{getattr(m, 'has_zero_inflation', None)!r}, "
                      f"expected {has_gate}")
    n_params = int(getattr(m, "n_params", len(param_names)))
    if n_params != len(param_names):
        return None, (f"{cls_name} has n_params={n_params}, expected "
                      f"{len(param_names)}")
    hidden_dim = int(getattr(m, "hidden_dim", -1))
    if hidden_dim != _SUPPORTED_HIDDEN_DIM:
        return None, (f"hidden_dim={hidden_dim}; fast path requires "
                      f"{_SUPPORTED_HIDDEN_DIM}")
    return {
        "head_kind": head_kind,
        "has_gate": has_gate,
        "param_names": param_names,
        "n_params": n_params,
        "n_out": n_params + (1 if has_gate else 0),
        "hidden_dim": hidden_dim,
        "class_name": cls_name,
        "model_name": getattr(model_obj, "name", cls_name),
    }, ""


def _resolve_fast_feature_extractor(model_obj, feature_extractor_cls=None):
    """Resolve the extractor using the same precedence as ``predict``."""
    from .predict import _resolve_feature_extractor
    return _resolve_feature_extractor(model_obj, feature_extractor_cls)


def _model_arrays(model_obj):
    """Return the float32 MLP weights plus the validated model spec."""
    spec, reason = _model_spec(model_obj)
    if spec is None:
        raise ValueError(f"fast_predict: {reason}")
    m = model_obj.model
    sd = {k: v.detach().cpu().float().numpy()
          for k, v in m.state_dict().items()}
    for key in ("trunk.0.weight", "trunk.0.bias",
                "trunk.2.weight", "trunk.2.bias",
                "trunk.4.weight", "trunk.4.bias",
                "head.weight", "head.bias"):
        if key not in sd:
            raise ValueError(f"fast_predict: checkpoint lacks {key!r}")
    hidden = spec["hidden_dim"]
    n_in = int(getattr(m, "input_dim", sd["trunk.0.weight"].shape[1]))
    expected = {
        "trunk.0.weight": (hidden, n_in),
        "trunk.0.bias": (hidden,),
        "trunk.2.weight": (hidden, hidden),
        "trunk.2.bias": (hidden,),
        "trunk.4.weight": (hidden, hidden),
        "trunk.4.bias": (hidden,),
        "head.weight": (spec["n_out"], hidden),
        "head.bias": (spec["n_out"],),
    }
    for key, shape in expected.items():
        if tuple(sd[key].shape) != shape:
            raise ValueError(
                f"fast_predict: {key} has shape {tuple(sd[key].shape)}, "
                f"expected {shape}")
    return (np.ascontiguousarray(sd["trunk.0.weight"]),
            np.ascontiguousarray(sd["trunk.0.bias"]),
            np.ascontiguousarray(sd["trunk.2.weight"]),
            np.ascontiguousarray(sd["trunk.2.bias"]),
            np.ascontiguousarray(sd["trunk.4.weight"]),
            np.ascontiguousarray(sd["trunk.4.bias"]),
            np.ascontiguousarray(sd["head.weight"]),
            np.ascontiguousarray(sd["head.bias"]), spec)


def support_status(adata, model_obj, feature_extractor_cls=None):
    """Return ``(supported, reason)`` for a fast-path attempt.

    Supported: one of the five public burstkin models (BP3K, BP3D, BP3R,
    NB2D, NB2R), hidden width 32, feature set V1 (26) or V3 (31) matching
    ``model.input_dim``, the expected number of output rows, and the required
    AnnData layers.  Everything else is rejected with a human-readable reason
    so ``predict`` can fall back explicitly.
    """
    spec, reason = _model_spec(model_obj)
    if spec is None:
        return False, reason
    try:
        extractor_cls = _resolve_fast_feature_extractor(
            model_obj, feature_extractor_cls)
        ext_dim = int(getattr(extractor_cls, "n_features", 0))
        model_dim = int(getattr(model_obj.model, "input_dim", -1))
    except (ValueError, AttributeError, KeyError, TypeError) as exc:
        return False, f"cannot resolve feature extractor ({exc})"
    if ext_dim not in _SUPPORTED_FEATURE_DIMS:
        return False, (f"feature dim {ext_dim}; fast path supports "
                       f"{_SUPPORTED_FEATURE_DIMS} (V1/V3)")
    if ext_dim != model_dim:
        return False, (f"extractor produces {ext_dim} features but model "
                       f"expects {model_dim}")
    try:
        rows = sd_head_rows(model_obj.model)
    except (AttributeError, KeyError):
        rows = -1
    if rows != spec["n_out"]:
        return False, (f"head has {rows} output rows, expected "
                       f"{spec['n_out']} for {spec['class_name']}")
    for container, names, label in (
            (getattr(adata, "layers", {}), ("dense_expr",), "layers"),
            (getattr(adata, "uns", {}),
             ("neighbor_indices", "neighbor_distances"), "uns"),
            (getattr(adata, "obs", {}), ("library_size_logz",), "obs"),
            (getattr(adata, "var", {}), ("expr_cell_pcnt",), "var")):
        missing = [name for name in names if name not in container]
        if missing:
            return False, f"AnnData.{label} lacks {missing}"
    return True, (f"{spec['class_name']} ({spec['n_params']} kinetic "
                  f"parameters{' + gate' if spec['has_gate'] else ''}), "
                  f"{ext_dim} features")


def is_supported(adata, model_obj, feature_extractor_cls=None):
    """Whether the fast path can handle this AnnData / model combination.

    Everything unsupported returns False so the caller can fall back to the
    production ``predict``; use :func:`support_status` for the reason.
    """
    return support_status(adata, model_obj, feature_extractor_cls)[0]


def sd_head_rows(m):
    """Number of rows of the output head without copying the state dict."""
    head = getattr(m, "head", None)
    if head is not None and hasattr(head, "out_features"):
        return int(head.out_features)
    weight = getattr(m, "state_dict", lambda: {})().get("head.weight")
    return int(weight.shape[0]) if weight is not None else -1


def _open_out(path, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                     shape=shape)


def _fixup_nonuniform_production(adata, model_obj, cells, out, genes,
                                 feature_extractor_cls):
    """Exact production re-run for a handful of non-uniform-weight cells.

    The in-kernel path is tie-invariant and matches production, but float32
    kernel arithmetic and the fast MLP leave small differences.  When only a
    few cells are non-uniform (e.g. the two such cells in NASC), recomputing
    them with the resolved production extractor (V1/V3, same tie-invariant
    code) and the torch model removes that residual difference cheaply.  The
    torch forward already applies the physical mapping (BP3, BP3D or NB2), so
    ``exp`` is valid for every kinetic output; the optional gate is the raw
    logit and is passed through a sigmoid.
    """
    if len(cells) == 0:
        return
    import torch

    spec, reason = _model_spec(model_obj)
    if spec is None:
        raise ValueError(f"fast_predict: {reason}")
    ext = feature_extractor_cls(adata)
    m = model_obj.model.cpu().eval()
    genes = np.asarray(genes)
    param_names = spec["param_names"]
    for c in cells:
        for s in range(0, len(genes), 65536):
            gg = genes[s:s + 65536]
            feat = ext.extract(np.full(len(gg), int(c)), gg)
            with torch.no_grad():
                o = m(feat).numpy()
            for col, name in enumerate(param_names):
                out[name][c, gg] = np.exp(o[:, col])
            if spec["has_gate"]:
                gate = o[:, spec["n_params"]]
                out["zi_pi"][c, gg] = 1.0 / (1.0 + np.exp(-gate))


def predict_fast(adata, model_obj, all_genes=None, block=64, n_threads=None,
                 out_dir=None, in_memory=False, verbose=True,
                 feature_extractor_cls=None, out_mode=None):
    """Block-wise prediction for the five public predictor variants.

    Returns a dict whose keys are exactly ``model.param_names`` (``kon``,
    ``koff``, ``ksyn`` for BP3K/BP3D/BP3R; ``r``, ``b`` for NB2D/NB2R).  Values are float32
    arrays, either in RAM or memmap-backed.

    Parameters
    ----------
    block : int, default 64
        Genes per tile.  The feature tile is (n_cells, block, 26 or 31)
        float32 (up to 58/70 MB per tile for NASC; reduce it for very large
        cell counts).
    n_threads : int, optional
        Numba threads (default: half the logical CPUs, i.e. one per physical
        core on an SMT machine).
    feature_extractor_cls : {"v1", "v3"} or extractor class, optional
        Explicit feature-set override; by default it is resolved from the
        checkpoint metadata, then from the model input dimension (26/31).
    out_mode : {None, "bp3", "bp3d", "nb2", ...}, optional
        Explicit head mapping.  By default it is derived from the concrete
        predictor class; an explicit value that contradicts the model raises
        ``ValueError``.
    """
    t0 = time.perf_counter()
    spec, reason = _model_spec(model_obj)
    if spec is None:
        raise ValueError(f"fast path not applicable: {reason}")

    extractor_cls = _resolve_fast_feature_extractor(
        model_obj, feature_extractor_cls)
    feat_dim = int(getattr(extractor_cls, "n_features", 0))
    if feat_dim not in _SUPPORTED_FEATURE_DIMS:
        raise ValueError(
            f"fast path supports feature dims {_SUPPORTED_FEATURE_DIMS}, "
            f"got {feat_dim}.")
    if int(getattr(model_obj.model, "input_dim", feat_dim)) != feat_dim:
        raise ValueError(
            f"feature extractor produces {feat_dim} dims but model expects "
            f"{model_obj.model.input_dim}.")

    mode = spec["head_kind"]
    if out_mode is not None:
        wanted = _HEAD_ALIASES.get(str(out_mode).lower(), out_mode)
        if wanted != mode:
            detected = {OUTPUT_BP3: "bp3", OUTPUT_BP3D: "bp3d",
                        OUTPUT_BP3R: "bp3r", OUTPUT_NB2: "nb2"}[mode]
            raise ValueError(
                f"out_mode={out_mode!r} contradicts the model head "
                f"(detected {detected}).")

    X = adata.layers["dense_expr"]
    if hasattr(X, "toarray"):
        X = X.toarray()
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    n_cells, n_vars = adata.n_obs, adata.n_vars

    nbr_idx = np.ascontiguousarray(adata.uns["neighbor_indices"], dtype=np.int32)
    nbr_w, uniform = prepare_weights(adata.uns["neighbor_distances"])
    libz = np.ascontiguousarray(adata.obs["library_size_logz"].values, dtype=np.float32)
    prev = np.ascontiguousarray(adata.var["expr_cell_pcnt"].values, dtype=np.float32)

    if all_genes is None:
        all_genes = np.arange(n_vars)
    else:
        all_genes = np.asarray(all_genes)

    if n_threads is None:
        n_threads = max(1, (os.cpu_count() or 2) // 2)
    nb.set_num_threads(int(n_threads))

    keys = list(spec["param_names"]) + (["zi_pi"] if spec["has_gate"] else [])
    full_coverage = len(all_genes) == n_vars
    if in_memory:
        if full_coverage:
            out = {k: np.empty((n_cells, n_vars), dtype=np.float32)
                   for k in keys}
        else:
            out = {k: np.zeros((n_cells, n_vars), dtype=np.float32) - 1
                   for k in keys}
    else:
        if out_dir is None:
            out_dir = tempfile.mkdtemp(prefix="burstkin_fast_")
        else:
            os.makedirs(out_dir, exist_ok=True)
        out = {}
        for k in keys:
            mm = _open_out(os.path.join(out_dir, f"{k}.npy"), (n_cells, n_vars))
            if not full_coverage:
                mm[:] = -1
            out[k] = mm

    (w1, b1, w2, b2, w3, b3, w4, b4, spec) = _model_arrays(model_obj)
    param_names = spec["param_names"]
    n_params = spec["n_params"]
    has_gate = spec["has_gate"]
    # The fused kernel takes fixed positional arrays; the NB2 family does not
    # use out2 and models without a gate do not use out_gate.
    out0 = out[param_names[0]]
    out1 = out[param_names[1]]
    out2 = out[param_names[2]] if n_params > 2 else \
        np.empty((1, 1), dtype=np.float32)
    out_gate = out["zi_pi"] if has_gate else np.empty((1, 1), dtype=np.float32)
    feats = np.empty((n_cells, block, feat_dim), dtype=np.float32)

    t_setup = time.perf_counter() - t0
    t_feat = 0.0
    t_mlp = 0.0
    for s in range(0, len(all_genes), block):
        gg = all_genes[s:s + block]
        if len(gg) != gg[-1] - gg[0] + 1:
            # non-contiguous block (subset input): one gene at a time
            for g in gg:
                t1 = time.perf_counter()
                _features_block_kernel(X, nbr_idx, nbr_w, uniform, int(g),
                                       int(g) + 1, libz, prev, feats[:, :1, :])
                _mlp_block_kernel(feats[:, 0, :], n_cells, 1, int(g), feat_dim,
                                  w1, b1, w2, b2, w3, b3, w4, b4,
                                  out0, out1, out2, out_gate,
                                  mode, n_params, has_gate)
                t_feat += time.perf_counter() - t1
            continue
        g0, g1 = int(gg[0]), int(gg[-1]) + 1
        B = g1 - g0
        fbuf = feats if B == block else feats[:, :B, :]
        t1 = time.perf_counter()
        _features_block_kernel(X, nbr_idx, nbr_w, uniform, g0, g1, libz, prev,
                               fbuf)
        t2 = time.perf_counter()
        _mlp_block_kernel(fbuf.reshape(n_cells * B, feat_dim),
                          n_cells * B, B, g0, feat_dim,
                          w1, b1, w2, b2, w3, b3, w4, b4,
                          out0, out1, out2, out_gate,
                          mode, n_params, has_gate)
        t3 = time.perf_counter()
        t_feat += t2 - t1
        t_mlp += t3 - t2

    # Non-uniform cells already use the tie-invariant merge in-kernel.  For the
    # rare case of a few such cells, re-run them with the production extractor
    # and torch model to remove the residual float32/fast-MLP difference.
    nonuni = np.where(~uniform)[0]
    t_fix = 0.0
    if len(nonuni) and len(nonuni) <= 64:
        t1 = time.perf_counter()
        _fixup_nonuniform_production(adata, model_obj, nonuni, out, all_genes,
                                     extractor_cls)
        t_fix = time.perf_counter() - t1

    # Data written to the memmaps is visible through the page cache without an
    # explicit flush; callers that need the bytes on disk can flush themselves.
    t_total = time.perf_counter() - t0
    if verbose:
        print(f"--- fast predict: {n_cells} cells x {len(all_genes)} genes, "
              f"features={getattr(extractor_cls, 'feature_name', '?')} "
              f"({feat_dim}d), block={block}, threads={n_threads} ---")
        print(f"setup {t_setup:.2f}s | features {t_feat:.2f}s | "
              f"mlp {t_mlp:.2f}s | non-uniform cells {len(nonuni)} | "
              f"fix-up {t_fix:.2f}s | total {t_total:.2f}s")
        if not in_memory:
            print(f"output memmaps in {out_dir}")
    return out
