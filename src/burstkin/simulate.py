# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score
from anndata import AnnData
from scipy.sparse import spmatrix
from scipy.stats import nbinom
from scipy.stats import beta, poisson
from typing import Optional, Sequence, Union

def simulate_nb2(adata):
    """Generate simulated counts from the NB2 (Negative Binomial 2-parameter) model.

    Simulation logic:
        X ~ NB(r, p),  where r = burst frequency, p = 1/(1+burst size)

    Parameters
    ----------
    adata : AnnData
        AnnData object containing burst parameters.

    Returns
    -------
    sim_matrix : ndarray, shape (n_cells, n_genes)
        Simulated count matrix.
    """
    kon = adata.layers['kon']
    koff = adata.layers['koff']
    ksyn = adata.layers['ksyn']
    bfreq = (kon * koff) / (kon + koff)
    bsize = ksyn / koff
    p = 1.0 / (1.0 + bsize)
    sim_matrix = nbinom.rvs(bfreq, p)
    return sim_matrix


def simulate_bp3(adata, target_sum=1e4, use_real_libsize=True):
    r"""Generate simulated counts from the BP3 (Beta-Poisson 3-parameter) model.

    Simulation logic:
        z ~ Beta(kon, koff)
        X ~ Poisson(z · ksyn_eff)

    where ksyn_eff = ksyn · (library_size / target_sum) is
    the effective synthesis rate corrected by the true library size, bringing the simulated variance closer to real data.

    Parameters
    ----------
    adata : AnnData
        AnnData object containing BP3-predicted burst parameters.
    target_sum : float, default=1e4
        Library-size normalization target used during training.
    use_real_libsize : bool, default=True
        Whether to scale ksyn by the true library size. If False,
        the trained ksyn (normalized scale) is used directly.

    Returns
    -------
    sim_matrix : ndarray, shape (n_cells, n_genes)
        Simulated count matrix.
    """
    kon = adata.layers['kon']
    koff = adata.layers['koff']
    ksyn = adata.layers['ksyn']

    if use_real_libsize and 'library_size' in adata.obs:
        lib_size = adata.obs['library_size'].values[:, None]  # (n_cells, 1)
        ksyn_eff = ksyn * (lib_size / target_sum)
    else:
        ksyn_eff = ksyn

    z = beta.rvs(kon, koff)
    lam = z * ksyn_eff
    sim_matrix = poisson.rvs(lam)
    return sim_matrix


