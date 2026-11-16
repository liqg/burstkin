# -*- coding: utf-8 -*-
"""Deprecated compatibility shim for :mod:`burstkin.velocity_metrics`.

All implementations now live in :mod:`burstkin.velocity`; import from there.
This module is kept for one release so existing imports keep working.
"""

from .velocity import (
    cross_boundary_correctness,
    inner_cluster_coh,
    lineage_consistency,
    top_target_accuracy,
    velocity_consistency,
)

__all__ = [
    "cross_boundary_correctness",
    "inner_cluster_coh",
    "velocity_consistency",
    "lineage_consistency",
    "top_target_accuracy",
]
