# -*- coding: utf-8 -*-
"""BurstKin — per-cell transcriptional burst kinetics.

Infer transcriptional burst kinetics parameters from local-neighborhood expression distributions of single-cell RNA-seq data.

Core workflow:
    read_data → preprocess → train → predict → analyze

Main modules:
    data     data reading and preprocessing (Cell Ranger H5, mtx)
    features  26-dim (V1) / 31-dim (V3) KNN neighborhood features (Numba-accelerated)
    models    public burst models (BP3R, NB2D); internal/comparator variants remain private
    train    training pipeline (stratified sampling + gradient accumulation, fixed budget)
    predict  parallel inference (Joblib + Numba)
    moments  moment estimation methods (local/global, NB/BP)
    simulate simulate scRNA-seq data from burst parameters
    spatial  spatial autocorrelation analysis (Moran's I)
    debulk   pseudo-bulk simulation and deconvolution (experimental)
    graph    preprocessing + feature/velocity graph construction (no clustering)
    velocity burst velocity inference, velocity graph/embedding, cluster
             transitions and direction metrics
    pipeline one-call graph -> train -> predict -> burst_velocity wrapper
    burst_velo deprecated one-call HVG-only pipeline (kept for migration)
    denoise  derived burst quantities (F, B, pon) and denoised expression
    nulls    strict-null BP3 resampling and per-gene count shuffling
    metrics  calibration, reconstruction error, kNN retention and shuffle curves
    lineage  interweaving, transition enrichment and edge orientation
"""

__version__ = "0.2.0"

from . import denoise, lineage, metrics, nulls, velocity, velocity_metrics

from .utils import get_device, set_global_seed
from .data import (read_cellranger_h5, read_cellranger_3files, preprocess_data,
                   reclust, subset_feature_neighbors, extract_knn_arrays,
                   compute_neighbor_means)
from .graph import build_graph
from .pipeline import run_velocity_pipeline
from .features import (PointFeatureExtractor, PointFeatureExtractorV3,
                       get_feature_extractor)
from .models import (sckModel, BetaPoissonPredictor3, DirectBurstPredictor3,
                     DirectBetaPoissonNLL3, RatioBurstPredictor3,
                     RatioBetaPoissonNLL3, NegativeBinomialPredictor2,
                     DirectNegativeBinomialPredictor2,
                     DirectNegativeBinomialNLLLoss2, NB2RDirectPredictor,
                     NB2RDirectNLLLoss,
                     DIRECT_MODEL_NAMES, PRIOR_MODEL_NAMES,
                     DEFAULT_LOSS_KWARGS, PRIOR_B_MEAN, PRIOR_B_SD,
                     PRIOR_B_WEIGHT)
from .train import train
from .predict import predict, DEFAULT_USE_FAST
from .simulate import simulate_nb2, simulate_bp3
from .spatial import calculate_moran_i
from .velocity import (burst_velocity, cluster_transitions,
                       ClusterTransitions, compute_burst_velocity,
                       cross_boundary_correctness, inner_cluster_coh,
                       lineage_consistency, run_moments,
                       smooth_velocity_field, top_target_accuracy,
                       velocity_coherence, velocity_consistency,
                       velocity_embedding, velocity_graph)
from .denoise import derived_parameters, denoised_expression
from .nulls import strict_null, count_shuffle
from .metrics import (calibration, reconstruction_error, knn_retention,
                      gene_shuffle_curve)
from .lineage import interweave_matrix, enrichment_matrix, orient_edges
from .burst_velo import burst_velo
