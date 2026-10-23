# -*- coding: utf-8 -*-
"""BurstKin — per-cell transcriptional burst kinetics.

Infer transcriptional burst kinetics parameters from local-neighborhood expression distributions of single-cell RNA-seq data.

Core workflow:
    read_data → preprocess → train → predict → analyze

Main modules:
    data     data reading and preprocessing (Cell Ranger H5, mtx)
    features  26-dim (V1) / 31-dim (V3) KNN neighborhood features (Numba-accelerated)
    models    Beta-Poisson burst models (BP3, direct-axis BP3D, NB2 variants)
    train    training pipeline (stratified sampling + gradient accumulation + early stopping)
    predict  parallel inference (Joblib + Numba)
    moments  moment estimation methods (local/global, NB/BP)
    simulate simulate scRNA-seq data from burst parameters
    spatial  spatial autocorrelation analysis (Moran's I)
    debulk   pseudo-bulk simulation and deconvolution (experimental)
    velocity burst velocity inference and scVelo integration (moments/stream/overlap)
"""

__version__ = "0.1.0"

from .utils import get_device, set_global_seed
from .data import (read_cellranger_h5, read_cellranger_3files, preprocess_data,
                   reclust, subset_feature_neighbors)
from .features import (PointFeatureExtractor, PointFeatureExtractorV3,
                       get_feature_extractor)
from .models import (sckModel, BetaPoissonPredictor3, DirectBurstPredictor3,
                     DirectBetaPoissonNLL3, ZifBetaPoissonPredictor3,
                     ZifDirectBurstPredictor3, ZifDirectBetaPoissonNLL3,
                     NegativeBinomialPredictor2, ZifNegativeBinomialPredictor2,
                     DirectNegativeBinomialPredictor2,
                     ZifDirectNegativeBinomialPredictor2,
                     DirectNegativeBinomialNLLLoss2,
                     ZifDirectNegativeBinomialNLLLoss2,
                     DIRECT_MODEL_NAMES, PRIOR_MODEL_NAMES,
                     DEFAULT_LOSS_KWARGS, PRIOR_B_MEAN, PRIOR_B_SD,
                     PRIOR_B_WEIGHT)
from .train import train
from .predict import predict
from .simulate import simulate_nb2, simulate_bp3
from .spatial import calculate_moran_i
from .velocity import compute_burst_velocity, velocity_coherence
