# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import torch
import math
import gc
from torch.optim.lr_scheduler import CosineAnnealingLR
from joblib import Parallel, delayed
import random
from .utils import cutoff_sampling, get_device
from .features import get_feature_extractor, feature_name_from_extractor
from .models import sckModel, DIRECT_MODEL_NAMES, PRIOR_MODEL_NAMES

# New training runs default to the validated BP3D + V3 configuration.  The B
# prior is off by default (DEFAULT_LOSS_KWARGS).
DEFAULT_MODEL_NAME = "BP3D"
DEFAULT_FEATURE_SET = "v3"

# -------------------- Early stopping --------------------
class EarlyStopper:
    """Early-stopping controller based on a sliding-window mean.

    Monitors the training loss and triggers early stopping when the loss
    shows no significant improvement (improvement < min_delta) over
    `patience` consecutive windows.

    Parameters
    ----------
    model : nn.Module
        PyTorch model being trained (used to save checkpoints).
    optimizer : Optimizer
        Optimizer (used to save state).
    window_size : int, default=10
        Sliding window size used to smooth the loss curve.
    patience : int, default=20
        Number of consecutive windows without improvement before early stopping.
    min_delta : float, default=0.1
        Minimum loss decrease required to count as an "improvement".
    """
    def __init__(self, model, optimizer, window_size=10, patience=20, min_delta=0.1):
        self.window_size = window_size
        self.patience = patience
        self.min_delta = min_delta
        self.model = model
        self.optimizer = optimizer
        self.loss_raw = []
        self.window_means = []
        self.no_improve_count = 0

    def check_stop(self, current_loss):
        """Check whether the early-stopping condition is met.

        Parameters
        ----------
        current_loss : float
            Mean loss of the current step.

        Returns
        -------
        stop : bool
            True if training should stop.
        """
        self.loss_raw.append(current_loss)

        if len(self.loss_raw) < self.window_size:
            return False

        current_mean = np.mean(self.loss_raw[-self.window_size:])
        self.window_means.append(current_mean)

        if len(self.window_means) >= 2:
            improvement = self.window_means[-2] - current_mean
            if improvement < self.min_delta:
                self.no_improve_count += 1
                if self.no_improve_count >= self.patience:
                    return True
            else:
                self.no_improve_count = 0
        return False

def create_stratified_groups(x, y, n_groups):
    """Sort by y in descending order, split evenly into n_groups, shuffle within groups.

    Used for gene stratified sampling: sort by expression prevalence
    (expr_cell_pcnt) so that high- and low-expressed genes are distributed
    evenly across each mini-batch, ensuring every step covers genes at
    different expression levels.

    Parameters
    ----------
    x : ndarray
        Array of elements to group (e.g. gene indices).
    y : ndarray
        Values used for sorting (e.g. fraction of expressing cells), in descending order.
    n_groups : int
        Number of groups.

    Returns
    -------
    groups : list of ndarray
        List of grouped arrays, each shuffled internally.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    sorted_idx = np.argsort(-y)
    sorted_x = x[sorted_idx]
    groups = np.array_split(sorted_x, n_groups)
    shuffled_groups = [np.random.permutation(g) for g in groups]
    return shuffled_groups


def train(
    adata,
    lr=3e-3,
    target_sum=None,
    min_nonzero_rate=0.01,
    l2_lambda=1e-4,
    smooth_lambda=1e-4,
    device=None,
    max_epochs=300,
    min_epochs=100,
    n_genes=200,
    n_cells=200,
    gpu_batch_size=4096,
    print_loss=False,
    min_delta=0.01,
    min_pcnt=0.02,
    patience=40,
    dropout_rate=0,
    train_cells=None,
    *,
    model_name=None,
    feature_extractor=None,
    loss_kwargs=None,
    prior_b_weight=None,
    prior_b_mean=None,
    prior_b_sd=None,
    input_dim=None,
):
    """Entry point for burstkin model training.

    Two-level training loop:
    - Outer (Super-Epoch): re-run stratified sampling of all genes each time,
      and re-initialize the learning rate scheduler.
    - Inner (Step/Mini-Epoch): train each gene group in turn. Within each step:
      1. Draw n_genes genes from the current gene set
      2. Draw n_cells cells per gene using cutoff_sampling
      3. Extract 26-dim (V1) or 31-dim (V3) features
      4. Compute the selected model's NLL + regularisation loss
      5. Update via gradient accumulation

    Parameters
    ----------
    adata : AnnData
        Preprocessed data (must contain counts, neighbor_means, neighbor_indices, etc.).
    lr : float, default=3e-3
        Adam optimizer learning rate.
    target_sum : float, optional
        Target value for library size normalization. If None, uses the median of library_size.
    min_nonzero_rate : float, default=0.01
        Minimum non-zero expression fraction per gene among sampled cells; genes below this are skipped.
    l2_lambda : float, default=1e-4
        L2 regularization coefficient.
    smooth_lambda : float, default=1e-4
        Jacobian smoothing coefficient.
    dropout_rate : {0, None, float}, default=0
        Technical dropout (zero-inflation) handling:
        - 0        : disabled (standard BP3);
        - None     : automatically learn the global dropout function π = sigmoid(w0+w1·log(lib)+w2·log(μ));
        - other (0,1): use a fixed dropout probability.
    device : str, optional
        Training device ('cuda' / 'cpu'); auto-detected by default.
    max_epochs : int, default=300
        Maximum number of training epochs.
    min_epochs : int, default=100
        Minimum number of training epochs (early stopping will not trigger before reaching this).
    n_genes : int, default=200
        Number of genes sampled per step.
    n_cells : int, default=200
        Number of cells sampled per gene.
    gpu_batch_size : int, default=4096
        Batch size for the GPU forward pass (total batch = n_genes × n_cells;
        gradient accumulation is applied automatically when this size is exceeded).
    print_loss : bool, default=False
        Whether to print the loss every 50 epochs.
    min_delta : float, default=0.01
        Minimum loss decrease threshold for early stopping.
    min_pcnt : float, default=0.02
        Minimum expressing-cell fraction for gene filtering (genes with
        expr_cell_pcnt < this value are excluded from training).
    patience : int, default=40
        Patience (number of epochs) for early stopping.
    train_cells : array-like of int, optional
        Indices of cells that may be sampled during training. If None, all
        cells are used (the historical behaviour). Held-out cells should be
        excluded here and used only for evaluation.
    model_name : {"BP3", "BP3D", "ZBP3", "ZBP3D", "NB2", "ZNB2", "NB2D", "ZNB2D"}, default="BP3D"
        Keyword-only model variant selected through :class:`burstkin.models.sckModel`.
        The default is the validated BP3D direct-axis head.  Pass ``"BP3"``
        explicitly to reproduce the historical 26-feature, no-prior model.
    feature_extractor : {"v1", "v3"} or extractor class, default="v3" for D models
        Feature set.  ``"v1"`` is the original 26-dim extractor; ``"v3"`` adds
        zero fraction, Fano, CV^2, skewness and excess kurtosis (31 dims).
        When omitted, the four direct models (BP3D/ZBP3D/NB2D/ZNB2D) use
        ``"v3"`` and the legacy models use ``"v1"``.
    loss_kwargs : dict, optional
        Extra loss arguments forwarded to :class:`sckModel`.  For BP3D and
        ZBP3D the defaults are ``prior_b_mean=log(0.3)``, ``prior_b_sd=1.0``
        and ``prior_b_weight=0.0`` (prior off).
    prior_b_weight, prior_b_mean, prior_b_sd : float, optional
        Convenience overrides for the Gaussian prior on ``log B`` in BP3D and
        ZBP3D (weight, mean and standard deviation; natural-log units).
        NB2D/ZNB2D have no prior.
    input_dim : int, optional
        Explicit input dimension.  Must agree with the extractor's
        ``n_features`` when provided.

    Returns
    -------
    model : sckModel
        Trained model, containing:
        - model.model: trained predictor (DirectBurstPredictor3 by default)
        - model.feature_name / model.input_dim: feature metadata for prediction
        - model.loss_history: pd.DataFrame with the loss record for each step
    """
    device = device if device is not None else get_device()
    target_batch_size = n_genes * n_cells

    if train_cells is None:
        train_cell_indices = None
        n_train_cells = adata.n_obs
    else:
        train_cell_indices = np.asarray(train_cells, dtype=np.int64)
        if train_cell_indices.ndim != 1:
            raise ValueError("train_cells must be a 1-D array of cell indices")
        if train_cell_indices.size == 0:
            raise ValueError("train_cells must not be empty")
        if train_cell_indices.min() < 0 or train_cell_indices.max() >= adata.n_obs:
            raise ValueError("train_cells contains an out-of-range cell index")
        n_train_cells = train_cell_indices.size

    if target_sum is None:
        # target_sum = np.percentile(adata.obs['library_size'], 75)
        target_sum = np.median(adata.obs['library_size'])

    # --- Model / feature defaults and loss overrides ---
    if model_name is None:
        model_name = DEFAULT_MODEL_NAME
    if feature_extractor is None:
        feature_extractor = (DEFAULT_FEATURE_SET
                             if model_name in DIRECT_MODEL_NAMES else "v1")
    extractor_cls = get_feature_extractor(feature_extractor)
    feature_name = feature_name_from_extractor(extractor_cls)
    extractor_dim = int(getattr(extractor_cls, "n_features", 26))
    if input_dim is not None and int(input_dim) != extractor_dim:
        raise ValueError(
            f"input_dim={input_dim} does not match feature set "
            f"{feature_name!r} ({extractor_dim} dims).")
    input_dim = extractor_dim

    loss_kwargs = dict(loss_kwargs or {})
    prior_overrides = {
        "prior_b_weight": prior_b_weight,
        "prior_b_mean": prior_b_mean,
        "prior_b_sd": prior_b_sd,
    }
    for key, value in prior_overrides.items():
        if value is not None:
            if model_name not in PRIOR_MODEL_NAMES:
                raise ValueError(
                    f"{key} is only supported by model_name in "
                    f"{list(PRIOR_MODEL_NAMES)} (got {model_name!r}).")
            loss_kwargs[key] = float(value)

    model = sckModel(name=model_name, input_dim=input_dim,
                     l2_lambda=l2_lambda,
                     smooth_lambda=smooth_lambda, target_sum=target_sum,
                     dropout_rate=dropout_rate, loss_kwargs=loss_kwargs,
                     feature_name=feature_name)

    model.model = model.model.to(device)
    optimizer = torch.optim.Adam(model.model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Early stopping initialization
    try:
        early_stopper = EarlyStopper(model.model, optimizer, window_size=10, patience=patience, min_delta=min_delta)
    except NameError:
        print("Warning: EarlyStopper definition missing, skipping early stopping.")
        class MockStopper:
            def __init__(self, patience): self.no_improve_count = 0; self.patience = patience
            def check_stop(self, loss):
                self.no_improve_count += 1
                return self.no_improve_count > self.patience * 10 
        early_stopper = MockStopper(patience)


    # --- I. Gene pre-filtering ---
    all_genes_idx = np.where(adata.var['expr_cell_pcnt'] > min_pcnt)[0]
    n_gene_groups = n_genes
    
    max_steps_per_super_epoch = math.ceil(len(all_genes_idx) / n_gene_groups)

    print("\n--- Training configuration ---")
    print(f"Model: {model.name}")
    print(f"Features: {model.feature_name} ({model.input_dim}-dim)")
    print(f"Total training epoch limit: {max_epochs}")
    print(f"Steps per Super-Epoch: {max_steps_per_super_epoch}")
    print(f"Target Batch Size: {target_batch_size}")
    print(f"Training cells: {n_train_cells} / {adata.n_obs}")

    super_epoch = 0
    current_epoch = 0 

    neighbor_indices = adata.uns['neighbor_indices']
    neighbor_distances = adata.uns['neighbor_distances']

    extractor = extractor_cls(adata)
    # List used to store the history records
    history_list = []
    early_stopped = False
    # --- II. Outer loop (Super-Epoch) ---
    while current_epoch < max_epochs and not early_stopped:

        # 1. --- Re-grouping ---
        try:
            gene_groups = create_stratified_groups(
                all_genes_idx, 
                adata.var['expr_cell_pcnt'].iloc[all_genes_idx].values, 
                n_gene_groups
            )
        except NameError:
            print("Error: create_stratified_groups definition missing, cannot perform stratified sampling.")
            return model

        # 2. Re-initialize the learning rate scheduler
        scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=max_steps_per_super_epoch, 
            eta_min=1e-3 
        )
        
        if print_loss:
             print(f"\n--- Super-Epoch {super_epoch + 1}: re-grouped, starting {max_steps_per_super_epoch} Steps of training ---")

        # 3. --- Inner training loop (Steps/Mini-Epochs) ---
        for step in range(max_steps_per_super_epoch):
            
            if current_epoch >= max_epochs:
                break 
            
            model.model.train()
            total_loss = 0.0
            
            k = step 
            
            # --- Step 1 & 2: gene sampling, cell sampling and feature extraction ---
            current_genes = [group[k % len(group)] for group in gene_groups]
            current_genes = np.array(current_genes, dtype=int)
            
            features_np_full = np.zeros((target_batch_size, model.input_dim), dtype=np.float32)
            x_obs_np_full = np.zeros(target_batch_size, dtype=np.float32)
            library_size_np_full = np.zeros(target_batch_size, dtype=np.float32)

            n_success_genes = 0
            
            for gene_idx_in_batch, g in enumerate(current_genes):
                
                # Cell sampling: use cutoff_sampling, restricted to train_cells
                try:
                    if train_cell_indices is None:
                        sampling_values = adata.layers["neighbor_means"][:, g].flatten()
                        cell_indices = cutoff_sampling(sampling_values, 10, n_cells)
                    else:
                        sampling_values = np.asarray(
                            adata.layers["neighbor_means"][train_cell_indices, g]
                        ).flatten()
                        sampled_positions = cutoff_sampling(sampling_values, 10, n_cells)
                        cell_indices = train_cell_indices[sampled_positions]
                except NameError:
                    print("Error: cutoff_sampling definition missing.")
                    return model

                # Non-zero fraction check
                if np.sum(adata.layers['counts'][cell_indices, g].toarray().flatten() > 0) / n_cells < min_nonzero_rate:
                    continue

                # Feature extraction: use extractor
                try:
                    features1 = extractor.extract(cell_indices, np.full_like(cell_indices, g))
                except NameError:
                    print("Error: extract_graph_features_numba definition missing. Make sure it is imported.")
                    return model

                # Data filling
                features1 = np.asarray(features1, dtype=np.float32)
                
                i = n_success_genes * n_cells
                j = i + n_cells
                
                features_np_full[i:j, :] = features1
                x_obs_np_full[i:j] = adata.layers['counts'][cell_indices, g].toarray().flatten().astype(np.float32)
                library_size_np_full[i:j] = adata.obs['library_size'].iloc[cell_indices].values.astype(np.float32)

                n_success_genes += 1
            
            actual_batch_size = n_success_genes * n_cells

            if actual_batch_size == 0:
                if print_loss:
                    print(f"Step {step + 1}: Warning: all genes were skipped due to too-low non-zero fraction. Skipping this Step.")
                current_epoch += 1
                scheduler.step()
                continue
            
            # Truncate data to the number of successful genes
            features_np_full = features_np_full[:actual_batch_size]
            x_obs_np_full = x_obs_np_full[:actual_batch_size]
            library_size_np_full = library_size_np_full[:actual_batch_size]
            
            
            # Random shuffle inside the Target Batch (SGD optimization)
            shuffle_idx = np.random.permutation(actual_batch_size)
            
            features_np_full = features_np_full[shuffle_idx]
            x_obs_np_full = x_obs_np_full[shuffle_idx]
            library_size_np_full = library_size_np_full[shuffle_idx]
            
            optimizer.zero_grad(set_to_none=True)
            total_batches_processed = 0
            
            # --- Step 3: gradient accumulation loop ---
            ACCUMULATION_STEPS_ACTUAL = math.ceil(actual_batch_size / gpu_batch_size)

            step_losses = {}
            for j in range(0, actual_batch_size, gpu_batch_size):
                end_j = min(j + gpu_batch_size, actual_batch_size)

                # Slice data and convert to Tensor
                features = torch.from_numpy(features_np_full[j:end_j]).float().to(device)
                x_obs = torch.from_numpy(x_obs_np_full[j:end_j]).float().to(device)
                library_size = torch.from_numpy(library_size_np_full[j:end_j]).float().to(device)

                loss, loss_components = model.loss_fn(model.model, features, x_obs, library_size)

                # Accumulate every component reported by the selected loss.
                for k, v in loss_components.items():
                    step_losses[k] = step_losses.get(k, 0.0) + float(v.item())

                (loss / ACCUMULATION_STEPS_ACTUAL).backward()
                total_loss += loss.item()
                total_batches_processed += 1

            # Weight update
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            # --- Compute average loss and proportions ---
            if total_batches_processed > 0:
                avg_loss = {k: v / total_batches_processed for k, v in step_losses.items()}
                total_val = avg_loss["total"]

                # Build the record for this row.  The optional "prior" component
                # is present only for models that use it (currently BP3D).
                record = {
                    "epoch": current_epoch + 1,
                    "super_epoch": super_epoch + 1,
                    "step": step + 1,
                }
                for name in ("total", "nll", "l2", "smooth", "prior"):
                    if name in avg_loss:
                        record[f"loss_{name}"] = avg_loss[name]
                for name in ("nll", "l2", "smooth", "prior"):
                    if name in avg_loss:
                        record[f"pcnt_{name}"] = (
                            (avg_loss[name] / total_val) * 100 if total_val else 0.0)
                record["lr"] = optimizer.param_groups[0]['lr']
                history_list.append(record)
                avg_step_loss = avg_loss["total"] # used for early stopping check
            else:
                avg_step_loss = 0.0
                    
            # --- Loss, early stopping and scheduling (per Step) ---
            avg_step_loss = total_loss / total_batches_processed if total_batches_processed > 0 else 0.0
            
            if print_loss and current_epoch % 50 == 0:
                print(f"Epoch {current_epoch+1:03d}/{max_epochs} (Super-Epoch {super_epoch+1}, Step {step+1}/{max_steps_per_super_epoch}) | Loss: {avg_step_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            if device == 'cuda': torch.cuda.empty_cache()
            gc.collect() 
            # Early stopping check
            model.loss_history.append(avg_step_loss)
            if current_epoch >= min_epochs and early_stopper.check_stop(avg_step_loss):
                print(f"Early stopping triggered at total Epoch {current_epoch+1}")
                early_stopped = True
                break
                
            scheduler.step() 
            current_epoch += 1 
        
        super_epoch += 1 

    model.loss_history = pd.DataFrame(history_list)
    print(f"\nTraining complete. Reached maximum Epochs {max_epochs}.")
    return model
