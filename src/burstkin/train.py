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

# Public training defaults to NB2D + V3.  Only BP3R and NB2D are exposed by
# the public factory; BP3K/BP3D/NB2R remain internal comparator variants.
DEFAULT_MODEL_NAME = "NB2D"
DEFAULT_FEATURE_SET = "v3"

# -------------------- Training --------------------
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
    max_epochs=600,
    min_epochs=0,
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
        Deprecated as a free parameter. It is fixed to
        ``median(adata.obs['library_size'])`` so the model's depth reference
        matches the velocity null. If provided, it must equal that median
        within 1e-6; otherwise a ValueError is raised. The effective value is
        stored in ``adata.uns['burstkin_target_sum']`` for velocity.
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
    max_epochs : int, default=600
        Fixed number of training steps. Training always runs this budget; there
        is no early stopping.
    min_epochs : int, default=0
        Deprecated and ignored; retained for API compatibility.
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
        Deprecated and ignored; retained for API compatibility.
    min_pcnt : float, default=0.02
        Minimum expressing-cell fraction for gene filtering (genes with
        expr_cell_pcnt < this value are excluded from training).
    patience : int, default=40
        Deprecated and ignored; retained for API compatibility.
    train_cells : array-like of int, optional
        Indices of cells that may be sampled during training. If None, all
        cells are used (the historical behaviour). Held-out cells should be
        excluded here and used only for evaluation.
    model_name : {"BP3R", "NB2D"}, default="NB2D"
        Keyword-only public model variant selected through
        :class:`burstkin.models.sckModel`.  Other registry variants are
        internal/comparator-only and are rejected by the public factory.
    feature_extractor : {"v1", "v3"} or extractor class, default="v3"
        Feature set.  ``"v1"`` is the original 26-dim extractor; ``"v3"`` adds
        zero fraction, Fano, CV^2, skewness and excess kurtosis (31 dims).
    loss_kwargs : dict, optional
        Extra loss arguments forwarded to :class:`sckModel`.  The optional
        Gaussian prior is only implemented by the internal BP3D comparator,
        which is not a public ``model_name``.
    prior_b_weight, prior_b_mean, prior_b_sd : float, optional
        Convenience overrides for the Gaussian prior on ``log B`` in the
        internal BP3D comparator (weight, mean and standard deviation;
        natural-log units).  The public BP3R/NB2D models have no prior.
    input_dim : int, optional
        Explicit input dimension.  Must agree with the extractor's
        ``n_features`` when provided.

    Returns
    -------
    model : sckModel
        Trained model, containing:
        - model.model: trained predictor (BetaPoissonPredictor3 by default)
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

    # The model's depth reference must match the velocity null: both use the
    # median total library size of this dataset.  Do not allow an arbitrary
    # override; a mismatch silently rescales ne and invalidates raw-R^2.
    target_sum_required = float(np.median(adata.obs['library_size']))
    if not np.isfinite(target_sum_required) or target_sum_required <= 0:
        raise ValueError(
            "median(adata.obs['library_size']) must be finite and positive "
            "to define the velocity null")
    if target_sum is not None and not np.isclose(
            float(target_sum), target_sum_required, rtol=1e-6, atol=1e-6):
        raise ValueError(
            "target_sum is fixed to median(library_size)="
            f"{target_sum_required:.6g} for the velocity null; got "
            f"{float(target_sum):.6g}. Pass None or the same median.")
    target_sum = target_sum_required
    adata.uns["burstkin_target_sum"] = float(target_sum)

    # --- Model / feature defaults and loss overrides ---
    if model_name is None:
        model_name = DEFAULT_MODEL_NAME
    if feature_extractor is None:
        feature_extractor = DEFAULT_FEATURE_SET
    extractor_cls = get_feature_extractor(feature_extractor)
    feature_name = feature_name_from_extractor(extractor_cls)
    extractor_dim = int(getattr(extractor_cls, "n_features", 26))
    if input_dim is not None and int(input_dim) != extractor_dim:
        raise ValueError(
            f"input_dim={input_dim} does not match feature set "
            f"{feature_name!r} ({extractor_dim} dims).")
    input_dim = extractor_dim

    loss_kwargs = dict(loss_kwargs or {})
    if "target_sum" in loss_kwargs:
        raise ValueError(
            "target_sum must not be passed through loss_kwargs; it is fixed "
            "to median(library_size) for the velocity null")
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
    # --- II. Outer loop (Super-Epoch) ---
    while current_epoch < max_epochs:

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
                avg_step_loss = avg_loss["total"]  # history logging
            else:
                avg_step_loss = 0.0
                    
            # --- Loss and scheduling (per Step) ---
            avg_step_loss = total_loss / total_batches_processed if total_batches_processed > 0 else 0.0
            
            if print_loss and current_epoch % 50 == 0:
                print(f"Epoch {current_epoch+1:03d}/{max_epochs} (Super-Epoch {super_epoch+1}, Step {step+1}/{max_steps_per_super_epoch}) | Loss: {avg_step_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            if device == 'cuda': torch.cuda.empty_cache()
            gc.collect()
            model.loss_history.append(avg_step_loss)

            scheduler.step()
            current_epoch += 1
        
        super_epoch += 1 

    model.loss_history = pd.DataFrame(history_list)
    print(f"\nTraining complete. Reached maximum Epochs {max_epochs}.")
    return model
