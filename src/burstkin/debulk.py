# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import scanpy as sc

def generate_pseudo_bulk(adata, cell_type_col, proportions_dict, num_cells_per_bulk=5000):
    """
    adata: Scanpy AnnData object (containing raw counts)
    cell_type_col: name of the column storing cell types, e.g. 'cell_type'
    proportions_dict: {cell type: proportion}, e.g. {'T_cell': 0.3, 'B_cell': 0.7}
    num_cells_per_bulk: total number of single cells contained in each simulated bulk sample
    """
    bulk_counts = np.zeros(adata.shape[1])
    
    # Ensure raw counts are used (not normalized)
    X_counts = adata.layers['counts']
    import scipy.sparse as sp
    if sp.issparse(X_counts):
        X_counts = X_counts.toarray()    
        
    genes = adata.var_names
    
    print(f"Generating pseudo-bulk with target proportions: {proportions_dict}")
    
    total_sampled = 0
    for cell_type, prop in proportions_dict.items():
        n_cells = int(prop * num_cells_per_bulk)
        
        # Get indices of all cells of this type
        type_indices = np.where(adata.obs[cell_type_col] == cell_type)[0]

        # Random sampling (with or without replacement; with replacement captures more diversity)
        sampled_indices = np.random.choice(type_indices, size=n_cells, replace=True)

        # Sum the expression of the sampled cells
        bulk_counts += np.sum(X_counts[sampled_indices, :], axis=0)
        total_sampled += n_cells
        print(f"  - Sampled {n_cells} cells from {cell_type}")

    # Convert to DataFrame
    bulk_df = pd.DataFrame(bulk_counts, index=genes, columns=["Simulated_Bulk_Sample"])
    return bulk_df


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import scanpy as sc

# --- 1. Data preparation: compute single-cell reference means ---
def get_reference_means(adata, cell_type_col):
    """
    Extract the mean expression profiles of T and B cells from single-cell data as the "ruler" for deconvolution
    """
    ref_df = pd.DataFrame(index=adata.var_names)
    for ct in ['T_cells', 'B_cells']:
        # Extract the mean for the corresponding cell type
        cells = adata[adata.obs[cell_type_col] == ct]
        if sp.issparse(cells.X):
            ref_df[ct] = np.asarray(cells.X.mean(axis=0)).flatten()
        else:
            ref_df[ct] = cells.X.mean(axis=0)
            
    # Normalize to TPM (1e6) to align with the bulk scale
    ref_df = (ref_df / ref_df.sum()) * 1e6
    return ref_df

# --- 2. Core model: introduce reference tensor ---
class RefConstrainedDebulkModel(nn.Module):
    def __init__(self, n_genes, n_reps, n_types, fixed_params, ref_means_tensor):
        super().__init__()
        self.n_types = n_types
        # Register fixed parameters and reference spectrum as buffers
        self.register_buffer('a', torch.tensor(fixed_params['a'], dtype=torch.float32))
        self.register_buffer('tau', torch.tensor(fixed_params['tau'], dtype=torch.float32))
        self.register_buffer('k', torch.tensor(fixed_params['k'], dtype=torch.float32))
        self.register_buffer('mu_ref', ref_means_tensor)

        # Proportion parameters: initialize to a uniform distribution
        self.prop_logits = nn.Parameter(torch.zeros(n_types, n_reps))

        # kon parameters: back-compute initial values from the reference means so the model starts from a physically reasonable position
        # Inverse function: kon = log(exp((mu/a)^(1/k)) + tau - 1)
        init_kon = torch.log(torch.exp((ref_means_tensor / self.a)**(1/self.k)) + self.tau - 1.0)
        # Clamp the initial range to prevent gradient explosion
        init_kon = torch.clamp(init_kon, min=0.1, max=15.0)
        self.kon_raw = nn.Parameter(init_kon.clone().detach())

    def forward(self):
        kon = torch.nn.functional.softplus(self.kon_raw)
        props = torch.softmax(self.prop_logits, dim=0)

        # Kinetic mapping to generate the inferred expression profile of each cell type
        sp_val = torch.nn.functional.softplus(kon - self.tau)
        mu_j = self.a * (sp_val ** self.k)

        # Synthesize the predicted bulk value
        pred_bulk = torch.matmul(mu_j, props)
        return pred_bulk, mu_j, props

# --- 3. Loss function and training logic ---
def train_with_ref_ranking(df_bulk, ref_df, marker_dict, fixed_params):
    Y_obs = torch.tensor(df_bulk.values, dtype=torch.float32)
    mu_ref_tensor = torch.tensor(ref_df.values, dtype=torch.float32)
    n_genes, n_reps = Y_obs.shape
    n_types = len(marker_dict)

    model = RefConstrainedDebulkModel(n_genes, n_reps, n_types, fixed_params, mu_ref_tensor)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    
    marker_indices = get_marker_indices(df_bulk.index, marker_dict)
    
    print(f"--- Starting reference-constrained deconvolution: n_genes={n_genes}, n_reps={n_reps} ---")

    for epoch in range(3001):
        optimizer.zero_grad()
        pred_bulk, mu_j, props = model()

        # Loss A: basic reconstruction loss (log-space)
        recon_loss = torch.mean((torch.log1p(pred_bulk) - torch.log1p(Y_obs))**2)

        # Loss B: ranking consistency loss (correlation-based)
        # Enforce high correlation between the internal ranking of the inferred components (mu_j) and the reference (mu_ref)
        def get_corr_loss(x, y):
            x_m = x - x.mean(dim=0)
            y_m = y - y.mean(dim=0)
            nom = torch.sum(x_m * y_m, dim=0)
            den = torch.sqrt(torch.sum(x_m**2, dim=0) * torch.sum(y_m**2, dim=0) + 1e-8)
            return torch.mean(1.0 - nom/den)

        rank_loss = get_corr_loss(torch.log1p(mu_j), torch.log1p(mu_ref_tensor))
        
        # Loss C: marker expression constraint (enforce very low marker expression in non-target cells)
        reg_loss = 0
        for g_idx, target_id in marker_indices.items():
            others = [j for j in range(n_types) if j != target_id]
            reg_loss += torch.sum(mu_j[g_idx, others]**2)

        # Joint optimization: rank_loss is key to correcting proportion collapse, so give it a higher weight
        total_loss = recon_loss + 2.0 * rank_loss + 0.5 * reg_loss
        
        total_loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            p_val = torch.softmax(model.prop_logits, dim=0).mean(dim=1).detach().numpy()
            print(f"Epoch {epoch:4d} | TotalLoss: {total_loss.item():.4f} | CorrLoss: {rank_loss.item():.4f} | Props(T,B): {p_val}")

    return model

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

class MeanRankingDebulkModel(nn.Module):
    def __init__(self, n_genes, n_reps, n_types, ref_means_tensor):
        super().__init__()
        self.n_types = n_types
        # Register the reference means as a buffer
        self.register_buffer('mu_ref', ref_means_tensor)

        # 1. Proportion parameters: initialize to a uniform distribution [n_types, n_reps]
        self.prop_logits = nn.Parameter(torch.zeros(n_types, n_reps))

        # 2. Cell-type-specific expression profile parameters (directly in TPM space)
        # Initialize to the log form of the single-cell reference means, adding perturbation to allow learning
        self.log_mu_j = nn.Parameter(torch.log1p(ref_means_tensor.clone().detach()))

    def forward(self):
        # Ensure the expression level mu is positive
        mu_j = torch.expm1(self.log_mu_j)
        # Ensure the proportions sum to 1
        props = torch.softmax(self.prop_logits, dim=0)

        # Linear combination to generate the predicted bulk TPM: [n_genes, n_reps]
        pred_bulk = torch.matmul(mu_j, props)
        return pred_bulk, mu_j, props

def train_mean_ranking_comparison(df_bulk, ref_df, marker_dict, epochs=3000):
    """
    Rank-constrained deconvolution in mean space only, without kinetic curves
    """
    Y_obs = torch.tensor(df_bulk.values, dtype=torch.float32)
    mu_ref_tensor = torch.tensor(ref_df.values, dtype=torch.float32)
    n_genes, n_reps = Y_obs.shape
    n_types = len(marker_dict)

    model = MeanRankingDebulkModel(n_genes, n_reps, n_types, mu_ref_tensor)

    # Optimizer settings
    optimizer = optim.Adam(model.parameters(), lr=1e-2)

    marker_indices = get_marker_indices(df_bulk.index, marker_dict)

    print(f"--- Starting mean+ranking comparison experiment (no kinetic curves) ---")

    for epoch in range(epochs + 1):
        optimizer.zero_grad()
        pred_bulk, mu_j, props = model()

        # 1. Reconstruction loss: MSE in mean space (log-scale)
        recon_loss = torch.mean((torch.log1p(pred_bulk) - torch.log1p(Y_obs))**2)

        # 2. Ranking consistency loss (correlation-based)
        # Ensure the deconvolved mu_j still resembles the "shape" of the reference spectrum
        def get_corr_loss(x, y):
            x_m = x - x.mean(dim=0)
            y_m = y - y.mean(dim=0)
            nom = torch.sum(x_m * y_m, dim=0)
            den = torch.sqrt(torch.sum(x_m**2, dim=0) * torch.sum(y_m**2, dim=0) + 1e-8)
            return torch.mean(1.0 - nom/den)

        rank_loss = get_corr_loss(torch.log1p(mu_j), torch.log1p(mu_ref_tensor))
        
        # 3. Marker constraint
        reg_loss = 0
        for g_idx, target_id in marker_indices.items():
            others = [j for j in range(n_types) if j != target_id]
            reg_loss += torch.sum(mu_j[g_idx, others]**2)

        # Joint loss
        total_loss = recon_loss + 2.0 * rank_loss + 1e-4 * reg_loss
        
        total_loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            avg_p = torch.softmax(model.prop_logits, dim=0).mean(dim=1).detach().numpy()
            print(f"Epoch {epoch:4d} | Total: {total_loss.item():.4f} | RankLoss: {rank_loss.item():.4f} | Props: {avg_p}")

    return model
