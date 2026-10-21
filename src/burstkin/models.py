# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import torch.special as special
import numpy as np

class BetaPoissonIntegratorQuad(nn.Module):
    r"""Gauss-Legendre numerical integrator for the Beta-Poisson marginal likelihood.

    Core scientific question:
    In the transcriptional bursting model, the mRNA count X of each gene in a
    single cell follows a Beta-Poisson mixture distribution. The transcriptional
    activity state (on/off) of the gene is described by a Beta distribution, and
    in the on state transcripts are produced by a Poisson process.

    Mathematical form:
        X ~ Poisson(λ · z),   z ~ Beta(α, β)

    where:
        α = kon  (burst frequency, bursting frequency)
        β = koff (inverse burst duration, off-rate)
        λ = ksyn · (library_size / target_sum)  (effective synthesis rate, sequencing-depth corrected)
        z = fraction of active transcription (random variable in [0, 1])

    Marginal likelihood (i.e. the probability of observing x mRNAs):
        P(x | α, β, λ) = ∫₀¹ P(x | λz) · Beta(z | α, β) dz
                       = ∫₀¹ Poisson(x; λz) · z^{α-1}(1-z)^{β-1} / B(α,β) dz

    This class performs numerical integration using the Gauss-Legendre quadrature:
        ∫₀¹ f(z) dz ≈ Σᵢ wᵢ · f(zᵢ)

    where zᵢ and wᵢ are the roots of the Legendre polynomials (mapped to [0,1]) and the weights, respectively.

    Parameters
    ----------
    n_nodes : int, default=64
        Number of Gauss-Legendre quadrature nodes. More nodes give a more
        accurate integral, but the cost grows linearly. In most settings
        64 nodes achieve sufficient accuracy.
    """
    def __init__(self, n_nodes=64):
        super().__init__()
        self.n_nodes = n_nodes

        # Precompute Gauss-Legendre nodes and weights (mapped to [0, 1])
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        nodes_01 = (nodes + 1) / 2
        weights_01 = weights / 2

        # Register as buffers: move with the model to GPU, excluded from gradients
        self.register_buffer('nodes_raw', torch.tensor(nodes_01, dtype=torch.float32))
        self.register_buffer('weights_raw', torch.tensor(weights_01, dtype=torch.float32))

    def forward(self, alpha, beta, lambda1, x_obs):
        r"""Compute the Beta-Poisson marginal likelihood P(x | α, β, λ).

        Parameters
        ----------
        alpha : Tensor, shape (batch_size,)
            kon (burst frequency) parameter.
        beta : Tensor, shape (batch_size,)
            koff (inverse burst duration) parameter.
        lambda1 : Tensor, shape (batch_size,)
            Effective synthesis rate corrected for library size, ksyn · (lib_size / target_sum).
        x_obs : Tensor, shape (batch_size,)
            Observed mRNA counts.

        Returns
        -------
        prob : Tensor, shape (batch_size,)
            Per-sample Beta-Poisson marginal probability P(x | α, β, λ).
        """
        # Ensure buffers live on the same device as the inputs (CPU/GPU)
        device = alpha.device
        z = self.nodes_raw.to(device).unsqueeze(1)    # (n_nodes, 1)
        w = self.weights_raw.to(device).unsqueeze(1)  # (n_nodes, 1)

        # Dimension expansion: (batch_size,) -> (1, batch_size)
        a = alpha.clamp(min=1e-2).unsqueeze(0)
        b = beta.clamp(min=1e-2).unsqueeze(0)
        l1 = lambda1.unsqueeze(0)
        x = x_obs.unsqueeze(0)

        # --- Step 1: Beta log probability density ---
        # log B(α,β) = ln Γ(α) + ln Γ(β) - ln Γ(α+β)
        log_B = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        log_pdf_beta = (a - 1) * torch.log(z) + (b - 1) * torch.log(1 - z) - log_B

        # --- Step 2: Poisson log probability mass ---
        curr_lambda = z * l1  # effective Poisson rate
        log_pmf_poisson = x * torch.log(curr_lambda + 1e-12) - curr_lambda - torch.lgamma(x + 1)

        # --- Step 3: Numerical integration (Gauss-Legendre) ---
        combined_log = log_pdf_beta + log_pmf_poisson + torch.log(w)
        log_final_prob = torch.logsumexp(combined_log, dim=0)  # reduce over the node dimension

        return torch.exp(log_final_prob)

# -------------------- BetaPoisson-related --------------------
class BetaPoissonIntegratorMC(nn.Module):
    r"""Monte Carlo integrator for the Beta-Poisson marginal likelihood.

    Computes the same marginal likelihood P(x|α,β,λ) as
    BetaPoissonIntegratorQuad, but uses Monte Carlo sampling instead of
    deterministic quadrature.

    Mathematical form:
        P(x | α, β, λ) = ∫₀¹ Poisson(x; λz) · Beta(z | α, β) dz
                       ≈ (1/N) Σᵢ Poisson(x; λzᵢ),  zᵢ ~ Beta(α, β)

    When λ is large ( > poisson_threshold), a Normal approximation replaces Poisson:
        Poisson(λ) ≈ Normal(μ=λ, σ=√λ)

    to avoid numerical overflow and vanishing gradients.

    Parameters
    ----------
    n_samples : int, default=5000
        Number of Monte Carlo samples. More samples give higher accuracy, but the
        cost grows linearly.
    poisson_threshold : int, default=100
        λ threshold for switching to the Normal approximation. When λ exceeds
        this value, approximate Poisson(λ) by Normal(λ, √λ) to avoid numerical issues.
    """
    def __init__(self, n_samples=5000, poisson_threshold=100):
        super().__init__()
        self.n_samples = n_samples
        self.poisson_threshold = poisson_threshold

    def forward(self, alpha, beta, lambda1, x_obs):
        r"""Compute the Beta-Poisson marginal likelihood P(x | α, β, λ) [MC version].

        Parameters
        ----------
        alpha : Tensor, shape (batch_size,)
            kon (burst frequency) parameter.
        beta : Tensor, shape (batch_size,)
            koff (inverse burst duration) parameter.
        lambda1 : Tensor, shape (batch_size,)
            Effective synthesis rate corrected for library size.
        x_obs : Tensor, shape (batch_size,)
            Observed mRNA counts.

        Returns
        -------
        prob : Tensor, shape (batch_size,)
            Per-sample Beta-Poisson marginal probability.
        """
        # Sample from the Beta distribution
        beta_dist = torch.distributions.Beta(alpha.clamp(min=1e-2), beta.clamp(min=1e-2))
        p_samples = beta_dist.rsample((self.n_samples,))  # (n_samples, batch)

        lambda_poisson = lambda1.unsqueeze(0) * p_samples  # (n_samples, batch)

        x_obs_expanded = x_obs.unsqueeze(0).expand_as(lambda_poisson)

        # Choose the computation path based on the magnitude of the Poisson rate
        use_normal = lambda_poisson > self.poisson_threshold
        log_probs = torch.empty_like(lambda_poisson)

        # Branch 1: small λ → use the Poisson distribution directly
        if (~use_normal).any():
            lp_poisson = lambda_poisson[~use_normal]
            x_poisson = x_obs_expanded[~use_normal]
            poisson_dist = torch.distributions.Poisson(lp_poisson)
            log_probs[~use_normal] = poisson_dist.log_prob(x_poisson)

        # Branch 2: large λ → Normal approximation (avoids Poisson numerical overflow)
        if use_normal.any():
            mean_normal = lambda_poisson[use_normal]
            std_normal = torch.sqrt(mean_normal + 1e-3)  # prevent zero variance
            normal_dist = torch.distributions.Normal(mean_normal, std_normal)
            x_normal = x_obs_expanded[use_normal]
            # Continuity correction: P(X=x) ≈ Φ(x+0.5|μ,σ) - Φ(x-0.5|μ,σ)
            prob_interval = normal_dist.cdf(x_normal + 0.5) - normal_dist.cdf(x_normal - 0.5)
            prob_interval = torch.clamp(prob_interval, min=1e-12)
            log_probs[use_normal] = torch.log(prob_interval)

        # MC integration: log( (1/N) Σᵢ p(x|zᵢ) ) = logsumexp(log p(x|zᵢ)) - log N
        log_mean_prob = torch.logsumexp(log_probs, dim=0) - torch.log(
            torch.tensor(self.n_samples, device=lambda1.device, dtype=log_probs.dtype))
        return torch.exp(log_mean_prob)

class BetaPoissonPredictor3(nn.Module):
    r"""BP3 bursting-parameter predictor (neural network).

    Maps 26-dimensional local-neighborhood features to three bursting kinetic parameters:
        kon (burst frequency), koff (off-rate), ksyn (synthesis rate)

    Network architecture:
        Linear(26, 32) → Softplus → Linear(32, 32) → Softplus →
        Linear(32, 32) → Linear(32, 3)

    The 3 output neurons correspond respectively to:
        [0] logit(pon) = log( kon / koff )   — log-odds of the on probability
        [1] log(kon)                          — burst frequency (log-space)
        [2] log(ksyn)                         — synthesis rate (log-space)

    Key physical constraint (automatically satisfied by forward via the identity):
        koff = kon · (1/pon - 1)
        ⇔ log(koff) = log(kon) - logit(pon)

    All parameters are output in log-space, clamped to the range [-9, 7],
    corresponding to a physical range of about [0.0001, 1097], which covers the
    typical dynamic range of scRNA-seq data.

    Parameters
    ----------
    input_dim : int, default=26
        Input feature dimension (matches the 26-dim output of PointFeatureExtractor).
    hidden_dim : int, default=32
        Hidden-layer dimension.
    """
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 3)  # outputs: logit(pon), log(kon), log(ksyn)
        )
        self._init_weights()
        # Global dropout-function weights [w0, w1, w2] (used only when dropout_rate=None, auto-learned)
        # π = sigmoid(w0 + w1·log(library_size) + w2·log(μ))
        self.dropout_w = nn.Parameter(torch.zeros(3))

    def _init_weights(self):
        """Initialize parameters: small-variance Normal + sensible bias for the output layer, Xavier for hidden layers."""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                if layer is self.net[-1]:  # output layer
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.constant_(layer.bias[0], 0.1)   # logit(pon) ≈ 0.52
                    nn.init.constant_(layer.bias[1], 1.0)   # log(kon)  ≈ e ≈ 2.72
                    nn.init.constant_(layer.bias[2], 1.0)   # log(ksyn) ≈ e ≈ 2.72
                else:  # hidden layer
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.constant_(layer.bias, 0.01)

    def forward(self, x):
        r"""Forward pass: features → bursting parameters (log-space).

        Parameters
        ----------
        x : Tensor, shape (batch_size, input_dim)
            Input feature matrix (the output of PointFeatureExtractor).

        Returns
        -------
        log_params : Tensor, shape (batch_size, 3)
            The three columns are [log(kon), log(koff), log(ksyn)].
            Returned in log-space to facilitate Jacobian regularization and NLL computation.
        """
        raw = self.net(x)
        logit_pon = raw[:, 0]
        log_kon = torch.clamp(raw[:, 1], min=-9, max=7)
        log_ksyn = torch.clamp(raw[:, 2], min=-9, max=7)

        # Identity: log(koff) = log(kon) - logit(pon)
        # Derivation: pon = kon / (kon + koff)  ⇔  koff = kon(1/pon - 1)
        #       logit(pon) = log(kon/koff) ⇔ log(koff) = log(kon) - logit(pon)
        log_koff = torch.clamp(log_kon - logit_pon, min=-9, max=7)

        return torch.stack([log_kon, log_koff, log_ksyn], dim=1)

class BetaPoissonNLLLoss3(nn.Module):
    r"""BP3 model loss: negative log-likelihood + L2 regularization + Jacobian smoothing.

    The loss consists of three parts:

    (1) Negative log-likelihood (NLL):
        ℓ_nll = -mean[ log P(x_obs | kon, koff, λ_eff) ]
    where λ_eff = ksyn · (library_size / target_sum) is the effective synthesis
    rate corrected for sequencing depth, and P(x|·) is computed by numerical
    integration in BetaPoissonIntegratorQuad.

    (2) L2 regularization:
        ℓ_l2 = λ_l2 · mean( log_params² )

    (3) Jacobian smoothing (core innovation):
        ℓ_jacob = λ_smooth · Σ_{p∈{kon,koff,ksyn}} mean( ||∇_x log(p)||² )
    This penalty constrains the gradient of the model output with respect to the
    input features, preventing the predicted parameters from varying wildly in
    feature space and eliminating the "hook-back" phenomenon common in training.

    Total loss:
        ℓ_total = ℓ_nll + ℓ_l2 + ℓ_jacob

    Parameters
    ----------
    l2_lambda : float, default=1e-4
        L2 regularization coefficient.
    smooth_lambda : float, default=1e-4
        Jacobian smoothing coefficient. Increasing this value suppresses violent
        fluctuations in the predicted parameters.
    target_sum : float, default=1e4
        Target sum for library-size normalization (target_sum). Used to correct
        sequencing-depth differences between cells:
        λ_eff = ksyn · (lib_size / target_sum).
    """
    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4, dropout_rate=0):
        super().__init__()
        self.integrator = BetaPoissonIntegratorQuad()
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        # dropout mode: 0=disabled (standard BP3) | None=auto-learn π(lib,μ) | fixed π in (0,1)
        self.dropout_rate = dropout_rate

    def forward(self, model, x_input, x_obs, library_size):
        r"""Compute the BP3 loss.

        Parameters
        ----------
        model : nn.Module
            A BetaPoissonPredictor3 instance.
        x_input : Tensor, shape (batch_size, input_dim)
            Input features.
        x_obs : Tensor, shape (batch_size,)
            Observed mRNA counts.
        library_size : Tensor, shape (batch_size,)
            Per-cell library size (total UMI count).

        Returns
        -------
        total_loss : Tensor
            Scalar loss value (used for backpropagation).
        loss_dict : dict
            Contains each component for monitoring: 'total', 'nll', 'l2', 'smooth'.
        """
        # 1. Enable input gradient tracking → compute the Jacobian
        x_input.requires_grad_(True)

        # 2. Forward prediction (log-space)
        log_params = model(x_input)
        log_kon, log_koff, log_ksyn = log_params[:, 0], log_params[:, 1], log_params[:, 2]

        # --- Jacobian regularization ---
        def calc_jacobian_norm(output, inputs):
            """Compute the batch mean of ||∇_inputs output||².

            That is, the mean over samples of the squared gradient norm in feature space.
            """
            grads = torch.autograd.grad(
                outputs=output.sum(),
                inputs=inputs,
                create_graph=True,
                retain_graph=True
            )[0]
            return (grads ** 2).sum(dim=1).mean()

        j_loss = (calc_jacobian_norm(log_kon, x_input) +
                  calc_jacobian_norm(log_koff, x_input) +
                  calc_jacobian_norm(log_ksyn, x_input))
        smooth_loss = self.smooth_lambda * j_loss

        # 3. NLL: map back to linear scale and compute the Beta-Poisson likelihood
        kon, koff, ksyn = torch.exp(log_kon), torch.exp(log_koff), torch.exp(log_ksyn)
        lambda_eff = ksyn * (library_size / self.target_sum)

        prob = self.integrator(kon, koff, lambda_eff, x_obs)

        # --- dropout (zero-inflation): separate technical dropout ---
        # P(X=0) = π + (1−π)·P_BP(0) ;  P(X=x) = (1−π)·P_BP(x)  (x≥1)
        # dropout_rate: 0=disabled | None=auto-learn | fixed in (0,1). None != 0 → both treated as enabled.
        dropout_on = (self.dropout_rate != 0)
        if dropout_on:
            prob0 = self.integrator(kon, koff, lambda_eff, torch.zeros_like(x_obs))
            if self.dropout_rate is None:
                # Auto-learn: π = sigmoid(w0 + w1·log(lib) + w2·log(μ)), w globally shared → identifiable
                pon = kon / (kon + koff + 1e-10)
                mu = lambda_eff * pon                          # expected count
                logit_pi = (model.dropout_w[0]
                            + model.dropout_w[1] * torch.log(library_size + 1.0)
                            + model.dropout_w[2] * torch.log(mu + 1e-6))
                pi = torch.sigmoid(logit_pi)
                j_loss = j_loss + calc_jacobian_norm(logit_pi, x_input)
            else:
                pi = torch.full_like(x_obs, float(self.dropout_rate))
            prob = torch.where(x_obs == 0, pi + (1 - pi) * prob0, (1 - pi) * prob)

        nll_loss = -torch.log(torch.clamp(prob, 1e-8, 1.0)).mean()

        # 4. L2 regularization
        l2_loss = self.l2_lambda * (log_params ** 2).mean()

        # 5. Total loss
        total_loss = nll_loss + l2_loss + smooth_loss
        loss_dict = {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }

        return total_loss, loss_dict

# -------------------- sckModel class --------------------
class sckModel:
    """High-level wrapper for the burstkin model.

    Manages the predictor (Predictor) and the loss function (Loss) together,
    providing a consistent training/inference interface.
    Uses the BP3 (Beta-Poisson 3-parameter) model.

    Usage
    -----
    >>> model = sckModel(input_dim=26)
    >>> model.model     # PyTorch nn.Module → BetaPoissonPredictor3
    >>> model.loss_fn   # Loss function → BetaPoissonNLLLoss3

    Parameters
    ----------
    input_dim : int, default=26
        Input feature dimension (matches the 26-dim local-neighborhood features).
    hidden_dim : int, default=32
        Predictor hidden-layer dimension.
    target_sum : float, default=1e4
        Target sum for library-size normalization.
    l2_lambda : float, default=1e-4
        L2 regularization coefficient.
    smooth_lambda : float, default=1e-4
        Jacobian smoothing coefficient.
    """
    def __init__(self, input_dim: int = 26, hidden_dim: int = 32, target_sum: float = 1e4,
                 l2_lambda: float = 1e-4, smooth_lambda: float = 1e-4, dropout_rate=0):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        self.dropout_rate = dropout_rate
        self.loss_history = []    # Training loss history (list, converted to pd.DataFrame after training)
        self.model = BetaPoissonPredictor3(input_dim, hidden_dim)
        self.loss_fn = BetaPoissonNLLLoss3(
            l2_lambda=self.l2_lambda,
            target_sum=self.target_sum,
            smooth_lambda=smooth_lambda,
            dropout_rate=dropout_rate,
        )

    def __repr__(self):
        return (
            f"sckModel(BP3, "
            f"l2_lambda={self.l2_lambda}, "
            f"smooth_lambda={self.smooth_lambda}, "
            f"target_sum={self.target_sum}, "
            f"model={self.model.__class__.__name__}, "
            f"loss_fn={self.loss_fn.__class__.__name__})"
        )
