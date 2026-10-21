# -*- coding: utf-8 -*-
import math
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

# -------------------- Predictor architecture --------------------
_LOG_PARAM_MIN = -9.0
_LOG_PARAM_MAX = 7.0


def _make_softplus_trunk(input_dim, hidden_dim):
    """Build the shared feature trunk used by every model variant.

    The layout is identical to the original BP3 backbone:
        Linear(input_dim, hidden_dim) -> Softplus
        Linear(hidden_dim, hidden_dim) -> Softplus
        Linear(hidden_dim, hidden_dim)

    Keeping the last hidden layer linear is intentional: it matches the current
    BP3 architecture, and every model below uses this exact trunk. Only the
    output head differs between models.
    """
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Softplus(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Softplus(),
        nn.Linear(hidden_dim, hidden_dim),
    )


class _BurstKinPredictor(nn.Module):
    """Base class: shared 26 -> 32 -> 32 -> 32 trunk + a model-specific head.

    Subclasses set ``n_params``, ``has_zero_inflation``, ``param_names`` and
    implement ``forward``. ``forward`` always returns a tensor whose first
    ``n_params`` columns are kinetic parameters in log space; if
    ``has_zero_inflation`` is true, the final column is the zero-inflation
    gate logit.
    """

    n_params = 0
    has_zero_inflation = False
    param_names = ()

    def __init__(self, input_dim=26, hidden_dim=32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.trunk = _make_softplus_trunk(self.input_dim, self.hidden_dim)
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.01)
        n_out = self.n_params + (1 if self.has_zero_inflation else 0)
        self.head = nn.Linear(self.hidden_dim, n_out)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head.bias, 0.01)
        self._init_head_bias()

    def _init_head_bias(self):
        """Override selected head biases in subclasses."""

    def _raw(self, x):
        return self.head(self.trunk(x))

    def forward(self, x):
        raise NotImplementedError


class BetaPoissonPredictor3(_BurstKinPredictor):
    r"""BP3 bursting-parameter predictor (neural network).

    Maps 26-dimensional local-neighborhood features to three bursting kinetic
    parameters: kon (burst frequency), koff (off-rate), ksyn (synthesis rate).

    The 3 output neurons correspond respectively to:
        [0] logit(pon) = log(kon / koff)   -- log-odds of the on probability
        [1] log(kon)                        -- burst frequency (log-space)
        [2] log(ksyn)                       -- synthesis rate (log-space)

    Key physical constraint (automatically satisfied by forward via the identity):
        koff = kon * (1/pon - 1)
        <=> log(koff) = log(kon) - logit(pon)

    All parameters are returned in log space, clamped to [-9, 7].
    """

    n_params = 3
    has_zero_inflation = False
    param_names = ("kon", "koff", "ksyn")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 0.1)   # logit(pon) ~= 0.52
        nn.init.constant_(self.head.bias[1], 1.0)   # log(kon)  ~= e
        nn.init.constant_(self.head.bias[2], 1.0)   # log(ksyn) ~= e

    def __init__(self, input_dim=26, hidden_dim=32):
        super().__init__(input_dim, hidden_dim)
        # Global dropout-function weights [w0, w1, w2], used only when the BP3
        # loss is configured with dropout_rate=None (auto-learned technical dropout).
        # pi = sigmoid(w0 + w1*log(library_size) + w2*log(mu))
        self.dropout_w = nn.Parameter(torch.zeros(3))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load current keys, or remap pre-refactor ``net.*`` BP3 checkpoints.

        The shared-trunk refactor renamed ``net.0/2/4`` to ``trunk.0/2/4`` and
        ``net.5`` to ``head``.  This mapping keeps old BP3 checkpoints loadable;
        the forward computation is unchanged.
        """
        if any(k.startswith("net.") for k in state_dict):
            remapped = {}
            for key, value in state_dict.items():
                if key.startswith("net.5."):
                    remapped["head." + key.split("net.5.", 1)[1]] = value
                elif key.startswith("net."):
                    remapped["trunk." + key.split("net.", 1)[1]] = value
                else:
                    remapped[key] = value
            state_dict = remapped
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x):
        raw = self._raw(x)
        logit_pon = raw[:, 0]
        log_kon = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_ksyn = torch.clamp(raw[:, 2], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)

        # Identity: log(koff) = log(kon) - logit(pon)
        # Derivation: pon = kon / (kon + koff)  <=>  koff = kon(1/pon - 1)
        log_koff = torch.clamp(log_kon - logit_pon,
                               min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)

        return torch.stack([log_kon, log_koff, log_ksyn], dim=1)


class ZifBetaPoissonPredictor3(_BurstKinPredictor):
    """Zero-inflated BP3 predictor (ZBP3): BP3 head + a learned gate logit.

    Columns: [log(kon), log(koff), log(ksyn), logit(pi)].  The BP3 ``p_on``
    identity is preserved for the first three columns; ``pi`` is the extra
    probability of an inactive (dropout) state.
    """

    n_params = 3
    has_zero_inflation = True
    param_names = ("kon", "koff", "ksyn")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 0.1)
        nn.init.constant_(self.head.bias[1], 1.0)
        nn.init.constant_(self.head.bias[2], 1.0)
        nn.init.constant_(self.head.bias[3], -2.0)  # pi ~= 0.12 at initialization

    def forward(self, x):
        raw = self._raw(x)
        logit_pon = raw[:, 0]
        log_kon = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_ksyn = torch.clamp(raw[:, 2], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_koff = torch.clamp(log_kon - logit_pon,
                               min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        logit_pi = raw[:, 3]
        return torch.stack([log_kon, log_koff, log_ksyn, logit_pi], dim=1)


class NegativeBinomialPredictor2(_BurstKinPredictor):
    """NB2 predictor: columns [log(r), log(b)].

    The likelihood uses PyTorch's ``NegativeBinomial(total_count=r,
    logits=log(b * lib / target_sum))``, whose mean is
    ``r * b * lib / target_sum`` and whose variance is ``mu + mu**2 / r``.
    """

    n_params = 2
    has_zero_inflation = False
    param_names = ("r", "b")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 1.5)
        nn.init.constant_(self.head.bias[1], 1.0)

    def forward(self, x):
        raw = self._raw(x)
        log_r = torch.clamp(raw[:, 0], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_b = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        return torch.stack([log_r, log_b], dim=1)


class ZifNegativeBinomialPredictor2(_BurstKinPredictor):
    """ZNB2 predictor: columns [log(r), log(b), logit(pi)]."""

    n_params = 2
    has_zero_inflation = True
    param_names = ("r", "b")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 1.5)
        nn.init.constant_(self.head.bias[1], 1.0)
        nn.init.constant_(self.head.bias[2], -2.0)  # pi ~= 0.12 at initialization

    def forward(self, x):
        raw = self._raw(x)
        log_r = torch.clamp(raw[:, 0], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_b = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        logit_pi = raw[:, 2]
        return torch.stack([log_r, log_b, logit_pi], dim=1)

# -------------------- Loss functions --------------------
_LOG_PROB_MIN = math.log(1e-8)


def _calc_jacobian_norm(output, inputs):
    """Batch mean of ||d output / d inputs||^2 (feature-space Jacobian norm)."""
    grads = torch.autograd.grad(
        outputs=output.sum(),
        inputs=inputs,
        create_graph=True,
        retain_graph=True,
    )[0]
    return (grads ** 2).sum(dim=1).mean()


class _BaseParamNLLLoss(nn.Module):
    """Shared NLL + L2 + Jacobian regularisation for all model variants.

    Subclasses only define the observation log-likelihood and the analytic
    moments through ``_log_prob_from_output`` and ``_moments_from_output``.
    The regularisation is therefore identical across BP3, NB2, ZNB2 and ZBP3:

    * L2: mean of squared kinetic log-parameters (the zero-inflation gate is
      not L2-penalised, matching the current BP3 auto-dropout behaviour).
    * Jacobian: mean squared input gradient for each kinetic log-parameter;
      for zero-inflated models the gate logit is included as an additional
      output, matching the current BP3 auto-dropout behaviour.
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__()
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum

    def _log_prob_from_output(self, out, x_obs, library_size):
        raise NotImplementedError

    def _moments_from_output(self, out, library_size):
        raise NotImplementedError

    def log_prob(self, model, x_input, x_obs, library_size):
        """Per-observation log probability, without regularisation (for evaluation)."""
        with torch.no_grad():
            out = model(x_input)
            return self._log_prob_from_output(out, x_obs, library_size)

    def moments(self, model, x_input, library_size):
        """Analytic mean/variance and kinetic parameters (for evaluation)."""
        with torch.no_grad():
            out = model(x_input)
            moments = self._moments_from_output(out, library_size)
            moments["log_params"] = out
        return moments

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        n_kin = model.n_params

        j_loss = sum(_calc_jacobian_norm(out[:, i], x_input) for i in range(n_kin))
        if model.has_zero_inflation:
            j_loss = j_loss + _calc_jacobian_norm(out[:, n_kin], x_input)
        smooth_loss = self.smooth_lambda * j_loss

        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()
        l2_loss = self.l2_lambda * (out[:, :n_kin] ** 2).mean()

        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


class BetaPoissonNLLLoss3(_BaseParamNLLLoss):
    r"""BP3 loss: Beta-Poisson NLL + L2 + Jacobian smoothing.

    P(x | kon, koff, lambda_eff) is computed by Gauss-Legendre integration over
    z ~ Beta(kon, koff), with lambda_eff = ksyn * (library_size / target_sum).

    The optional ``dropout_rate`` argument retains the original BP3 technical
    dropout feature (0=off, None=auto-learned global gate, float=fixed gate).
    The head-based ZBP3 model is separate and always uses a learned gate.
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4, dropout_rate=0):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum)
        self.integrator = BetaPoissonIntegratorQuad()
        self.dropout_rate = dropout_rate

    def _bp_parameters(self, out, library_size):
        kon = torch.exp(out[:, 0])
        koff = torch.exp(out[:, 1])
        ksyn = torch.exp(out[:, 2])
        lambda_eff = ksyn * (library_size / self.target_sum)
        return kon, koff, ksyn, lambda_eff

    def _log_prob_from_output(self, out, x_obs, library_size):
        kon, koff, ksyn, lambda_eff = self._bp_parameters(out, library_size)
        prob = self.integrator(kon, koff, lambda_eff, x_obs)
        return torch.log(torch.clamp(prob, 1e-8, 1.0))

    def _moments_from_output(self, out, library_size):
        kon, koff, ksyn, lambda_eff = self._bp_parameters(out, library_size)
        denom = kon + koff + 1e-10
        pon = kon / denom
        mu = lambda_eff * pon
        var = lambda_eff * pon + (
            lambda_eff ** 2) * kon * koff / (denom ** 2 * (denom + 1.0))
        return {
            "mean": mu,
            "var": var,
            "kon": kon,
            "koff": koff,
            "ksyn": ksyn,
            "pon": pon,
            "pi": torch.zeros_like(mu),
        }

    def forward(self, model, x_input, x_obs, library_size):
        if self.dropout_rate != 0:
            return self._forward_with_dropout(model, x_input, x_obs, library_size)
        return super().forward(model, x_input, x_obs, library_size)

    def _forward_with_dropout(self, model, x_input, x_obs, library_size):
        """Original BP3 technical-dropout path, kept behaviour-compatible."""
        x_input.requires_grad_(True)
        log_params = model(x_input)
        log_kon, log_koff, log_ksyn = log_params[:, 0], log_params[:, 1], log_params[:, 2]

        j_loss = (_calc_jacobian_norm(log_kon, x_input) +
                  _calc_jacobian_norm(log_koff, x_input) +
                  _calc_jacobian_norm(log_ksyn, x_input))
        smooth_loss = self.smooth_lambda * j_loss

        kon, koff, ksyn = torch.exp(log_kon), torch.exp(log_koff), torch.exp(log_ksyn)
        lambda_eff = ksyn * (library_size / self.target_sum)
        prob = self.integrator(kon, koff, lambda_eff, x_obs)

        prob0 = self.integrator(kon, koff, lambda_eff, torch.zeros_like(x_obs))
        if self.dropout_rate is None:
            pon = kon / (kon + koff + 1e-10)
            mu = lambda_eff * pon
            logit_pi = (model.dropout_w[0]
                        + model.dropout_w[1] * torch.log(library_size + 1.0)
                        + model.dropout_w[2] * torch.log(mu + 1e-6))
            pi = torch.sigmoid(logit_pi)
            j_loss = j_loss + _calc_jacobian_norm(logit_pi, x_input)
            smooth_loss = self.smooth_lambda * j_loss
        else:
            pi = torch.full_like(x_obs, float(self.dropout_rate))
        prob = torch.where(x_obs == 0, pi + (1 - pi) * prob0, (1 - pi) * prob)

        nll_loss = -torch.log(torch.clamp(prob, 1e-8, 1.0)).mean()
        l2_loss = self.l2_lambda * (log_params ** 2).mean()
        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


class ZifBetaPoissonNLLLoss3(BetaPoissonNLLLoss3):
    """ZBP3 loss: BP3 likelihood mixed with a learned zero-inflation gate.

    P(X=0) = pi + (1-pi) P_BP(0); P(X=x>0) = (1-pi) P_BP(x).
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum, dropout_rate=0)

    def _log_prob_from_output(self, out, x_obs, library_size):
        kon, koff, ksyn, lambda_eff = self._bp_parameters(out, library_size)
        prob = self.integrator(kon, koff, lambda_eff, x_obs)
        prob0 = self.integrator(kon, koff, lambda_eff, torch.zeros_like(x_obs))
        log_bp = torch.log(torch.clamp(prob, 1e-8, 1.0))
        log_bp0 = torch.log(torch.clamp(prob0, 1e-8, 1.0))

        pi = torch.sigmoid(out[:, 3])
        log_pi = torch.log(pi.clamp_min(1e-12))
        log_1mpi = torch.log1p(-pi.clamp(max=1.0 - 1e-12))
        log_zero = torch.logaddexp(log_pi, log_1mpi + log_bp0)
        log_nonzero = log_1mpi + log_bp
        log_prob = torch.where(x_obs == 0, log_zero, log_nonzero)
        return torch.clamp(log_prob, min=_LOG_PROB_MIN, max=0.0)

    def _moments_from_output(self, out, library_size):
        kon, koff, ksyn, lambda_eff = self._bp_parameters(out, library_size)
        denom = kon + koff + 1e-10
        pon = kon / denom
        mu_bp = lambda_eff * pon
        var_bp = lambda_eff * pon + (
            lambda_eff ** 2) * kon * koff / (denom ** 2 * (denom + 1.0))
        pi = torch.sigmoid(out[:, 3])
        one_minus_pi = (1.0 - pi).clamp_min(0.0)
        mu = one_minus_pi * mu_bp
        var = one_minus_pi * (var_bp + pi * mu_bp ** 2)
        return {
            "mean": mu,
            "var": var,
            "kon": kon,
            "koff": koff,
            "ksyn": ksyn,
            "pon": pon,
            "pi": pi,
        }


class NegativeBinomialNLLLoss2(_BaseParamNLLLoss):
    """NB2 loss: NegativeBinomial(total_count=r, logits=log(b*lib/target_sum)).

    Mean = r * b * lib / target_sum; variance = mean + mean^2 / r.
    """

    def __init__(self, eps=1e-8, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum)
        self.eps = eps

    def _nb_distribution(self, out, library_size):
        r = torch.exp(out[:, 0])
        b = torch.exp(out[:, 1])
        adj_b = torch.clamp(b * (library_size / self.target_sum),
                            min=self.eps, max=1e4)
        nb = dist.NegativeBinomial(total_count=r, logits=torch.log(adj_b))
        return r, b, adj_b, nb

    def _log_prob_from_output(self, out, x_obs, library_size):
        _, _, _, nb = self._nb_distribution(out, library_size)
        log_prob = nb.log_prob(x_obs)
        return torch.clamp(log_prob, min=_LOG_PROB_MIN, max=0.0)

    def _moments_from_output(self, out, library_size):
        r, b, adj_b, nb = self._nb_distribution(out, library_size)
        return {
            "mean": nb.mean,
            "var": nb.variance,
            "r": r,
            "b": b,
            "pi": torch.zeros_like(nb.mean),
        }


class ZifNegativeBinomialNLLLoss2(NegativeBinomialNLLLoss2):
    """ZNB2 loss: NB2 likelihood mixed with a learned zero-inflation gate."""

    def __init__(self, eps=1e-8, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__(eps=eps, l2_lambda=l2_lambda,
                         smooth_lambda=smooth_lambda, target_sum=target_sum)

    def _log_prob_from_output(self, out, x_obs, library_size):
        _, _, _, nb = self._nb_distribution(out, library_size)
        log_nb = nb.log_prob(x_obs)

        pi = torch.sigmoid(out[:, 2])
        log_pi = torch.log(pi.clamp_min(1e-12))
        log_1mpi = torch.log1p(-pi.clamp(max=1.0 - 1e-12))
        log_zero = torch.logaddexp(log_pi, log_1mpi + log_nb)
        log_nonzero = log_1mpi + log_nb
        log_prob = torch.where(x_obs == 0, log_zero, log_nonzero)
        return torch.clamp(log_prob, min=_LOG_PROB_MIN, max=0.0)

    def _moments_from_output(self, out, library_size):
        r, b, adj_b, nb = self._nb_distribution(out, library_size)
        mu_nb = nb.mean
        var_nb = nb.variance
        pi = torch.sigmoid(out[:, 2])
        one_minus_pi = (1.0 - pi).clamp_min(0.0)
        return {
            "mean": one_minus_pi * mu_nb,
            "var": one_minus_pi * (var_nb + pi * mu_nb ** 2),
            "r": r,
            "b": b,
            "pi": pi,
        }

# -------------------- sckModel class --------------------
_MODEL_REGISTRY = {
    "BP3": (BetaPoissonPredictor3, BetaPoissonNLLLoss3),
    "ZBP3": (ZifBetaPoissonPredictor3, ZifBetaPoissonNLLLoss3),
    "NB2": (NegativeBinomialPredictor2, NegativeBinomialNLLLoss2),
    "ZNB2": (ZifNegativeBinomialPredictor2, ZifNegativeBinomialNLLLoss2),
}


class sckModel:
    """High-level wrapper for a burstkin model variant.

    Selects one of four likelihoods, all sharing the same 26-feature input and
    the same 26 -> 32 -> 32 -> 32 Softplus trunk:

    * ``"BP3"``  -- Beta-Poisson, three kinetic parameters (kon, koff, ksyn).
    * ``"NB2"``  -- negative binomial with mean r * b * lib / target_sum.
    * ``"ZNB2"`` -- NB2 plus a learned zero-inflation gate.
    * ``"ZBP3"`` -- BP3 plus a learned zero-inflation gate.

    Usage
    -----
    >>> model = sckModel(name="ZBP3", input_dim=26)
    >>> model.model     # PyTorch predictor
    >>> model.loss_fn   # Matching likelihood + regularisation

    Parameters
    ----------
    name : {"BP3", "NB2", "ZNB2", "ZBP3"}, default="BP3"
        Model variant.
    input_dim : int, default=26
        Input feature dimension (matches the 26-dim local-neighborhood features).
    hidden_dim : int, default=32
        Predictor hidden-layer dimension.
    target_sum : float, default=1e4
        Target sum for library-size normalization.
    l2_lambda : float, default=1e-4
        L2 regularization coefficient (kinetic log-parameters).
    smooth_lambda : float, default=1e-4
        Jacobian smoothing coefficient.
    dropout_rate : {0, None, float}, default=0
        Only supported for BP3; retains the original technical-dropout path.
        ZBP3/ZNB2 use their learned head gate instead.
    """

    def __init__(self, name: str = "BP3", input_dim: int = 26, hidden_dim: int = 32,
                 target_sum: float = 1e4, l2_lambda: float = 1e-4,
                 smooth_lambda: float = 1e-4, dropout_rate=0):
        # Backwards compatibility with the old ``sckModel(input_dim=...)`` positional form.
        if isinstance(name, (int, np.integer)):
            input_dim = int(name)
            name = "BP3"
        if name not in _MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported model name: {name!r}. "
                f"Choose from {sorted(_MODEL_REGISTRY)}.")
        if dropout_rate != 0 and name != "BP3":
            raise ValueError("dropout_rate is only supported for BP3; "
                             "ZBP3/ZNB2 use their learned zero-inflation gate.")

        self.name = name
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        self.dropout_rate = dropout_rate
        self.loss_history = []    # Training loss history, converted to pd.DataFrame after training

        predictor_cls, loss_cls = _MODEL_REGISTRY[name]
        self.model = predictor_cls(input_dim, hidden_dim)
        loss_kwargs = dict(
            l2_lambda=self.l2_lambda,
            smooth_lambda=self.smooth_lambda,
            target_sum=self.target_sum,
        )
        if name == "BP3":
            loss_kwargs["dropout_rate"] = dropout_rate
        self.loss_fn = loss_cls(**loss_kwargs)
        self.param_names = tuple(self.model.param_names)
        self.has_zero_inflation = bool(self.model.has_zero_inflation)

    def __repr__(self):
        return (
            f"sckModel(name='{self.name}', "
            f"l2_lambda={self.l2_lambda}, "
            f"smooth_lambda={self.smooth_lambda}, "
            f"target_sum={self.target_sum}, "
            f"model={self.model.__class__.__name__}, "
            f"loss_fn={self.loss_fn.__class__.__name__})"
        )
