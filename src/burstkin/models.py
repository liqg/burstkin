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

class BetaPoissonAnalytic(nn.Module):
    r"""Analytic Beta-Poisson marginal likelihood via the confluent hypergeometric function.

    Model:
        X ~ Poisson(lambda * z),   z ~ Beta(alpha, beta)

    Marginal probability:
        P(x | alpha, beta, lambda)
            = (alpha)_x / (alpha+beta)_x * lambda^x / x!
              * 1F1(alpha+x; alpha+beta+x; -lambda)

    Kummer transformation with a = alpha+x, b = alpha+beta+x:
        1F1(a; b; -lambda) = e^{-lambda} 1F1(b-a; b; lambda)
                           = e^{-lambda} 1F1(beta; alpha+beta+x; lambda).
    The transformed series has only positive terms, so there is no alternating
    cancellation and the whole PMF can be evaluated in log space:

        log P(x) = lgamma(alpha+x) - lgamma(alpha)
                   + lgamma(alpha+beta) - lgamma(alpha+beta+x)
                   + x log lambda - lgamma(x+1) - lambda
                   + log 1F1(beta; alpha+beta+x; lambda).

    The series 1F1(beta; alpha+beta+x; lambda) = sum_k t_k has
        t_0 = 1,  t_{k+1}/t_k = (beta+k)/(alpha+beta+x+k) * lambda/(k+1),
    and needs O(lambda) terms.  For lambda > ``lam_series_max`` the asymptotic
    expansion in 1/lambda is used instead:

        e^{-lambda} 1F1(beta; b; lambda)
          ~ Gamma(b)/Gamma(beta) lambda^{beta-b}
            * sum_k (1-beta)_k (b-beta)_k / (k! lambda^k),   b-beta = alpha+x.

    Samples whose asymptotic series has not converged fall back to the series.
    Unlike the quadrature integrator this path does not need an alpha/beta
    clamp; ``clamp_min`` is kept (default None) only for reproducibility.

    Parameters
    ----------
    clamp_min : float or None
        Optional lower clamp for alpha and beta (the production quadrature
        uses 1e-2).  None (default) keeps the analytic expression exact.
    lam_series_max : float, default 200
        Above this lambda the asymptotic branch is attempted first.
    k_asympt : int, default 40
        Maximum number of asymptotic terms.
    k_max : int, default 6000
        Hard cap on positive-series terms (memory guard).
    tol_log_tail : float, default 38
        log tail tolerance used to choose the series length (float64); use a
        smaller value (e.g. 18) in float32.
    """

    def __init__(self, clamp_min=None, lam_series_max=200.0, k_asympt=40,
                 k_max=6000, tol_log_tail=38.0):
        super().__init__()
        self.clamp_min = clamp_min
        self.lam_series_max = float(lam_series_max)
        self.k_asympt = int(k_asympt)
        self.k_max = int(k_max)
        self.tol_log_tail = float(tol_log_tail)

    # -- public API ---------------------------------------------------------
    def forward_log_prob(self, alpha, beta, lambda1, x_obs):
        """Log P(x | alpha, beta, lambda), shape (batch,)."""
        if self.clamp_min is not None:
            alpha = alpha.clamp(min=self.clamp_min)
            beta = beta.clamp(min=self.clamp_min)
        alpha = alpha.clamp(min=1e-30)
        beta = beta.clamp(min=1e-30)
        lam = lambda1.clamp(min=0.0, max=1e30)

        lam_max = float(lam.max()) if lam.numel() else 0.0
        if lam_max <= self.lam_series_max:
            return self._log_prob_series(alpha, beta, lam, x_obs, lam_max)

        series_mask = lam <= self.lam_series_max
        if bool(series_mask.all()):
            return self._log_prob_series(alpha, beta, lam, x_obs, lam_max)
        lp = torch.empty_like(lam)
        if bool(series_mask.any()):
            idx = series_mask.nonzero(as_tuple=True)[0]
            lp = lp.index_copy(
                0, idx,
                self._log_prob_series(alpha.index_select(0, idx),
                                      beta.index_select(0, idx),
                                      lam.index_select(0, idx),
                                      x_obs.index_select(0, idx),
                                      float(lam.index_select(0, idx).max())))
        idx = (~series_mask).nonzero(as_tuple=True)[0]
        a_a = alpha.index_select(0, idx)
        b_a = beta.index_select(0, idx)
        l_a = lam.index_select(0, idx)
        x_a = x_obs.index_select(0, idx)
        lp_a, converged = self._log_prob_asymptotic(a_a, b_a, l_a, x_a)
        if not bool(converged.all()):
            bad = (~converged).nonzero(as_tuple=True)[0]
            lp_a = lp_a.index_copy(
                0, bad,
                self._log_prob_series(a_a.index_select(0, bad),
                                      b_a.index_select(0, bad),
                                      l_a.index_select(0, bad),
                                      x_a.index_select(0, bad),
                                      float(l_a.index_select(0, bad).max())))
        return lp.index_copy(0, idx, lp_a)

    def forward(self, alpha, beta, lambda1, x_obs):
        """Probability, for compatibility with the quadrature integrator."""
        return torch.exp(self.forward_log_prob(alpha, beta, lambda1, x_obs))

    # -- branches -----------------------------------------------------------
    def _log_prob_series(self, alpha, beta, lam, x_obs, lam_max):
        dtype = alpha.dtype
        device = alpha.device
        n_terms = _bp_analytic_term_count(lam_max, self.tol_log_tail,
                                          self.k_max)
        k = torch.arange(1, n_terms + 1, dtype=dtype, device=device)
        b = alpha + beta + x_obs
        log_lam = torch.log(lam.clamp_min(1e-300))
        log_incr = (torch.log(beta.unsqueeze(1) + (k - 1.0))
                    - torch.log(b.unsqueeze(1) + (k - 1.0))
                    + log_lam.unsqueeze(1) - torch.log(k))
        log_cum = torch.cumsum(log_incr, dim=1)
        log_terms = torch.cat(
            [torch.zeros((alpha.shape[0], 1), dtype=dtype, device=device),
             log_cum], dim=1)
        log_S = torch.logsumexp(log_terms, dim=1)

        log_pref = (torch.lgamma(alpha + x_obs) - torch.lgamma(alpha)
                    + torch.lgamma(alpha + beta) - torch.lgamma(alpha + beta + x_obs)
                    + x_obs * log_lam - torch.lgamma(x_obs + 1.0) - lam)
        return log_pref + log_S

    def _log_prob_asymptotic(self, alpha, beta, lam, x_obs):
        dtype = alpha.dtype
        device = alpha.device
        K = self.k_asympt
        k = torch.arange(1, K + 1, dtype=dtype, device=device)
        b = alpha + beta + x_obs
        amx = alpha + x_obs
        log_lam = torch.log(lam)
        # A zero factor (integer beta) is clamped so that log(0) does not
        # produce NaN gradients; the forward value is unchanged.
        abs1 = torch.abs(1.0 - beta.unsqueeze(1) + (k - 1.0)).clamp_min(1e-30)
        abs2 = torch.abs(amx.unsqueeze(1) + (k - 1.0)).clamp_min(1e-30)
        log_incr = (torch.log(abs1) + torch.log(abs2)
                    - torch.log(k) - log_lam.unsqueeze(1))
        sign_incr = torch.sign(1.0 - beta.unsqueeze(1) + (k - 1.0))
        sign_incr = torch.where(sign_incr == 0, torch.ones_like(sign_incr), sign_incr)
        signs = torch.cumprod(sign_incr, dim=1)
        log_abs = torch.cumsum(log_incr, dim=1)
        log_abs = torch.cat(
            [torch.zeros((alpha.shape[0], 1), dtype=dtype, device=device),
             log_abs], dim=1)
        signs = torch.cat(
            [torch.ones((alpha.shape[0], 1), dtype=dtype, device=device),
             signs], dim=1)
        pos = torch.where(signs > 0, log_abs, torch.full_like(log_abs, -float("inf")))
        neg = torch.where(signs < 0, log_abs, torch.full_like(log_abs, -float("inf")))
        log_pos = torch.logsumexp(pos, dim=1)
        log_neg = torch.logsumexp(neg, dim=1)
        # Clamp the exponent: a negative signed sum must not produce
        # log(negative) = NaN, which would poison the autograd graph even
        # though those rows are replaced by the series below.
        d = torch.clamp(log_neg - log_pos, max=-1e-12)
        log_sum = log_pos + torch.log1p(-torch.exp(d))
        sgn = torch.where(log_pos >= log_neg, 1.0, -1.0)
        # Applicable only when alpha+x is well below lambda; otherwise the
        # positive series (one-sided truncation) is used.
        conv = ((log_abs[:, -1] < (log_abs.max(dim=1).values - 35.0))
                & (sgn > 0) & (amx <= 0.5 * lam))

        log_pref = (torch.lgamma(b) - torch.lgamma(beta) + (beta - b) * log_lam)
        logp = (log_pref + log_sum
                + torch.lgamma(alpha + x_obs) - torch.lgamma(alpha)
                + torch.lgamma(alpha + beta) - torch.lgamma(alpha + beta + x_obs)
                + x_obs * log_lam - torch.lgamma(x_obs + 1.0))
        conv = conv & torch.isfinite(logp)
        logp = torch.where(conv, logp, torch.full_like(logp, float("nan")))
        return logp, conv


def _bp_analytic_term_count(lam_max, tol_log_tail=38.0, k_max=6000):
    """Smallest K such that the positive-series relative tail is < e^-tol."""
    import math
    lm = float(lam_max)
    if not math.isfinite(lm):
        return int(k_max)
    if lm <= 0.0:
        return 8
    log_lam = math.log(lm)
    log_norm = -lm + 0.5 * math.log(2.0 * math.pi * lm) + tol_log_tail

    def f(k):
        kk = max(k, 1.0)
        return kk * log_lam - math.lgamma(kk + 1.0) + log_norm

    lo = max(1.0, lm)
    if f(lo) <= 0.0:
        return min(int(math.ceil(lo)) + 1, int(k_max))
    hi = 2.0 * lo + 100.0
    while f(hi) > 0 and hi < 200000.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return min(int(math.ceil(hi)) + 1, int(k_max))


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


# NB2D/ZNB2D reuse the physical (r, b) heads above; only the loss
# regularisation axes change (log mu_norm, log r instead of log r, log b).
# The subclasses exist so that checkpoints and reprs name the variant.
class DirectNegativeBinomialPredictor2(NegativeBinomialPredictor2):
    """NB2D predictor: same physical head ``[log r, log b]`` as NB2.

    ``mu_norm = r * b`` is the mean at ``target_sum``.  The direct loss
    regularises ``log mu_norm`` and ``log r`` rather than ``log r`` and
    ``log b``; the likelihood is identical to NB2.
    """

    direct_names = ("mu", "r")


class ZifDirectNegativeBinomialPredictor2(ZifNegativeBinomialPredictor2):
    """ZNB2D predictor: same ``[log r, log b, logit pi]`` head as ZNB2."""

    direct_names = ("mu", "r", "pi")

# -------------------- Loss functions --------------------
_LOG_PROB_MIN = math.log(1e-8)

# Reference values for the optional BP3D burst-size prior (natural log units).
# ln(0.3) = -1.20397...; the rounded -1.204 keeps the validated runs reproducible.
# The prior is OFF by default; pass prior_b_weight explicitly (e.g. 0.02) to enable.
PRIOR_B_MEAN = -1.204
PRIOR_B_SD = 1.0
PRIOR_B_WEIGHT = 0.0

# Model-specific loss overrides applied when ``loss_kwargs`` is not supplied.
# The B prior is off by default for both direct BP models; it remains available
# by passing ``prior_b_weight`` explicitly (e.g. 0.02).
DEFAULT_LOSS_KWARGS = {
    "BP3D": {
        "prior_b_mean": PRIOR_B_MEAN,
        "prior_b_sd": PRIOR_B_SD,
        "prior_b_weight": 0.0,
    },
}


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
        # Analytic PMF; clamp_min=1e-2 keeps the historical parameter bounds,
        # so this is a pure integrator swap.  Pass clamp_min=None to let the
        # model explore alpha,beta < 1e-2 (the analytic form is finite there).
        self.integrator = BetaPoissonAnalytic(clamp_min=1e-2)
        self.dropout_rate = dropout_rate

    def _bp_parameters(self, out, library_size):
        kon = torch.exp(out[:, 0])
        koff = torch.exp(out[:, 1])
        ksyn = torch.exp(out[:, 2])
        lambda_eff = ksyn * (library_size / self.target_sum)
        return kon, koff, ksyn, lambda_eff

    def _log_prob_from_output(self, out, x_obs, library_size):
        kon, koff, ksyn, lambda_eff = self._bp_parameters(out, library_size)
        if hasattr(self.integrator, "forward_log_prob"):
            log_prob = self.integrator.forward_log_prob(kon, koff, lambda_eff, x_obs)
            # Keep the historical NLL floor so the change is only the integrator.
            return torch.clamp(log_prob, min=-18.420680743952367)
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


class DirectNegativeBinomialNLLLoss2(NegativeBinomialNLLLoss2):
    """NB2D loss: NB2 likelihood with direct-axis regularisation.

    The observation likelihood is identical to :class:`NegativeBinomialNLLLoss2`
    (``mean = r * b * lib / target_sum``; ``var = mean + mean**2 / r``).
    L2 and Jacobian smoothing act on ``log mu_norm = log(r * b)`` and
    ``log r`` instead of ``log r`` and ``log b``.  There is no B prior.
    """

    @staticmethod
    def _direct_from_output(out):
        """Recover (log mu_norm, log r) from the physical outputs."""
        log_mu_norm = out[:, 0] + out[:, 1]   # log(r * b)
        log_r = out[:, 0]
        return log_mu_norm, log_r

    def _regularisation_terms(self, model, out, x_input):
        regs = list(self._direct_from_output(out))
        j_loss = sum(_calc_jacobian_norm(r, x_input) for r in regs)
        smooth_loss = self.smooth_lambda * j_loss
        l2_loss = self.l2_lambda * sum(
            (r ** 2).mean() for r in regs) / len(regs)
        return l2_loss, smooth_loss

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        l2_loss, smooth_loss = self._regularisation_terms(
            model, out, x_input)
        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()
        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


class ZifDirectNegativeBinomialNLLLoss2(ZifNegativeBinomialNLLLoss2):
    """ZNB2D loss: ZNB2 likelihood with direct-axis regularisation.

    The likelihood and gate are exactly those of :class:`ZNB2`.  L2 and
    Jacobian smoothing act on ``log mu_norm = log(r * b)`` and ``log r``; the
    gate logit contributes to the Jacobian only and is not L2-penalised.
    There is no B prior.
    """

    _direct_from_output = staticmethod(
        DirectNegativeBinomialNLLLoss2._direct_from_output)

    def _regularisation_terms(self, model, out, x_input):
        regs = list(self._direct_from_output(out))
        j_loss = sum(_calc_jacobian_norm(r, x_input) for r in regs)
        j_loss = j_loss + _calc_jacobian_norm(out[:, model.n_params], x_input)
        smooth_loss = self.smooth_lambda * j_loss
        l2_loss = self.l2_lambda * sum(
            (r ** 2).mean() for r in regs) / len(regs)
        return l2_loss, smooth_loss

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        l2_loss, smooth_loss = self._regularisation_terms(
            model, out, x_input)
        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()
        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }

# -------------------- Direct-parameterisation variant --------------------
class DirectBurstPredictor3(_BurstKinPredictor):
    r"""BP3 predictor with a physically interpretable ``(F, B, p_on)`` head.

    The three raw head outputs are exactly the quantities used by the
    downstream readouts:

        [0] log F     burst frequency, F = kon*koff/(kon+koff)
        [1] log B     burst size,      B = ksyn/koff
        [2] logit p   on-probability,  p = kon/(kon+koff)

    ``kon``, ``koff`` and ``ksyn`` are reconstructed analytically:

        kon = F/(1-p),   koff = F/p,   ksyn = B*koff

    so the Beta-Poisson likelihood is unchanged; only the optimisation
    geometry differs.  Because ``mu = F*B`` (at ``target_sum``) is derived,
    no single free output can absorb the expression level on its own.
    """

    n_params = 3
    has_zero_inflation = False
    param_names = ("kon", "koff", "ksyn")
    direct_names = ("F", "B", "pon")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 0.26)   # log F ~= 1.3
        nn.init.constant_(self.head.bias[1], -1.20)  # log B ~= 0.3
        nn.init.constant_(self.head.bias[2], -0.85)  # p_on ~= 0.30

    def forward(self, x):
        raw = self._raw(x)
        log_f = torch.clamp(raw[:, 0], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_b = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        # Keep p_on strictly inside (0, 1): both kon and koff must be finite.
        logit_pon = torch.clamp(raw[:, 2], min=-12.0, max=12.0)
        pon = torch.sigmoid(logit_pon).clamp(min=1e-5, max=1.0 - 1e-5)
        log_kon = log_f - torch.log1p(-pon)
        log_koff = log_f - torch.log(pon)
        log_ksyn = log_b + log_koff
        return torch.stack([
            torch.clamp(log_kon, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
            torch.clamp(log_koff, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
            torch.clamp(log_ksyn, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
        ], dim=1)


class ZifDirectBurstPredictor3(DirectBurstPredictor3):
    """ZBP3D predictor: direct physical head plus a learned zero-inflation gate.

    Columns: [log(kon), log(koff), log(ksyn), logit(pi)].  The ``(F, B, p_on)``
    head is exactly the BP3D head; the extra gate is identical to ZBP3.  Only
    the loss regularisation axes differ between BP3D and ZBP3D.
    """

    has_zero_inflation = True
    direct_names = ("F", "B", "pon")

    def _init_head_bias(self):
        nn.init.constant_(self.head.bias[0], 0.26)   # log F ~= 1.3
        nn.init.constant_(self.head.bias[1], -1.20)  # log B ~= 0.3
        nn.init.constant_(self.head.bias[2], -0.85)  # p_on ~= 0.30
        nn.init.constant_(self.head.bias[3], -2.0)   # pi ~= 0.12

    def forward(self, x):
        raw = self._raw(x)
        log_f = torch.clamp(raw[:, 0], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_b = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        logit_pon = torch.clamp(raw[:, 2], min=-12.0, max=12.0)
        pon = torch.sigmoid(logit_pon).clamp(min=1e-5, max=1.0 - 1e-5)
        log_kon = log_f - torch.log1p(-pon)
        log_koff = log_f - torch.log(pon)
        log_ksyn = log_b + log_koff
        return torch.stack([
            torch.clamp(log_kon, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
            torch.clamp(log_koff, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
            torch.clamp(log_ksyn, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
            raw[:, 3],
        ], dim=1)


class DirectBetaPoissonNLL3(BetaPoissonNLLLoss3):
    r"""Beta-Poisson NLL for the direct ``(F, B, p_on)`` parameterisation.

    L2 and Jacobian smoothing act on the interpretable axes
    (``log F, log B, logit p_on``) rather than on ``log kon/koff/ksyn``.
    An optional Gaussian prior on ``log B`` stabilises the F/B decomposition:

        prior_b_weight * mean((log B - prior_b_mean)^2 / (2 * prior_b_sd^2))

    with defaults ``prior_b_mean = log(0.3)``, ``prior_b_sd = 1.0`` and
    ``prior_b_weight = 0.0`` (off).  Set ``prior_b_weight=0.02`` to enable it.
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4,
                 prior_b_mean=PRIOR_B_MEAN, prior_b_sd=PRIOR_B_SD,
                 prior_b_weight=0.0):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum, dropout_rate=0)
        self.prior_b_mean = float(prior_b_mean)
        self.prior_b_sd = float(prior_b_sd)
        self.prior_b_weight = float(prior_b_weight)
        if self.prior_b_sd <= 0:
            raise ValueError("prior_b_sd must be positive")

    @staticmethod
    def _direct_from_output(out):
        """Recover (log F, log B, logit p_on) from the physical outputs."""
        pon = torch.sigmoid(torch.clamp(
            out[:, 0] - out[:, 1], min=-12.0, max=12.0))
        pon = pon.clamp(min=1e-6, max=1.0 - 1e-6)
        log_f = out[:, 0] + torch.log1p(-pon)   # log kon + log(1-p)
        log_b = out[:, 2] - out[:, 1]           # log ksyn - log koff
        logit_pon = torch.log(pon) - torch.log1p(-pon)
        return log_f, log_b, logit_pon

    def _regularisation_terms(self, model, out, x_input):
        """Return (l2, smooth, prior) on the direct axes.

        The zero-inflation subclass extends this to include the gate logit in
        the Jacobian term; the gate is never L2-penalised.
        """
        log_f, log_b, logit_pon = self._direct_from_output(out)
        regs = [log_f, log_b, logit_pon]

        j_loss = sum(_calc_jacobian_norm(r, x_input) for r in regs)
        smooth_loss = self.smooth_lambda * j_loss
        l2_loss = self.l2_lambda * sum(
            (r ** 2).mean() for r in regs) / len(regs)
        prior = self.prior_b_weight * (
            (log_b - self.prior_b_mean) ** 2
            / (2.0 * self.prior_b_sd ** 2)).mean()
        return l2_loss, smooth_loss, prior

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        l2_loss, smooth_loss, prior = self._regularisation_terms(
            model, out, x_input)

        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()

        total_loss = nll_loss + l2_loss + smooth_loss + prior
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
            "prior": prior,
        }


class ZifDirectBetaPoissonNLL3(ZifBetaPoissonNLLLoss3):
    """ZBP3D loss: zero-inflated BP3 with direct-axis regularisation.

    The likelihood and gate are exactly those of :class:`ZBP3`
    (``ZifBetaPoissonNLLLoss3``).  L2 and Jacobian smoothing act on
    ``log F, log B, logit p_on``; the gate logit contributes to the Jacobian
    only and is not L2-penalised.  The optional B prior is off by default.
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4,
                 prior_b_mean=PRIOR_B_MEAN, prior_b_sd=PRIOR_B_SD,
                 prior_b_weight=0.0):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum)
        self.prior_b_mean = float(prior_b_mean)
        self.prior_b_sd = float(prior_b_sd)
        self.prior_b_weight = float(prior_b_weight)
        if self.prior_b_sd <= 0:
            raise ValueError("prior_b_sd must be positive")

    # Share the exact inverse mapping with the non-gate direct loss.
    _direct_from_output = staticmethod(DirectBetaPoissonNLL3._direct_from_output)

    def _regularisation_terms(self, model, out, x_input):
        log_f, log_b, logit_pon = self._direct_from_output(out)
        n_kin = model.n_params
        regs = [log_f, log_b, logit_pon]
        j_loss = sum(_calc_jacobian_norm(r, x_input) for r in regs)
        # Gate: Jacobian only, never L2.
        j_loss = j_loss + _calc_jacobian_norm(out[:, n_kin], x_input)
        smooth_loss = self.smooth_lambda * j_loss
        l2_loss = self.l2_lambda * sum(
            (r ** 2).mean() for r in regs) / len(regs)
        prior = self.prior_b_weight * (
            (log_b - self.prior_b_mean) ** 2
            / (2.0 * self.prior_b_sd ** 2)).mean()
        return l2_loss, smooth_loss, prior

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        l2_loss, smooth_loss, prior = self._regularisation_terms(
            model, out, x_input)
        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()
        total_loss = nll_loss + l2_loss + smooth_loss + prior
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
            "prior": prior,
        }


# -------------------- BP3R and NB2R parameterisations --------------------
_LOGIT_PON_MIN = -12.0
_LOGIT_PON_MAX = 12.0
_PON_EPS = 1e-5


def _reconstruct_from_fb(log_f, log_b, logit_pon):
    """Map (log F, log B, logit p_on) to physical (log kon, log koff, log ksyn)."""
    logit_pon = torch.clamp(logit_pon, _LOGIT_PON_MIN, _LOGIT_PON_MAX)
    pon = torch.sigmoid(logit_pon).clamp(min=_PON_EPS, max=1.0 - _PON_EPS)
    log_kon = log_f - torch.log1p(-pon)
    log_koff = log_f - torch.log(pon)
    log_ksyn = log_b + log_koff
    return torch.stack([
        torch.clamp(log_kon, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
        torch.clamp(log_koff, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
        torch.clamp(log_ksyn, _LOG_PARAM_MIN, _LOG_PARAM_MAX),
    ], dim=1)


class RatioBurstPredictor3(_BurstKinPredictor):
    """BP3 head with free axes (log mu_norm, log r, logit p_on), r = F / B."""

    n_params = 3
    has_zero_inflation = False
    param_names = ("kon", "koff", "ksyn")
    direct_names = ("mu", "r", "pon")

    def _init_head_bias(self):
        # Match the production initialisation in physical coordinates:
        # log F = 0.26, log B = -1.20 -> log mu = -0.94, log r = 1.46.
        nn.init.constant_(self.head.bias[0], -0.94)  # log mu_norm
        nn.init.constant_(self.head.bias[1], 1.46)   # log r
        nn.init.constant_(self.head.bias[2], -0.85)  # logit p_on

    def forward(self, x):
        raw = self._raw(x)
        log_mu = torch.clamp(raw[:, 0], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_r = torch.clamp(raw[:, 1], min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_f = torch.clamp(0.5 * (log_mu + log_r),
                            min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        log_b = torch.clamp(0.5 * (log_mu - log_r),
                            min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)
        return _reconstruct_from_fb(log_f, log_b, raw[:, 2])


class RatioBetaPoissonNLL3(BetaPoissonNLLLoss3):
    """BP3 NLL with L2/Jacobian on (log mu_norm, log r, logit p_on)."""

    axis_names = ("mu", "r", "pon")
    axis_weights = (1.0, 1.0, 1.0)

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__(l2_lambda=l2_lambda, smooth_lambda=smooth_lambda,
                         target_sum=target_sum, dropout_rate=0)
        self._weights = tuple(self.axis_weights)
        if len(self._weights) != len(self.axis_names):
            raise ValueError("axis_weights must match axis_names")

    @staticmethod
    def _physical_axes(out):
        """Recover (log F, log B, log mu, logit p_on) from physical output."""
        pon = torch.sigmoid(torch.clamp(
            out[:, 0] - out[:, 1],
            min=_LOGIT_PON_MIN, max=_LOGIT_PON_MAX))
        pon = pon.clamp(min=1e-6, max=1.0 - 1e-6)
        log_f = out[:, 0] + torch.log1p(-pon)
        log_b = out[:, 2] - out[:, 1]
        log_mu = log_f + log_b
        logit_pon = torch.log(pon) - torch.log1p(-pon)
        return log_f, log_b, log_mu, logit_pon

    def _axis_values(self, out):
        log_f, log_b, log_mu, logit_pon = self._physical_axes(out)
        mapping = {
            "F": log_f,
            "B": log_b,
            "mu": log_mu,
            "r": log_f - log_b,
            "pon": logit_pon,
        }
        return [mapping[name] for name in self.axis_names]

    def _regularisation_terms(self, out, x_input):
        axes = self._axis_values(out)
        w = self._weights
        total_w = float(sum(w))
        j_loss = sum(wi * _calc_jacobian_norm(a, x_input)
                     for a, wi in zip(axes, w))
        smooth_loss = self.smooth_lambda * j_loss
        l2_loss = self.l2_lambda * sum(
            wi * (a ** 2).mean() for a, wi in zip(axes, w)) / total_w
        return l2_loss, smooth_loss

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        out = model(x_input)
        l2_loss, smooth_loss = self._regularisation_terms(out, x_input)
        log_prob = self._log_prob_from_output(out, x_obs, library_size)
        nll_loss = -log_prob.mean()
        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


class NB2RDirectPredictor(DirectNegativeBinomialPredictor2):
    """NB2R predictor: same physical ``[log r, log b]`` head as NB2D."""

    direct_names = ("mu", "q")


class NB2RDirectNLLLoss(DirectNegativeBinomialNLLLoss2):
    """NB2 likelihood with L2/Jacobian on ``(log mu_norm, log q)``."""

    @staticmethod
    def _direct_from_output(out):
        log_mu_norm = out[:, 0] + out[:, 1]   # log(r * b)
        log_q = out[:, 0] - out[:, 1]         # log(r / b)
        return log_mu_norm, log_q


# -------------------- sckModel class --------------------
_MODEL_REGISTRY = {
    "BP3K": (BetaPoissonPredictor3, BetaPoissonNLLLoss3),
    "BP3D": (DirectBurstPredictor3, DirectBetaPoissonNLL3),
    "BP3R": (RatioBurstPredictor3, RatioBetaPoissonNLL3),
    "NB2D": (DirectNegativeBinomialPredictor2, DirectNegativeBinomialNLLLoss2),
    "NB2R": (NB2RDirectPredictor, NB2RDirectNLLLoss),
}

# Public factory allow-list.  The other registry entries remain available to
# internal/comparator code, but callers may only instantiate these two names.
PUBLIC_MODEL_NAMES = ("BP3R", "NB2D")

# Models whose loss regularises physically interpretable direct axes.
DIRECT_MODEL_NAMES = ("BP3D", "NB2D")
# Direct models that accept the optional Gaussian prior on log B.
PRIOR_MODEL_NAMES = ("BP3D",)

# Older checkpoints store the pre-rename name.  Keep read compatibility only;
# new models must use one of the five public names above.
_LEGACY_NAME_ALIASES = {"BP3": "BP3K", "NB2": "NB2D"}


_CHECKPOINT_FORMAT = "burstkin.sckModel.checkpoint"
_CHECKPOINT_VERSION = 1


def _torch_load(path, map_location="cpu"):
    """Load a checkpoint, accepting both torch>=2.6 and older defaults."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only argument
        return torch.load(path, map_location=map_location)


def _strip_module_prefix(state_dict):
    """Remove a leading ``module.`` prefix left by DataParallel checkpoints."""
    if (isinstance(state_dict, dict) and state_dict
            and all(str(k).startswith("module.") for k in state_dict)):
        return {str(k)[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def _state_dict_input_dim(state_dict):
    """Infer the input dimension from the first trunk layer of a raw state dict."""
    for key in ("trunk.0.weight", "net.0.weight"):
        value = state_dict.get(key)
        if value is not None and hasattr(value, "shape") and len(value.shape) == 2:
            return int(value.shape[1])
    return None


def _infer_legacy_model_name(state_dict):
    """Infer a model variant from a raw (metadata-free) state dict.

    Raw checkpoints carry no variant metadata.  BP3K is recognised by its
    ``dropout_w`` parameter.  Two-output heads default to NB2D (the same
    physical head as NB2R); three-output heads remain ambiguous (BP3K, BP3D
    or BP3R) and must be loaded with an explicit ``name``.
    """
    head_key = "head.weight" if "head.weight" in state_dict else "net.5.weight"
    head = state_dict.get(head_key)
    if head is None or not hasattr(head, "shape"):
        raise ValueError("Cannot infer model type: checkpoint has no head.weight.")
    out_dim = int(head.shape[0])
    if "dropout_w" in state_dict:
        return "BP3K"
    if out_dim == 2:
        return "NB2D"
    if out_dim == 3:
        raise ValueError(
            "Ambiguous legacy checkpoint: a 3-output head without metadata "
            "could be BP3K, BP3D or BP3R. Re-run with name='BP3K', "
            "name='BP3D' or name='BP3R'.")
    raise ValueError(f"Cannot infer model type from head with {out_dim} outputs.")


class sckModel:
    """High-level wrapper for a burstkin model variant.

    Public factory for the two supported model variants, all sharing the
    same 26/31 -> 32 -> 32 -> 32 Softplus trunk:

    * ``"BP3R"`` -- Beta-Poisson on mean/ratio axes
      (log mu_norm, log r = log(F/B), logit p_on).
    * ``"NB2D"`` -- negative binomial with regularisation on
      log mu_norm and log r.

    The other registry entries (``BP3K``, ``BP3D``, ``NB2R``) remain available
    to internal/comparator code, but are intentionally not accepted by this
    public factory.  The default is ``"NB2D"``.
    New training runs should use :func:`burstkin.train`, whose default is
    NB2D + V3.

    Usage
    -----
    >>> model = sckModel(name="NB2D", input_dim=31)
    >>> model.model     # PyTorch predictor
    >>> model.loss_fn   # Matching likelihood + regularisation

    Parameters
    ----------
    name : {"BP3R", "NB2D"}, default="NB2D"
        Public model variant.
    input_dim : int, default=26
        Input feature dimension (26 for V1, 31 for V3).
    hidden_dim : int, default=32
        Predictor hidden-layer dimension.
    target_sum : float, default=1e4
        Target sum for library-size normalization.
    l2_lambda : float, default=1e-4
        L2 regularization coefficient.
    smooth_lambda : float, default=1e-4
        Jacobian smoothing coefficient.
    dropout_rate : {0, None, float}, default=0
        Only supported for BP3K; retains the original technical-dropout path
        (off by default in the paper's fits).
    loss_kwargs : dict, optional
        Extra loss arguments.  For BP3D the defaults are
        ``prior_b_mean=log(0.3)``, ``prior_b_sd=1.0`` and
        ``prior_b_weight=0.0`` (prior off).  Pass
        ``{"prior_b_weight": 0.02}`` to enable the B prior.  The other four
        models have no prior and reject ``prior_*`` arguments.
    feature_name : {"v1", "v3"}, optional
        Feature set cooperating with ``input_dim``.  Inferred from the
        dimension when omitted; stored in checkpoints for prediction.
    """

    def __init__(self, name: str = "NB2D", input_dim: int = 26,
                 hidden_dim: int = 32,
                 target_sum: float = 1e4, l2_lambda: float = 1e-4,
                 smooth_lambda: float = 1e-4, dropout_rate=0,
                 loss_kwargs=None, feature_name=None, _allow_internal=False):
        # Backwards compatibility with the old ``sckModel(input_dim=...)`` positional form.
        if isinstance(name, (int, np.integer)):
            input_dim = int(name)
            name = "NB2D"
        allowed = _MODEL_REGISTRY if _allow_internal else PUBLIC_MODEL_NAMES
        if name not in allowed:
            raise ValueError(
                f"Unsupported model name: {name!r}. "
                f"Choose from {sorted(allowed)}.")
        if dropout_rate != 0 and name != "BP3K":
            raise ValueError(
                "dropout_rate is only supported for BP3K, which is not a "
                "public model name.")

        if feature_name is not None:
            # Imported lazily to keep models.py usable without numba at import time.
            from .features import get_feature_extractor
            extractor_cls = get_feature_extractor(feature_name)
            ext_dim = getattr(extractor_cls, "n_features", None)
            if ext_dim is not None and int(ext_dim) != int(input_dim):
                raise ValueError(
                    f"feature_name={feature_name!r} expects input_dim={ext_dim}, "
                    f"got {input_dim}.")
            feature_name = getattr(extractor_cls, "feature_name", feature_name)
        else:
            from .features import feature_name_from_input_dim
            try:
                feature_name = feature_name_from_input_dim(input_dim)
            except ValueError:
                feature_name = None   # custom extractor; must be supplied at predict time

        self.name = name
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        self.dropout_rate = dropout_rate
        self.feature_name = feature_name
        self.loss_history = []    # Training loss history, converted to pd.DataFrame after training

        predictor_cls, loss_cls = _MODEL_REGISTRY[name]
        self.model = predictor_cls(input_dim, hidden_dim)

        # Model-specific defaults (BP3D B prior, off by default).
        loss_overrides = dict(DEFAULT_LOSS_KWARGS.get(name, {}))
        if loss_kwargs is not None:
            if not isinstance(loss_kwargs, dict):
                raise TypeError("loss_kwargs must be a dict or None")
            loss_overrides.update(loss_kwargs)
        if "target_sum" in loss_overrides:
            raise ValueError(
                "target_sum must be passed directly to sckModel(...), not "
                "through loss_kwargs; burstkin.train fixes it to "
                "median(library_size) for the velocity null.")
        prior_keys = {"prior_b_mean", "prior_b_sd", "prior_b_weight"}
        unsupported = prior_keys.intersection(loss_overrides)
        if unsupported and name not in PRIOR_MODEL_NAMES:
            raise ValueError(
                f"{sorted(unsupported)} only supported by "
                f"{list(PRIOR_MODEL_NAMES)} (got {name!r}).")
        self.loss_kwargs = loss_overrides

        model_loss_kwargs = dict(
            l2_lambda=self.l2_lambda,
            smooth_lambda=self.smooth_lambda,
            target_sum=self.target_sum,
        )
        if name == "BP3K":
            model_loss_kwargs["dropout_rate"] = dropout_rate
        model_loss_kwargs.update(loss_overrides)
        self.loss_fn = loss_cls(**model_loss_kwargs)
        self.param_names = tuple(self.model.param_names)
        self.has_zero_inflation = bool(self.model.has_zero_inflation)

    def get_config(self):
        """Return the constructor arguments needed to rebuild this model."""
        return {
            "name": self.name,
            "input_dim": int(self.input_dim),
            "hidden_dim": int(self.hidden_dim),
            "target_sum": float(self.target_sum),
            "l2_lambda": float(self.l2_lambda),
            "smooth_lambda": float(self.smooth_lambda),
            "dropout_rate": self.dropout_rate,
            "loss_kwargs": dict(self.loss_kwargs),
            "feature_name": self.feature_name,
        }

    def save(self, path):
        """Save model weights plus the metadata needed for inference.

        The payload contains the model name, input dimension, feature set,
        ``target_sum``, effective loss overrides and, for direct BP models, the
        effective ``prior_b_weight`` (0 by default).  Raw ``state_dict`` files
        remain loadable through :meth:`load` for backwards compatibility.
        """
        payload = {
            "format": _CHECKPOINT_FORMAT,
            "format_version": _CHECKPOINT_VERSION,
            "model_name": self.name,
            "feature_name": self.feature_name,
            "input_dim": int(self.input_dim),
            "prior_b_weight": self.loss_kwargs.get("prior_b_weight"),
            "model_config": self.get_config(),
            "state_dict": self.model.state_dict(),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path, map_location="cpu", name=None, input_dim=None,
             feature_name=None, target_sum=None):
        """Load a checkpoint saved by :meth:`save` or a legacy raw state dict.

        New checkpoints carry metadata, so BP3D/V3 selection is automatic.
        Legacy raw state dicts have no metadata: BP3 is recognised by its
        ``dropout_w`` parameter and the feature set is inferred from the input
        dimension (26 -> V1, 31 -> V3).  Ambiguous 3-output checkpoints must be
        loaded with an explicit ``name``.  ``target_sum`` cannot be recovered
        from a raw checkpoint and defaults to 1e4; this affects loss/moment
        evaluation but not prediction.

        Parameters
        ----------
        path : str or path-like
            Checkpoint file.
        map_location : str, default="cpu"
            Device mapping passed to ``torch.load``.
        name, input_dim, feature_name, target_sum : optional
            Explicit overrides.  For metadata checkpoints these override the
            saved values; for raw state dicts they disambiguate the model.
        """
        payload = _torch_load(path, map_location=map_location)
        if isinstance(payload, dict) and payload.get("format") == _CHECKPOINT_FORMAT:
            version = int(payload.get("format_version", 1))
            if version > _CHECKPOINT_VERSION:
                raise ValueError(
                    f"Checkpoint format version {version} is newer than this "
                    f"burstkin build supports ({_CHECKPOINT_VERSION}).")
            config = dict(payload["model_config"])
            if name is not None:
                config["name"] = name
            if input_dim is not None:
                config["input_dim"] = int(input_dim)
            if feature_name is not None:
                config["feature_name"] = feature_name
            if target_sum is not None:
                config["target_sum"] = float(target_sum)
            config["name"] = _LEGACY_NAME_ALIASES.get(
                config.get("name"), config.get("name"))
            # Checkpoints may carry any registry variant, including legacy
            # comparators; loading is not the public model-name selector.
            model = cls(**config, _allow_internal=True)
            model.model.load_state_dict(payload["state_dict"])
            return model

        # Legacy raw state dict (possibly with a ``net.*`` or ``module.`` prefix).
        state_dict = _strip_module_prefix(payload)
        if not isinstance(state_dict, dict):
            raise TypeError(f"Unrecognised checkpoint at {path!r}: {type(payload)}")
        resolved_dim = int(input_dim) if input_dim is not None else \
            _state_dict_input_dim(state_dict)
        if resolved_dim is None:
            raise ValueError("Cannot infer input_dim from legacy checkpoint; "
                             "pass input_dim explicitly.")
        resolved_name = name if name is not None else \
            _infer_legacy_model_name(state_dict)
        resolved_name = _LEGACY_NAME_ALIASES.get(resolved_name, resolved_name)
        model = cls(
            name=resolved_name,
            input_dim=resolved_dim,
            target_sum=1e4 if target_sum is None else float(target_sum),
            feature_name=feature_name,
            _allow_internal=True,
        )
        model.model.load_state_dict(state_dict)
        return model

    def __repr__(self):
        return (
            f"sckModel(name='{self.name}', "
            f"input_dim={self.input_dim}, "
            f"feature_name={self.feature_name!r}, "
            f"l2_lambda={self.l2_lambda}, "
            f"smooth_lambda={self.smooth_lambda}, "
            f"target_sum={self.target_sum}, "
            f"model={self.model.__class__.__name__}, "
            f"loss_fn={self.loss_fn.__class__.__name__})"
        )
