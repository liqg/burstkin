# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import torch.special as special
import numpy as np

class BetaPoissonIntegratorQuad(nn.Module):
    r"""Beta-Poisson 边缘似然的 Gauss-Legendre 数值积分器。

    核心科学问题：
    在转录爆发模型中，每个基因在单个细胞中的 mRNA 计数 X 服从
    Beta-Poisson 混合分布。基因的转录活性状态（on/off）由 Beta 分布刻画，
    在 on 状态下转录本以 Poisson 过程产生。

    数学形式：
        X ~ Poisson(λ · z),   z ~ Beta(α, β)

    其中：
        α = kon  (burst frequency, 爆发频率)
        β = koff (burst duration 倒数, 关闭速率)
        λ = ksyn · (library_size / target_sum)  (有效合成速率, 经测序深度校正)
        z = 转录活动比例 (0-1 之间的随机变量)

    边缘似然（即观测到 x 个 mRNA 的概率）：
        P(x | α, β, λ) = ∫₀¹ P(x | λz) · Beta(z | α, β) dz
                       = ∫₀¹ Poisson(x; λz) · z^{α-1}(1-z)^{β-1} / B(α,β) dz

    本类使用 Gauss-Legendre 求积公式进行数值积分：
        ∫₀¹ f(z) dz ≈ Σᵢ wᵢ · f(zᵢ)

    其中 zᵢ 和 wᵢ 分别是 Legendre 多项式的根（映射到 [0,1]）和权重。

    Parameters
    ----------
    n_nodes : int, default=64
        Gauss-Legendre 求积节点数。节点越多积分越精确，但计算量线性增长。
        64 个节点在大多数场景下能达到足够的精度。
    """
    def __init__(self, n_nodes=64):
        super().__init__()
        self.n_nodes = n_nodes

        # 预计算高斯-勒让德节点和权重 (映射到 [0, 1])
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        nodes_01 = (nodes + 1) / 2
        weights_01 = weights / 2

        # 注册为 Buffer，随模型移动到 GPU, 不计入梯度
        self.register_buffer('nodes_raw', torch.tensor(nodes_01, dtype=torch.float32))
        self.register_buffer('weights_raw', torch.tensor(weights_01, dtype=torch.float32))

    def forward(self, alpha, beta, lambda1, x_obs):
        r"""计算 Beta-Poisson 边缘似然 P(x | α, β, λ)。

        Parameters
        ----------
        alpha : Tensor, shape (batch_size,)
            kon (burst frequency) 参数。
        beta : Tensor, shape (batch_size,)
            koff (burst duration 倒数) 参数。
        lambda1 : Tensor, shape (batch_size,)
            经文库大小校正的有效合成速率 ksyn · (lib_size / target_sum)。
        x_obs : Tensor, shape (batch_size,)
            观测到的 mRNA 计数。

        Returns
        -------
        prob : Tensor, shape (batch_size,)
            每个样本的 Beta-Poisson 边缘概率 P(x | α, β, λ)。
        """
        # 确保 buffer 与输入在同一设备 (CPU/GPU)
        device = alpha.device
        z = self.nodes_raw.to(device).unsqueeze(1)    # (n_nodes, 1)
        w = self.weights_raw.to(device).unsqueeze(1)  # (n_nodes, 1)

        # 维度扩展: (batch_size,) -> (1, batch_size)
        a = alpha.clamp(min=1e-2).unsqueeze(0)
        b = beta.clamp(min=1e-2).unsqueeze(0)
        l1 = lambda1.unsqueeze(0)
        x = x_obs.unsqueeze(0)

        # --- Step 1: Beta 分布对数概率密度 ---
        # log B(α,β) = ln Γ(α) + ln Γ(β) - ln Γ(α+β)
        log_B = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        log_pdf_beta = (a - 1) * torch.log(z) + (b - 1) * torch.log(1 - z) - log_B

        # --- Step 2: Poisson 分布对数概率质量 ---
        curr_lambda = z * l1  # 有效 Poisson 速率
        log_pmf_poisson = x * torch.log(curr_lambda + 1e-12) - curr_lambda - torch.lgamma(x + 1)

        # --- Step 3: 数值积分 (Gauss-Legendre) ---
        combined_log = log_pdf_beta + log_pmf_poisson + torch.log(w)
        log_final_prob = torch.logsumexp(combined_log, dim=0)  # 在节点维度聚合

        return torch.exp(log_final_prob)

# -------------------- BetaPoisson相关 --------------------
class BetaPoissonIntegratorMC(nn.Module):
    r"""Beta-Poisson 边缘似然的蒙特卡洛积分器。

    与 BetaPoissonIntegratorQuad 计算相同的边缘似然 P(x|α,β,λ)，
    但使用 Monte Carlo 采样代替确定性求积。

    数学形式：
        P(x | α, β, λ) = ∫₀¹ Poisson(x; λz) · Beta(z | α, β) dz
                       ≈ (1/N) Σᵢ Poisson(x; λzᵢ),  zᵢ ~ Beta(α, β)

    当 λ 较大 ( > poisson_threshold) 时，使用 Normal 近似替代 Poisson：
        Poisson(λ) ≈ Normal(μ=λ, σ=√λ)

    以避免数值溢出和梯度消失。

    Parameters
    ----------
    n_samples : int, default=5000
        Monte Carlo 采样数。越多越精确，但计算开销线性增长。
    poisson_threshold : int, default=100
        切换到 Normal 近似的 λ 阈值。当 λ > 此值时，用
        Normal(λ, √λ) 近似 Poisson(λ) 以避免数值问题。
    """
    def __init__(self, n_samples=5000, poisson_threshold=100):
        super().__init__()
        self.n_samples = n_samples
        self.poisson_threshold = poisson_threshold

    def forward(self, alpha, beta, lambda1, x_obs):
        r"""计算 Beta-Poisson 边缘似然 P(x | α, β, λ) [MC版本]。

        Parameters
        ----------
        alpha : Tensor, shape (batch_size,)
            kon (burst frequency) 参数。
        beta : Tensor, shape (batch_size,)
            koff (burst duration 倒数) 参数。
        lambda1 : Tensor, shape (batch_size,)
            经文库大小校正的有效合成速率。
        x_obs : Tensor, shape (batch_size,)
            观测到的 mRNA 计数。

        Returns
        -------
        prob : Tensor, shape (batch_size,)
            每个样本的 Beta-Poisson 边缘概率。
        """
        # 从 Beta 分布采样
        beta_dist = torch.distributions.Beta(alpha.clamp(min=1e-2), beta.clamp(min=1e-2))
        p_samples = beta_dist.rsample((self.n_samples,))  # (n_samples, batch)

        lambda_poisson = lambda1.unsqueeze(0) * p_samples  # (n_samples, batch)

        x_obs_expanded = x_obs.unsqueeze(0).expand_as(lambda_poisson)

        # 根据 Poisson 速率大小选择不同计算方法
        use_normal = lambda_poisson > self.poisson_threshold
        log_probs = torch.empty_like(lambda_poisson)

        # 分支1: 小 λ → 直接使用 Poisson 分布
        if (~use_normal).any():
            lp_poisson = lambda_poisson[~use_normal]
            x_poisson = x_obs_expanded[~use_normal]
            poisson_dist = torch.distributions.Poisson(lp_poisson)
            log_probs[~use_normal] = poisson_dist.log_prob(x_poisson)

        # 分支2: 大 λ → Normal 近似 (避免 Poisson 数值溢出)
        if use_normal.any():
            mean_normal = lambda_poisson[use_normal]
            std_normal = torch.sqrt(mean_normal + 1e-3)  # 防止零方差
            normal_dist = torch.distributions.Normal(mean_normal, std_normal)
            x_normal = x_obs_expanded[use_normal]
            # 连续性校正: P(X=x) ≈ Φ(x+0.5|μ,σ) - Φ(x-0.5|μ,σ)
            prob_interval = normal_dist.cdf(x_normal + 0.5) - normal_dist.cdf(x_normal - 0.5)
            prob_interval = torch.clamp(prob_interval, min=1e-12)
            log_probs[use_normal] = torch.log(prob_interval)

        # MC 积分: log( (1/N) Σᵢ p(x|zᵢ) ) = logsumexp(log p(x|zᵢ)) - log N
        log_mean_prob = torch.logsumexp(log_probs, dim=0) - torch.log(
            torch.tensor(self.n_samples, device=lambda1.device, dtype=log_probs.dtype))
        return torch.exp(log_mean_prob)

class BetaPoissonPredictor3(nn.Module):
    r"""BP3 爆发参数预测器 (神经网络)。

    从 26 维局部邻域特征映射到三个爆发动力学参数:
        kon (burst frequency), koff (off-rate), ksyn (synthesis rate)

    网络架构:
        Linear(26, 32) → Softplus → Linear(32, 32) → Softplus →
        Linear(32, 32) → Linear(32, 3)

    输出层 3 个神经元分别对应:
        [0] logit(pon) = log( kon / koff )   — 启动概率的对数几率
        [1] log(kon)                          — 爆发频率 (log-space)
        [2] log(ksyn)                         — 合成速率 (log-space)

    关键物理约束 (由 forward 通过恒等关系自动满足):
        koff = kon · (1/pon - 1)
        ⇔ log(koff) = log(kon) - logit(pon)

    所有参数在对数空间 (log-space) 中输出，范围限制在 [-9, 7] 之间
    对应物理值范围约 [0.0001, 1097]，覆盖 scRNA-seq 数据的典型动态范围。

    Parameters
    ----------
    input_dim : int, default=26
        输入特征维度（对应 PointFeatureExtractor 的 26 维输出）。
    hidden_dim : int, default=32
        隐藏层维度。
    """
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 3)  # 输出: logit(pon), log(kon), log(ksyn)
        )
        self._init_weights()
        # 全局 dropout 函数权重 [w0, w1, w2]（仅 dropout_rate=None 自动学习时使用）
        # π = sigmoid(w0 + w1·log(library_size) + w2·log(μ))
        self.dropout_w = nn.Parameter(torch.zeros(3))

    def _init_weights(self):
        """参数初始化：输出层用小方差 Normal + 合理偏置，隐藏层用 Xavier。"""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                if layer is self.net[-1]:  # 输出层
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.constant_(layer.bias[0], 0.1)   # logit(pon) ≈ 0.52
                    nn.init.constant_(layer.bias[1], 1.0)   # log(kon)  ≈ e ≈ 2.72
                    nn.init.constant_(layer.bias[2], 1.0)   # log(ksyn) ≈ e ≈ 2.72
                else:  # 隐藏层
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.constant_(layer.bias, 0.01)

    def forward(self, x):
        r"""前向传播：特征 → 爆发参数 (log-space)。

        Parameters
        ----------
        x : Tensor, shape (batch_size, input_dim)
            输入特征矩阵（PointFeatureExtractor 的输出）。

        Returns
        -------
        log_params : Tensor, shape (batch_size, 3)
            三列分别为 [log(kon), log(koff), log(ksyn)]。
            在对数空间返回以便于 Jacobian 正则化和 NLL 计算。
        """
        raw = self.net(x)
        logit_pon = raw[:, 0]
        log_kon = torch.clamp(raw[:, 1], min=-9, max=7)
        log_ksyn = torch.clamp(raw[:, 2], min=-9, max=7)

        # 恒等关系: log(koff) = log(kon) - logit(pon)
        # 推导: pon = kon / (kon + koff)  ⇔  koff = kon(1/pon - 1)
        #       logit(pon) = log(kon/koff) ⇔ log(koff) = log(kon) - logit(pon)
        log_koff = torch.clamp(log_kon - logit_pon, min=-9, max=7)

        return torch.stack([log_kon, log_koff, log_ksyn], dim=1)

class BetaPoissonNLLLoss3(nn.Module):
    r"""BP3 模型损失函数：负对数似然 + L2 正则 + Jacobian 平滑。

    损失函数由三部分组成：

    (1) 负对数似然 (NLL)：
        ℓ_nll = -mean[ log P(x_obs | kon, koff, λ_eff) ]
    其中 λ_eff = ksyn · (library_size / target_sum) 为经测序深度校正的
    有效合成速率，P(x|·) 由 BetaPoissonIntegratorQuad 数值积分计算。

    (2) L2 正则化：
        ℓ_l2 = λ_l2 · mean( log_params² )

    (3) Jacobian 平滑 (核心创新)：
        ℓ_jacob = λ_smooth · Σ_{p∈{kon,koff,ksyn}} mean( ||∇_x log(p)||² )
    该惩罚项约束模型输出对输入特征的梯度，防止预测参数在特征空间中
    剧烈变化，消除训练中常见的"回钩"现象。

    总损失：
        ℓ_total = ℓ_nll + ℓ_l2 + ℓ_jacob

    Parameters
    ----------
    l2_lambda : float, default=1e-4
        L2 正则化系数。
    smooth_lambda : float, default=1e-4
        Jacobian 平滑系数。增大此值可抑制参数预测的剧烈波动。
    target_sum : float, default=1e4
        文库大小标准化的目标总和 (target_sum)。用于校正不同细胞间的
        测序深度差异: λ_eff = ksyn · (lib_size / target_sum)。
    """
    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4, dropout_rate=0):
        super().__init__()
        self.integrator = BetaPoissonIntegratorQuad()
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        # dropout 模式: 0=禁用(标准BP3) | None=自动学习 π(lib,μ) | (0,1)内固定 π
        self.dropout_rate = dropout_rate

    def forward(self, model, x_input, x_obs, library_size):
        r"""计算 BP3 损失。

        Parameters
        ----------
        model : nn.Module
            BetaPoissonPredictor3 实例。
        x_input : Tensor, shape (batch_size, input_dim)
            输入特征。
        x_obs : Tensor, shape (batch_size,)
            观测到的 mRNA 计数。
        library_size : Tensor, shape (batch_size,)
            每个细胞的文库大小（总 UMI 数）。

        Returns
        -------
        total_loss : Tensor
            标量损失值 (用于反向传播)。
        loss_dict : dict
            包含各分量用于监控: 'total', 'nll', 'l2', 'smooth'。
        """
        # 1. 开启输入梯度追踪 → 计算 Jacobian
        x_input.requires_grad_(True)

        # 2. 前向预测 (log-space)
        log_params = model(x_input)
        log_kon, log_koff, log_ksyn = log_params[:, 0], log_params[:, 1], log_params[:, 2]

        # --- Jacobian 正则化 ---
        def calc_jacobian_norm(output, inputs):
            """计算 ||∇_inputs output||² 的 batch 均值。

            即每个样本在特征空间上的梯度范数平方的平均值。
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

        # 3. NLL: 还原为线性尺度并计算 Beta-Poisson 似然
        kon, koff, ksyn = torch.exp(log_kon), torch.exp(log_koff), torch.exp(log_ksyn)
        lambda_eff = ksyn * (library_size / self.target_sum)

        prob = self.integrator(kon, koff, lambda_eff, x_obs)

        # --- dropout (zero-inflation): 分离技术性丢失 ---
        # P(X=0) = π + (1−π)·P_BP(0) ;  P(X=x) = (1−π)·P_BP(x)  (x≥1)
        # dropout_rate: 0=禁用 | None=自动学习 | (0,1)固定。None != 0 → 均视为开启。
        dropout_on = (self.dropout_rate != 0)
        if dropout_on:
            prob0 = self.integrator(kon, koff, lambda_eff, torch.zeros_like(x_obs))
            if self.dropout_rate is None:
                # 自动学习: π = sigmoid(w0 + w1·log(lib) + w2·log(μ))，w 全局共享 → 可辨识
                pon = kon / (kon + koff + 1e-10)
                mu = lambda_eff * pon                          # 期望计数
                logit_pi = (model.dropout_w[0]
                            + model.dropout_w[1] * torch.log(library_size + 1.0)
                            + model.dropout_w[2] * torch.log(mu + 1e-6))
                pi = torch.sigmoid(logit_pi)
                j_loss = j_loss + calc_jacobian_norm(logit_pi, x_input)
            else:
                pi = torch.full_like(x_obs, float(self.dropout_rate))
            prob = torch.where(x_obs == 0, pi + (1 - pi) * prob0, (1 - pi) * prob)

        nll_loss = -torch.log(torch.clamp(prob, 1e-8, 1.0)).mean()

        # 4. L2 正则
        l2_loss = self.l2_lambda * (log_params ** 2).mean()

        # 5. 总损失
        total_loss = nll_loss + l2_loss + smooth_loss
        loss_dict = {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }

        return total_loss, loss_dict

# -------------------- sckModel 类 --------------------
class sckModel:
    """sckinet 模型高层封装。

    统一管理预测器 (Predictor) 和损失函数 (Loss)，提供一致的训练/推理接口。
    使用 BP3 (Beta-Poisson 3-参数) 模型。

    Usage
    -----
    >>> model = sckModel(input_dim=26)
    >>> model.model     # PyTorch nn.Module → BetaPoissonPredictor3
    >>> model.loss_fn   # Loss function → BetaPoissonNLLLoss3

    Parameters
    ----------
    input_dim : int, default=26
        输入特征维度（对应 26 维局部邻域特征）。
    hidden_dim : int, default=32
        预测器隐藏层维度。
    target_sum : float, default=1e4
        文库大小标准化的目标总和。
    l2_lambda : float, default=1e-4
        L2 正则化系数。
    smooth_lambda : float, default=1e-4
        Jacobian 平滑系数。
    """
    def __init__(self, input_dim: int = 26, hidden_dim: int = 32, target_sum: float = 1e4,
                 l2_lambda: float = 1e-4, smooth_lambda: float = 1e-4, dropout_rate=0):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        self.dropout_rate = dropout_rate
        self.loss_history = []    # 训练损失历史 (list, 训练结束后转为 pd.DataFrame)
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
