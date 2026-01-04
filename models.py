# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import torch.special as special
import numpy as np

class BetaPoissonIntegratorQuad(nn.Module):
    def __init__(self, n_nodes=64):
        super().__init__()
        self.n_nodes = n_nodes

        # 1. 预计算高斯-勒让德节点和权重 (映射到 [0, 1])
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        nodes_01 = (nodes + 1) / 2
        weights_01 = weights / 2
        
        # 注册为 Buffer，这样它们会随模型移动到 GPU，且不会被计入梯度更新
        self.register_buffer('nodes_raw', torch.tensor(nodes_01, dtype=torch.float32))
        self.register_buffer('weights_raw', torch.tensor(weights_01, dtype=torch.float32))

    def forward(self, alpha, beta, lambda1, x_obs):
        # 显式确保设备一致性：将 buffer 移动到输入张量所在的设备
        # 使用 .to(alpha.device) 是处理多 GPU 或 CPU/GPU 切换的最稳妥做法
        device = alpha.device
        z = self.nodes_raw.to(device).unsqueeze(1)    # (n_nodes, 1)
        w = self.weights_raw.to(device).unsqueeze(1)  # (n_nodes, 1)

        # 准备输入维度: (batch_size,) -> (1, batch_size)
        a = alpha.clamp(min=1e-2).unsqueeze(0)
        b = beta.clamp(min=1e-2).unsqueeze(0)
        l1 = lambda1.unsqueeze(0)
        x = x_obs.unsqueeze(0)

        # --- 1. 计算 Beta 分布对数概率密度 ---
        # log_B = lgamma(a) + lgamma(b) - lgamma(a+b)
        log_B = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        # 报错位置：这里 z 必须在 GPU 上才能与 a 进行运算
        log_pdf_beta = (a - 1) * torch.log(z) + (b - 1) * torch.log(1 - z) - log_B

        # --- 2. 计算 Poisson 分布对数概率质量 ---
        curr_lambda = z * l1
        log_pmf_poisson = x * torch.log(curr_lambda + 1e-12) - curr_lambda - torch.lgamma(x + 1)

        # --- 3. 整合数值积分 ---
        combined_log = log_pdf_beta + log_pmf_poisson + torch.log(w)
        
        # 在节点维度 (dim=0) 进行 logsumexp
        log_final_prob = torch.logsumexp(combined_log, dim=0)

        return torch.exp(log_final_prob)

# -------------------- BetaPoisson相关 --------------------
class BetaPoissonIntegratorMC(nn.Module):
    def __init__(self, n_samples=5000, poisson_threshold=100):
        super().__init__()
        self.n_samples = n_samples
        self.poisson_threshold = poisson_threshold  # 切换阈值

    def forward(self, alpha, beta, lambda1, x_obs):
        beta_dist = torch.distributions.Beta(alpha.clamp(min=1e-2), beta.clamp(min=1e-2))
        p_samples = beta_dist.rsample((self.n_samples,))  # (n_samples, batch)

        lambda_poisson = lambda1.unsqueeze(0) * p_samples  # (n_samples, batch)

        # 将观测值扩展到与采样维度一致，避免掩码索引形状不匹配
        x_obs_expanded = x_obs.unsqueeze(0).expand_as(lambda_poisson)  # (n_samples, batch)

        # 根据阈值选择分布，仅计算需要的分支，避免构建两个大计算图
        use_normal = lambda_poisson > self.poisson_threshold
        log_probs = torch.empty_like(lambda_poisson)

        if (~use_normal).any():
            lp_poisson = lambda_poisson[~use_normal]
            x_poisson = x_obs_expanded[~use_normal]
            poisson_dist = torch.distributions.Poisson(lp_poisson)
            log_probs[~use_normal] = poisson_dist.log_prob(x_poisson)

        if use_normal.any():
            mean_normal = lambda_poisson[use_normal]
            std_normal = torch.sqrt(mean_normal + 1e-3)  # 防止零方差
            normal_dist = torch.distributions.Normal(mean_normal, std_normal)
            x_normal = x_obs_expanded[use_normal]
            # 使用 clamp_min 避免概率钉死为常数，保留梯度
            prob_interval = normal_dist.cdf(x_normal + 0.5) - normal_dist.cdf(x_normal - 0.5)
            prob_interval = torch.clamp(prob_interval, min=1e-12)
            log_probs[use_normal] = torch.log(prob_interval)

        # 蒙特卡洛积分
        log_mean_prob = torch.logsumexp(log_probs, dim=0) - torch.log(torch.tensor(self.n_samples, device=lambda1.device, dtype=log_probs.dtype))
        return torch.exp(log_mean_prob)

class BetaPoissonPredictor3(nn.Module):
    """预测kon, koff, ksyn（动态输入维度）"""
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 3)  # 输出: pon, kon, ksyn
        )
        self._init_weights()
    
    def _init_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                if layer is self.net[-1]:  # 输出层特殊初始化
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.constant_(layer.bias[0], 0.1)  # pon
                    nn.init.constant_(layer.bias[1], 1)  # kon
                    nn.init.constant_(layer.bias[2], 1)  # ksyn
                else:  # 隐藏层
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.constant_(layer.bias, 0.01)                    
    
    def forward(self, x):
        raw = self.net(x)
        logit_pon = raw[:, 0]
        log_kon = torch.clamp(raw[:, 1], min=-9, max=7)
        log_ksyn = torch.clamp(raw[:, 2], min=-9, max=7)
        
        # 根据物理公式推导 log_koff
        # log_koff = log_kon - logit_pon
        log_koff = torch.clamp(log_kon - logit_pon, min=-9, max=7)
        
        # 为了计算 Jacobian 和 NLL，我们返回 log 空间的所有参数
        return torch.stack([log_kon, log_koff, log_ksyn], dim=1)

class BetaPoissonNLLLoss3(nn.Module):
    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4):
        super().__init__()
        self.integrator = BetaPoissonIntegratorQuad()
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda # 平滑权重，调大它可以消除“回钩”
        self.target_sum = target_sum
        
    def forward(self, model, x_input, x_obs, library_size):
        # 1. 开启输入梯度追踪，用于计算 Jacobian
        x_input.requires_grad_(True)
        
        # 2. 前向传播
        log_params = model(x_input)
        log_kon, log_koff, log_ksyn = log_params[:, 0], log_params[:, 1], log_params[:, 2]
        
        # --- 核心：雅可比平滑项 (Jacobian Regularization) ---
        # 计算输出对输入的导数。如果导数（斜率）太大或突变，则增加惩罚。
        def calc_jacobian_norm(output, inputs):
            # output: [Batch, 1] (如 log_kon)
            # inputs: [Batch, Dim] (输入特征)
            
            grads = torch.autograd.grad(
                outputs=output.sum(), 
                inputs=inputs,
                create_graph=True, 
                retain_graph=True
            )[0]
            
            # 核心修改：
            # 1. (grads**2).sum(dim=1) -> 计算每个样本在特征空间上的梯度长度（范数平方）
            # 2. .mean() -> 对整个 Batch 取平均，保证 Loss 不随 Batch Size 缩放
            return (grads**2).sum(dim=1).mean()

        j_loss = calc_jacobian_norm(log_kon, x_input) + \
                 calc_jacobian_norm(log_koff, x_input) + \
                 calc_jacobian_norm(log_ksyn, x_input)
        smooth_loss = self.smooth_lambda * j_loss
        
        # 3. 基础似然计算 (还原为线性尺度)
        kon, koff, ksyn = torch.exp(log_kon), torch.exp(log_koff), torch.exp(log_ksyn)
        lambda_eff = ksyn * (library_size / self.target_sum)
        
        prob = self.integrator(kon, koff, lambda_eff, x_obs)
        nll_loss = -torch.log(torch.clamp(prob, 1e-8, 1.0)).mean()
        
        # 4. 基础 L2 正则
        l2_loss = self.l2_lambda * (log_params**2).mean()
        
        # 5. 总损失
        total_loss = nll_loss + l2_loss + smooth_loss
        # 返回字典以便追踪
        loss_dict = {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss
        }
        
        return total_loss, loss_dict

# -------------------- sckModel 类 --------------------
class sckModel:
    def __init__(self, name: str, input_dim: int = 26, hidden_dim: int = 32, target_sum: float = 1e4,
                 l2_lambda: float = 1e-4, smooth_lambda: float = 1e-4):
        """
        初始化 sckModel，并根据名称自动加载对应的预测器和损失函数。
        
        参数:
            name (str): 模型名称，如 "BP3", "NB2"。
            input_dim (int): 输入特征维度，默认为 26。
            hidden_dim (int): 隐藏层维度，默认为 32。
            l2_lambda (float): L2 正则化系数。
        """
        self.name = name
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.l2_lambda = l2_lambda
        self.smooth_lambda = smooth_lambda
        self.target_sum = target_sum
        self.loss_history = [] # 收集训练 Step 的损失
        self.model = None       # 存储 PyTorch 模型 (Predictor)
        self.loss_fn = None     # 存储 PyTorch 损失函数 (NLLLoss)
        
        """根据模型名称加载对应的预测器和损失函数。"""
        if self.name == "BP3":
            self.model = BetaPoissonPredictor3(input_dim, hidden_dim)
            self.loss_fn = BetaPoissonNLLLoss3(l2_lambda=self.l2_lambda, target_sum=self.target_sum, smooth_lambda=smooth_lambda)
        else:
            raise ValueError(f"Unsupported model_name: {self.name}")

    def __repr__(self):
        return f"sckModel(name='{self.name}', l2_lambda={self.l2_lambda}, smooth_lambda={self.smooth_lambda}, target_sum={self.target_sum}, model={self.model.__class__.__name__}, loss_fn={self.loss_fn.__class__.__name__})"
