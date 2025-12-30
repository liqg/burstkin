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

class ZifBetaPoissonPredictor3(nn.Module):
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        # 共享的主干网络（提取细胞状态特征）
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 分支 1：预测动力学参数 (kon, koff, ksyn)
        self.head_params = nn.Linear(hidden_dim, 3)
        
        # 分支 2：预测“完全关闭”概率 pi (Gate branch)
        self.head_gate = nn.Linear(hidden_dim, 1)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.01)
        # 对 gate 分支进行特殊初始化，初始倾向于“不关闭”
        nn.init.constant_(self.head_gate.bias, -2.0) 

    def forward(self, x):
        feat = self.backbone(x)
        
        # 动力学参数输出
        params = self.head_params(feat)
        kon = torch.exp(torch.clamp(params[:, 0], min=-7, max=7))
        koff = torch.exp(torch.clamp(params[:, 1], min=-7, max=7))
        ksyn = torch.exp(torch.clamp(params[:, 2], min=-7, max=7))
        
        # 预测关闭概率 pi (使用 sigmoid 限制在 0-1)
        # pi = 1 表示完全关闭，pi = 0 表示完全由 BP 分布控制
        pi = torch.sigmoid(self.head_gate(feat)).squeeze(-1)
        
        return kon, koff, ksyn, pi

class ZifBetaPoissonNLLLoss3(nn.Module):
    def __init__(self, l2_lambda=1e-4, target_sum=1e4):
        super().__init__()
        self.integrator = BetaPoissonIntegratorQuad()
        self.l2_lambda = l2_lambda
        self.target_sum = target_sum
        
    def forward(self, model_output, x_obs, library_size):
        # 解包模型输出
        kon, koff, ksyn, pi = model_output
        pi = pi.squeeze(-1)
        
        # 计算 BP 部分的概率 P_bp(x)
        lambda1 = ksyn * (library_size / self.target_sum)
        prob_bp = self.integrator(kon, koff, lambda1, x_obs)
        prob_bp = torch.clamp(prob_bp, min=1e-10, max=1.0)
        
        # 核心逻辑：零膨胀混合概率
        # 当 x_obs > 0 时，is_zero 为 0；当 x_obs == 0 时，is_zero 为 1
        is_zero = (x_obs < 1e-5).float()
        
        # 混合概率公式：
        # P_total = pi * [x==0] + (1 - pi) * P_bp(x)
        total_prob = is_zero * pi + (1 - pi) * prob_bp
        
        # 负对数似然
        nll_loss = -torch.log(total_prob + 1e-10).mean()
        
        # 正则化项
        bsize = ksyn / koff
        reg_loss = self.l2_lambda * (torch.mean(kon**2) + torch.mean(bsize**2) + torch.mean(pi))
        
        return nll_loss + reg_loss

class BetaPoissonPredictor3(nn.Module):
    """预测kon, koff, ksyn（动态输入维度）"""
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),  # 添加Dropout防止过拟合
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # 输出: kon, koff, ksyn
        )
        self._init_weights()
    
    def _init_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                if layer is self.net[-1]:  # 输出层特殊初始化
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.constant_(layer.bias[0], 1)  # kon
                    nn.init.constant_(layer.bias[1], 1)  # koff
                    nn.init.constant_(layer.bias[2], 1)  # ksyn
                else:  # 隐藏层
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.constant_(layer.bias, 0.01)                    
    
    def forward(self, x):
        params = self.net(x)

        assert torch.isfinite(params).all()
        # 使用更稳定的激活函数和裁剪
        kon = torch.exp(torch.clamp(params[:, 0], min=-7, max=7))
        koff = torch.exp(torch.clamp(params[:, 1], min=-7, max=7))     
        ksyn = torch.exp(torch.clamp(params[:, 2], min=-7, max=7))     
        
        return kon, koff, ksyn

class BetaPoissonNLLLoss3(nn.Module):
    def __init__(self, l2_lambda=1e-4, target_sum=1e4):
        super().__init__()
        #self.integrator = BetaPoissonIntegratorMC()
        self.integrator = BetaPoissonIntegratorQuad()
        self.l2_lambda = l2_lambda
        self.target_sum = target_sum
        
    def forward(self, params_pred, x_obs, library_size):
        kon, koff, ksyn = params_pred
        bsize = ksyn/koff
        lambda1 = ksyn * (library_size / self.target_sum)
        prob = self.integrator(kon, koff, lambda1, x_obs)
        prob = torch.clamp(prob, min=1e-8, max=1.0)
        
        l2_loss = self.l2_lambda * (torch.mean(kon**2) + torch.mean(bsize**2))
        
        # Combine all loss components
        total_loss = -torch.log(prob).mean() + l2_loss
        
        return total_loss        

# -------------------- NegativeBinomial相关 --------------------
class NegativeBinomialPredictor2(nn.Module):
    """预测负二项分布的r, b"""
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # 输出: bfreq, bsize
        )
        self._init_weights()
    
    def _init_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                if layer is self.net[-1]:  # 输出层特殊初始化
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.constant_(layer.bias[0], 1.5)  #  r(bfreq)
                    nn.init.constant_(layer.bias[1], 1)  # logits 
                else:  # 隐藏层
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.constant_(layer.bias, 0.01)
    
    def forward(self, x):
        params = self.net(x)
        assert torch.isfinite(params).all()
        
        # 使用指数函数确保参数为正
        r = torch.exp(torch.clamp(params[:, 0], min=-3, max=6))
        b = torch.exp(torch.clamp(params[:, 1], min=-3, max=6))
        
        return r, b, None

class NegativeBinomialNLLLoss2(nn.Module):
    def __init__(self, eps=1e-8, l2_lambda=1e-4, target_sum=1e4):
        super().__init__()
        self.eps = eps
        self.l2_lambda = l2_lambda
        self.target_sum = target_sum

    def forward(self, params_pred, x_obs, library_size):
        r, b, _ = params_pred
        # 负二项分布的均值rb, 归一化来调整b
        adj_b = torch.clamp(b * (library_size / self.target_sum), min=self.eps, max=1e4)

        # 创建负二项分布实例
        nb_dist = torch.distributions.NegativeBinomial(
            total_count = r, 
            logits = torch.log(adj_b)
        )
        # 计算负对数似然
        loss = -nb_dist.log_prob(x_obs)
        l2_loss = self.l2_lambda * (torch.mean(r**2) + torch.mean(b**2))
        
        # Combine all loss components
        total_loss = loss.mean() + l2_loss
        
        return total_loss

class ZifNegativeBinomialPredictor2(nn.Module):
    """预测零膨胀负二项分布的 r, b, pi"""
    def __init__(self, input_dim=None, hidden_dim=32):
        super().__init__()
        # 共享主干网络
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 分支 1: NB参数 (r, b)
        self.head_nb = nn.Linear(hidden_dim, 2)
        # 分支 2: 零膨胀概率 (pi)
        self.head_pi = nn.Linear(hidden_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.01)
        
        # 特殊初始化输出层
        nn.init.normal_(self.head_nb.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head_nb.bias[0], 1.5) # r
        nn.init.constant_(self.head_nb.bias[1], 1.0) # b
        
        # pi 分支：初始偏置设为 -2.0，使 pi 初始值约等于 0.12，倾向于非零膨胀状态
        nn.init.constant_(self.head_pi.bias, -2.0)

    def forward(self, x):
        feat = self.backbone(x)
        
        # 计算 r 和 b
        nb_params = self.head_nb(feat)
        r = torch.exp(torch.clamp(nb_params[:, 0], min=-3, max=6))
        b = torch.exp(torch.clamp(nb_params[:, 1], min=-3, max=6))
        
        # 计算 pi，并压缩维度到 (BatchSize,)
        pi = torch.sigmoid(self.head_pi(feat)).squeeze(-1)
        
        return r, b, pi

class ZifNegativeBinomialNLLLoss2(nn.Module):
    def __init__(self, eps=1e-8, l2_lambda=1e-4, target_sum=1e4):
        super().__init__()
        self.eps = eps
        self.l2_lambda = l2_lambda
        self.target_sum = target_sum

    def forward(self, params_pred, x_obs, library_size):
        r, b, pi = params_pred
        
        # 1. 调整 b (bsize) 以适配库大小
        adj_b = torch.clamp(b * (library_size / self.target_sum), min=self.eps, max=1e4)

        # 2. 计算标准负二项分布的概率密度
        nb_dist = torch.distributions.NegativeBinomial(
            total_count=r, 
            logits=torch.log(adj_b)
        )
        log_nb_prob = nb_dist.log_prob(x_obs)
        prob_nb = torch.exp(log_nb_prob)

        # 3. 零膨胀混合逻辑
        # x_obs 为 0 的掩码
        is_zero = (x_obs < 1e-5).float()
        
        # 混合概率: P = pi (if x=0) + (1-pi) * P_nb
        # 数值稳定性：加上 eps 防止 log(0)
        prob_total = is_zero * pi + (1 - pi) * prob_nb
        nll_loss = -torch.log(prob_total + self.eps)

        # 4. 正则化 (只惩罚物理参数 r 和 b，不惩罚概率 pi)
        l2_loss = self.l2_lambda * (torch.mean(r**2) + torch.mean(b**2))
        
        total_loss = nll_loss.mean() + l2_loss
        return total_loss

# -------------------- sckModel 类 --------------------
class sckModel:
    def __init__(self, name: str, input_dim: int = 26, hidden_dim: int = 32, target_sum: float = 1e4,
                 l2_lambda: float = 1e-4):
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
        self.target_sum = target_sum
        self.loss_history = []  # 收集训练 Step 的平均损失
        self.model = None       # 存储 PyTorch 模型 (Predictor)
        self.loss_fn = None     # 存储 PyTorch 损失函数 (NLLLoss)
        
        """根据模型名称加载对应的预测器和损失函数。"""
        if self.name == "NB2":
            self.model = NegativeBinomialPredictor2(input_dim, hidden_dim)
            self.loss_fn = NegativeBinomialNLLLoss2(l2_lambda=self.l2_lambda, target_sum=self.target_sum)
        elif self.name == "ZNB2":
            self.model = ZifNegativeBinomialPredictor2(input_dim, hidden_dim)
            self.loss_fn = ZifNegativeBinomialNLLLoss2(l2_lambda=self.l2_lambda, target_sum=self.target_sum)
        elif self.name == "BP3":
            self.model = BetaPoissonPredictor3(input_dim, hidden_dim)
            self.loss_fn = BetaPoissonNLLLoss3(l2_lambda=self.l2_lambda, target_sum=self.target_sum)
        elif self.name == "ZBP3":
            self.model = ZifBetaPoissonPredictor3(input_dim, hidden_dim)
            self.loss_fn = ZifBetaPoissonNLLLoss3(l2_lambda=self.l2_lambda, target_sum=self.target_sum)
        else:
            raise ValueError(f"Unsupported model_name: {self.name}")

    def __repr__(self):
        return f"sckModel(name='{self.name}', l2_lambda={self.l2_lambda}, target_sum={self.target_sum}, model={self.model.__class__.__name__}, loss_fn={self.loss_fn.__class__.__name__})"
