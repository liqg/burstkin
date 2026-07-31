# -*- coding: utf-8 -*-
"""sckinet — Single-Cell Kinetic Inference Toolbox.

从单细胞 RNA-seq 数据的局部邻域表达分布推断转录爆发动力学参数。

核心流程:
    read_data → preprocess → train → predict → analyze

主要模块:
    data     数据读取与预处理 (Cell Ranger H5, mtx)
    features  26维 KNN 邻域特征提取 (Numba 加速)
    models    Beta-Poisson 爆发模型 (神经网络预测器 + 损失函数)
    train    训练流程 (分层采样 + 梯度累积 + 早停)
    predict  并行推理 (Joblib + Numba)
    moments  矩估计方法 (局部/全局, NB/BP)
    simulate 从爆发参数模拟 scRNA-seq 数据
    spatial  空间自相关分析 (Moran's I)
    debulk   伪 bulk 模拟与反卷积 (实验性)
    velocity 爆发速度推断与 scVelo 集成 (moments/stream/overlap)
"""

__version__ = "0.1.0"

from .utils import get_device, set_global_seed
from .data import read_cellranger_h5, read_cellranger_3files, preprocess_data, reclust
from .train import train
from .predict import predict
from .simulate import simulate_nb2, simulate_bp3
from .spatial import calculate_moran_i
from .velocity import compute_burst_velocity, velocity_coherence
