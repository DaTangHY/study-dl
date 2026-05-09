import torch


class Config:
    # 模型核心参数
    d_model = 64                      # 统一投影后的维度
    max_L = 85                        # 统一时序步长

    # 训练超参数
    batch_size = 32                   # Batch Size (对比学习建议不小于16)
    lr = 8e-6                         # 学习率
    epochs = 100                      # 训练轮数

    # 损失函数权重
    alpha = 0.1                       # 重构损失权重 (Eq. 10)
    beta = 0.1                        # 对比学习权重 (Eq. 12)

    # 对比学习参数
    k_prime = 2                       # k_prime 参数
    temperature = 0.07                # 对比学习温度参数 tau

    # 训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
