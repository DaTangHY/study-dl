import os
from glob import glob

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class DepressionTransformerAggregator(nn.Module):
    def __init__(self, input_dim=768, d_model=768, nhead=8, num_layers=3):
        super().__init__()
        # 1. 线性投影（即使维度已经是768，建议保留以增强映射能力）
        self.projector = nn.Linear(input_dim, d_model)

        # 2. 位置编码（Positional Encoding）
        # 既然 N=85 较小，可以使用可学习的参数
        self.pos_emb = nn.Parameter(torch.randn(1, 85, d_model))

        # 3. Transformer Encoder 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x, real_lengths):
        """
        x: (Batch, 85, input_dim) -> 被试特征矩阵
        real_lengths: (Batch,) -> 每个被试真实的片段数 k_i
        """
        batch_size, max_len, _ = x.shape

        # --- A. 创建 Padding Mask ---
        # mask shape: (Batch, 85)
        # mask 为 True 的地方会被 Transformer 忽略
        mask = torch.arange(max_len).to(x.device).expand(batch_size, max_len)
        mask = mask >= real_lengths.unsqueeze(1)  # 比真实长度大的索引设为 True

        # --- B. 特征投影与位置编码 ---
        x = self.projector(x)
        x = x + self.pos_emb  # 加上位置信息，让模型知道对话的先后顺序

        # --- C. Transformer 编码 ---
        # 传入 src_key_padding_mask
        encoded_feat = self.transformer(x, src_key_padding_mask=mask)

        # --- D. 聚合有效特征 (池化) ---
        # 我们不能直接取全量的均值，因为 padding 位的 0 会拉低均值
        # 我们需要根据 mask 过滤掉无效位后再求平均

        # 将 mask 反转 (True 变为 1, False 变为 0)
        valid_mask = (~mask).unsqueeze(-1).float()  # (Batch, 85, 1)

        # 仅对有效位求和
        sum_feat = torch.sum(encoded_feat * valid_mask, dim=1)  # (Batch, 768)

        # 除以真实长度得到平均特征
        final_subject_feat = sum_feat / real_lengths.unsqueeze(1).float()

        return final_subject_feat


class DepressionDataset(Dataset):
    def __init__(self, npy_dir, max_len=85):
        """
        npy_dir: 存放所有 .npy 文件的文件夹路径
        max_len: 预设的最大序列长度
        """
        self.npy_files = [os.path.join(npy_dir, f) for f in os.listdir(npy_dir) if f.endswith('.npy')]
        self.max_len = max_len

    def __len__(self):
        return len(self.npy_files)

    def __getitem__(self, idx):
        # 1. 加载单个样本特征 (n_i, 768)
        feature = np.load(self.npy_files[idx])
        feature = torch.from_numpy(feature).float()

        # 2. 记录真实长度 n_i (如果超过 max_len 则截断)
        real_len = min(feature.shape[0], self.max_len)

        # 3. 进行 Padding 或 截断
        # 创建全 0 的固定大小张量 (85, 768)
        padded_feature = torch.zeros((self.max_len, feature.shape[1]))

        if feature.shape[0] > self.max_len:
            # 如果实际长度超过 85，截断
            padded_feature = feature[:self.max_len, :]
        else:
            # 如果实际长度不足 85，填充
            padded_feature[:feature.shape[0], :] = feature

        # 4. 获取标签（假设文件名包含标签，或你有专门的映射表）
        # 这里假设文件名类似 "id_label.npy"，如 "001_1.npy" 表示抑郁症患者
        label = int(os.path.basename(self.npy_files[idx]).split('_')[-1].split('.')[0])

        return padded_feature, torch.tensor(real_len), torch.tensor(label)

def agg():
    # 处理文本
    text = sorted(glob("data/extraction/text/*"))
    # 填充为100*size的特征