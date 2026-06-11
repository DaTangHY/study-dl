"""
采用丁乙师兄处理后的数据
"""
from glob import glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler, Dataset, random_split, DataLoader
from tqdm import tqdm
# 导入标准化工具
from sklearn.preprocessing import StandardScaler


def get_labels(labels_path, dir_pattern):
    # 从labels中加载出标签
    df = pd.read_csv(labels_path)
    label_map = dict(zip(df["sample_id"], df["label_binary"]))

    file_list = sorted(glob(dir_pattern), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    labels = []
    for file in tqdm(file_list):
        id = file.split("/")[-1].split("_")[0]
        labels.append(label_map[int(id)])
    return np.array(labels)


def get_features(labels_path, dir_pattern, max_len=16, dim=768):
    file_list = sorted(glob(dir_pattern), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    labels = get_labels(labels_path, dir_pattern)
    batch = []
    lens = []
    for file in tqdm(file_list):
        # 1. 读取 (L, dim)
        mat = np.load(file)
        L = mat.shape[0]
        if L > max_len:
            mat = mat[:max_len]  # 截断
            lens.append(max_len)
        else:
            pad = np.zeros((max_len - L, dim), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=0)  # 填充0
            lens.append(L)

        batch.append(mat)

    features = np.stack(batch)

    return features, labels


class DAICDataset(Dataset):
    def __init__(self, labels_path, dir_pattern):
        # 每个样本包含: 'audio', 'visual', 'text_ids', 'label'
        self.data, self.labels = get_features(labels_path, dir_pattern)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        return self.data[index], self.labels[index]


def create_weighted_sampler(labels):
    """
    为每个样本分配权重，让少数类样本有更高采样概率
    """
    # 计算每个类别的样本数
    # WeightedRandomSampler需要LongTensor类型的标签
    labels_long = labels.long()
    class_counts = torch.bincount(labels_long)

    # 计算每个类别的权重（类别样本数越少，权重越大）
    class_weights = 1.0 / class_counts.float()
    # class_weights[0] = class_weights[0] + 0.005

    # 为每个样本分配对应类别的权重
    sample_weights = class_weights[labels_long]

    # 创建采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),  # 通常设为训练集大小
        replacement=True  # 必须有放回采样
    )

    return sampler


def mean_agg_collate_fn(batch):
    """
    采用均值方式聚合特征
    """
    unpacked = zip(*batch)

    res = []
    for i, samples in enumerate(unpacked):
        data = torch.stack(samples, dim=0)

        # 2. 聚合逻辑：前三个特征 (index 0, 1, 2) 在 dim=1 (85那个维度) 求平均
        if i < 3:
            data = data.mean(dim=1)

        res.append(data)

    return res  # 返回 [8*88, 8*272, 8*768, 8]


def daicwoz_d_dataloader(config, is_mean_agg=False):
    # --- 2. 数据准备 ---
    # 实例化 Dataset
    dataset = DAICDataset("/usr/data/shidh/daicwoz_d/daicwoz_d.csv", "/usr/data/shidh/daicwoz_d/text/*")
    total_len = len(dataset)
    train_len = int(0.6 * total_len)
    val_len = int(0.2 * total_len)
    test_len = total_len - train_len - val_len

    torch.manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len]
    )
    print(f"训练集: {len(train_dataset)} | 验证集: {len(val_dataset)} | 测试集: {len(test_dataset)}")

    train_labels = torch.tensor([data[-1] for data in train_dataset])
    sampler = create_weighted_sampler(train_labels)

    # 设置collate_fn
    if is_mean_agg:
        collate_fn = mean_agg_collate_fn
    else:
        collate_fn = None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler,
        # shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    config = {
        'batch_size': 8,
        'device': 'cuda:1' if torch.cuda.is_available() else 'cpu'
    }
    train_loader, val_loader, test_loader = daicwoz_d_dataloader(config)
    count0, count1 = 0, 0
    for batch in train_loader:
        x, labels = [b for b in batch]
        print(x.shape, labels.numpy())
        count0 = count0 + (labels == 0).sum().item()
        count1 = count1 + (labels == 1).sum().item()
    print(count0, count1)
