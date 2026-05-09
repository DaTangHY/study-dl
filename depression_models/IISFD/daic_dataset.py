from glob import glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler, Dataset, random_split, DataLoader
from tqdm import tqdm


def feature_padding(dir_pattern, max_len, dim=768):
    file_list = sorted(glob(dir_pattern), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    batch = []
    for file in tqdm(file_list):
        # 1. 读取 (L, dim)
        mat = np.load(file)

        # 2. 填充/截断到 (100, dim)
        L = mat.shape[0]
        if L > max_len:
            mat = mat[:max_len]  # 截断
        else:
            pad = np.zeros((max_len - L, dim))
            mat = np.concatenate([mat, pad], axis=0)  # 填充0

        batch.append(mat)

    return np.stack(batch)


def get_labels(dir_pattern):
    # 从labels中加载出标签
    df = pd.read_csv("data/labels.csv")
    label_map = dict(zip(df["Participant_ID"], df["PHQ8_Binary"]))

    file_list = sorted(glob(dir_pattern), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    labels = []
    for file in tqdm(file_list):
        id = file.split("/")[-1].split("_")[0]
        labels.append(label_map[int(id)])
    return np.array(labels)


def get_features(max_len=85):
    audio_features = feature_padding("data/extraction/audio/*", max_len, dim=88)
    visual_features = feature_padding("data/extraction/visual/*", max_len, dim=272)
    text_feature = feature_padding("data/extraction/text/*", max_len, dim=768)
    labels = get_labels("data/extraction/audio/*")

    data_list = []
    for i in range(len(audio_features)):
        data_list.append({
            "audio": audio_features[i],  # [85, 88]
            "visual": visual_features[i],  # [85, 272]
            "text": text_feature[i],  # [85, 768]
            "label": labels[i]  # 标量
        })

    return data_list  # 返回 list[dict]，完美适配 Dataset


class DAICDataset(Dataset):
    def __init__(self, max_len, split='train'):
        # 每个样本包含: 'audio', 'visual', 'text_ids', 'label'
        self.data = get_features(max_len)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = self.data[index]

        # 转换为 Tensor
        # 文本通常是 BERT Tokenizer 处理后的 input_ids
        audio = torch.FloatTensor(sample['audio'])  # [Seq_a, 88]
        visual = torch.FloatTensor(sample['visual'])  # [Seq_v, 272]
        text = torch.FloatTensor(sample['text'])  # [Seq_t] (BERT Input IDs)
        label = torch.LongTensor([sample['label']]).squeeze()

        return audio, visual, text, label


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

    # 为每个样本分配对应类别的权重
    sample_weights = class_weights[labels_long]

    # 创建采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),  # 通常设为训练集大小
        replacement=True  # 必须有放回采样
    )

    return sampler


def get_dataloader(config):
    # --- 2. 数据准备 ---
    # 实例化 Dataset
    dataset = DAICDataset(config['max_L'])
    total_len = len(dataset)
    train_len = int(0.7 * total_len)
    val_len = int(0.1 * total_len)
    test_len = total_len - train_len - val_len

    torch.manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len]
    )
    print(f"训练集: {len(train_dataset)} | 验证集: {len(val_dataset)} | 测试集: {len(test_dataset)}")

    train_labels = torch.tensor([data[-1] for data in train_dataset])
    sampler = create_weighted_sampler(train_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config['batch_size'], shuffle=False,
    )

    return train_loader, val_loader, test_loader
