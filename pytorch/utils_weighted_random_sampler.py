import torch
from torch.utils.data import WeightedRandomSampler, DataLoader, TensorDataset

# 测试bincount函数功能
input = torch.tensor([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
counts = torch.bincount(input)
print(counts)  # 输出:tensor([8, 2])




X_train_tensor = torch.tensor([[1.0, 2.0], [1.0, 2.0],[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]])
y_train_tensor = torch.tensor([0.0, 1.0, 0.0, 0, 1, 0])
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

# WeightedRandomSampler需要LongTensor类型的标签
y_train_long = y_train_tensor.long()
class_counts = torch.bincount(y_train_long)
print(f"训练集类别计数: 负类={class_counts[0].item()}, 正类={class_counts[1].item()}")

# 计算每个类别的权重（样本少的类别权重高）
class_weights = 1.0 / class_counts.float()
print(f"类别权重: 负类={class_weights[0]:.4f}, 正类={class_weights[1]:.4f}")

# 为每个样本分配权重
sample_weights = class_weights[y_train_long]

sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),  # 采样的总样本数
        replacement=True  # 必须有放回，否则少数类样本不够
    )

# 5. 创建DataLoader（小批量训练）
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    sampler=sampler,  # 使用采样器
    # shuffle=False,   # 重要：sampler和shuffle不能同时True
    num_workers=0,     # 根据你的系统调整
    pin_memory=True if torch.cuda.is_available() else False
)

for batch in train_loader:
    print(batch)
