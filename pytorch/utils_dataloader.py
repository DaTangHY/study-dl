import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataset import T_co


class MyDataset(Dataset):
    """
    最基本的Dataset，所有特征均是数值
    核心是定义__getitem__函数返回一个样本数据
    """

    def __init__(self, data, target):
        self.data = data
        self.target = target

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.target[idx]


# 生成1000行，10个特征的数据
num_samples = 50
data = torch.randn(num_samples, 6)
# 生成num_samples个0/1的数字
target = torch.randint(0, 2, size=(num_samples,))

dataset = MyDataset(data, target)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

for batch_data, batch_target in dataloader:
    print(batch_data, "=====>", batch_target)


class MultiModalDataset(Dataset):
    """
    多模态数据集
    """

    def __init__(self, ):
        self.len = 50
        pass

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        # 如果使用变长的tensor会报错RuntimeError: stack expects each tensor to be equal size
        # max_len = torch.randint(2, 5, size=(1,)).item()
        max_len = 2
        return {
            'audio': torch.randn((1, max_len)),
            'text': f'the {idx}th text',
            'label': torch.randint(0, 2, size=(1,))
        }


dataset1 = MultiModalDataset()
dataloader1 = DataLoader(dataset1, batch_size=4, shuffle=True)

for batch in dataloader1:
    print(batch)
