import torch
from torch.nn import L1Loss, MSELoss, CrossEntropyLoss

inputs = torch.tensor([1, 2, 3], dtype=torch.float32)
targets = torch.tensor([1, 2, 5], dtype=torch.float32)

print(inputs.size())
inputs = torch.reshape(inputs, (1, 1, 1, 3))  # 批量大小、通道数、高度、宽度
targets = torch.reshape(targets, (1, 1, 1, 3))

loss = L1Loss()
result = loss(inputs, targets)
print(result)

loss = MSELoss()
result = loss(inputs, targets)
print(result)

loss = CrossEntropyLoss()
x = torch.tensor([0.1, 0.2, 0.3])
y = torch.tensor([1])
x = torch.reshape(x, (1, 3))
result = loss(x, y)
print(result)

softmax = torch.softmax(torch.tensor([0, 0, 10], dtype=torch.float32), dim=0)
print(softmax)

