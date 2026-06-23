import torch
import torch.nn.functional as F
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import GCNConv
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# ==========================================
# 1. 数据加载
# ==========================================
dataset = KarateClub()
data = dataset[0]


# ==========================================
# 2. 构建 GNN 模型
# ==========================================
class GCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


model = GCN(input_dim=dataset.num_features, hidden_dim=16, output_dim=dataset.num_classes)


# ==========================================
# 3. 可视化函数
# ==========================================
def visualize_embedding(h, color, epoch):
    h_2d = TSNE(n_components=2, random_state=42).fit_transform(h.detach().cpu().numpy())
    plt.figure(figsize=(7, 7))
    plt.xticks([])
    plt.yticks([])
    plt.scatter(h_2d[:, 0], h_2d[:, 1], s=140, c=color, cmap="Set2")
    plt.title(f'Epoch {epoch} - Node Embeddings')
    plt.show()


# ==========================================
# 4. 模型训练与准确率评估 (已改造)
# ==========================================
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()

print("开始训练...")
print(f"{'Epoch':<6} | {'Loss':<8} | {'Train Acc':<10} | {'All Nodes Acc':<12}")
print("-" * 50)

for epoch in range(1, 151):
    model.train()
    optimizer.zero_grad()

    # 前向传播
    out = model(data.x, data.edge_index)

    # 计算训练集损失 (只针对 train_mask 为 True 的核心节点)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])

    loss.backward()
    optimizer.step()

    # --- 准确率计算逻辑 ---
    # 1. 找到模型预测概率最大的那个类别作为预测结果
    # out 形状是 [34, 4]，argmax 后变成 [34]，表示每个节点预测的类别 (0, 1, 2 或 3)
    pred = out.argmax(dim=-1)

    # 2. 将预测结果与真实标签对比，得到一个布尔矩阵 (正确的为 True，错误的为 False)
    correct = (pred == data.y)

    # 3. 计算【训练集】的准确率 (只统计那 4 个已知标签的核心节点)
    train_correct = correct[data.train_mask].sum().item()  # 猜对的个数
    train_total = data.train_mask.sum().item()  # 训练集总个数
    train_acc = train_correct / train_total

    # 4. 计算【全图节点】的准确率 (包含那 30 个原本没有标签、靠 GNN "猜"出来的节点)
    all_correct = correct.sum().item()
    all_total = data.num_nodes
    all_acc = all_correct / all_total
    # ----------------------

    # 每隔 30 个 epoch 打印一次数据并展示可视化
    if epoch % 30 == 0 or epoch == 1:
        print(f"{epoch:03d}   | {loss.item():.4f} | {train_acc:.4f}     | {all_acc:.4f}")
        visualize_embedding(out, color=data.y, epoch=epoch)