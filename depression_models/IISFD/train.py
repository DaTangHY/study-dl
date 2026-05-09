import argparse

import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from depression_models.IISFD.config import Config
from depression_models.IISFD.daic_dataset import DAICDataset, create_weighted_sampler
from depression_models.IISFD.model import IISFD_Model
from depression_models.IISFD.model import IISFD_AlignmentModule


class IIS_ContrastiveLoss(nn.Module):
    """
    实现论文 3.5.3 节所述的样本内与样本间对比学习逻辑
    """

    def __init__(self, temperature=0.07, k_prime=2):
        super(IIS_ContrastiveLoss, self).__init__()
        self.tau = temperature
        self.k_prime = k_prime

    def forward(self, commons, specifics, labels, sim_matrix):
        batch_size = labels.size(0)
        ca, cv, ct = commons
        sa, sv, st = specifics

        loss_intra = 0
        loss_inter = 0

        # 为了遍历方便
        c_list = [ca, cv, ct]
        s_list = [sa, sv, st]

        for i in range(batch_size):
            # --- 样本内对比 (Intra-sample) ---
            # 正对：(Ci, Cj) 同一样本不同模态的公共特征
            # 负对：(Ci, Si) 同一样本相同模态的特定特征
            curr_intra = 0
            for m in range(3):  # 模态 m
                for n in range(3):  # 模态 n
                    if m == n: continue
                    # 计算余弦相似度
                    pos_sim = torch.cosine_similarity(c_list[m][i:i + 1], c_list[n][i:i + 1]) / self.tau
                    neg_sim = torch.cosine_similarity(c_list[m][i:i + 1], s_list[m][i:i + 1]) / self.tau

                    # InfoNCE 形式
                    curr_intra += -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim)))
            loss_intra += curr_intra / 6.0  # 6个模态对组合

            # --- 样本间对比 (Inter-sample, 含硬负采样) ---
            # 找到同类别中相似度最高的样本 (Nebor)
            same_mask = (labels == labels[i]).float()
            same_mask[i] = 0  # 排除自身

            if same_mask.sum() > 0:
                # 正样本相似度 (同类最像的)
                pos_inter_idx = torch.argmax(sim_matrix[i] * same_mask)
                pos_sim_inter = sim_matrix[i, pos_inter_idx] / self.tau

                # 找到不同类别中相似度最高的样本 (Hard Negative / Other)
                diff_mask = (labels != labels[i]).float()
                if diff_mask.sum() >= self.k_prime:
                    # 【关键位置】：设置 K' 为 2，提取相似度最高的 2 个硬负样本
                    neg_values, neg_indices = torch.topk(sim_matrix[i] * diff_mask, k=self.k_prime)
                    # 计算这 K' 个硬负样本的指数和，用于 InfoNCE 分母
                    neg_sim_inter_sum = torch.exp(neg_values / self.tau).sum()
                    # 计算该样本的样本间对比损失 (Eq. 12)
                    loss_inter += -torch.log(torch.exp(pos_sim_inter) / (torch.exp(pos_sim_inter) + neg_sim_inter_sum))

        return (loss_intra + loss_inter) / batch_size


def calculate_all_losses(logits, recons, feats, inputs_H, labels, config):
    """
    实现论文 3.6 节定义的总损失函数 L = L_mulpre + alpha * L_unirec + beta * L_cl

    参数:
    - logits: 模型分类输出 [B, 2]
    - recons: 重构后的特征 (Ua, Uv, Ut)，每个 [B, L, d]
    - feats: 分解后的特征 (Ca, Cv, Ct, Sa, Sv, St)，每个 [B, L, d]
    - inputs_H: 对齐后的原始特征 (Ha, Hv, Ht)，每个 [B, L, d]
    - labels: 真实标签 [B]
    - config: 包含 alpha, beta, temperature 等超参数的字典
    """

    alpha = config.get('alpha', 0.5)
    beta = config.get('beta', 0.1)
    tau = config.get('temperature', 0.07)

    # --- 1. 多模态预测损失 L_mulpre (Eq. 11) ---
    # 论文使用标准的交叉熵损失进行分类
    l_mulpre = F.cross_entropy(logits, labels)

    # --- 2. 单模态重构损失 L_unirec (Eq. 10) ---
    # 强制分解后的 Common 和 Specific 特征能够还原原始对齐特征 Hm
    ua, uv, ut = recons
    ha, hv, ht = inputs_H
    l_unirec = (F.mse_loss(ua, ha) + F.mse_loss(uv, hv) + F.mse_loss(ut, ht)) / 3.0

    # --- 3. 对比学习损失 L_cl (Eq. 12) ---
    # 首先准备用于对比的向量表示 (对时序 L 取平均值)
    ca, cv, ct, sa, sv, st = [torch.mean(f, dim=1) for f in feats]

    # 计算样本间相似度矩阵 sim_matrix (用于硬负采样)
    # 按照 Eq. 15，拼接 6 个分量得到 U_temp
    u_temp = torch.cat([ca, cv, ct, sa, sv, st], dim=-1)  # [B, 6*d]
    u_temp_norm = F.normalize(u_temp, p=2, dim=1)
    sim_matrix = torch.mm(u_temp_norm, u_temp_norm.t())  # [B, B]

    # 调用核心对比逻辑
    cl_loss_fn = IIS_ContrastiveLoss(temperature=tau, k_prime=config['k_prime'])
    l_cl = cl_loss_fn((ca, cv, ct), (sa, sv, st), labels, sim_matrix)

    # --- 4. 总损失叠加 (Eq. 9) ---
    total_loss = l_mulpre + alpha * l_unirec + beta * l_cl

    return total_loss


def main(config):

    # --- 2. 数据准备 ---
    # 实例化 Dataset
    dataset = DAICDataset(config["max_L"])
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

    # --- 3. 模型初始化 ---
    # 3.3 节的特征提取与对齐模块 (包含前文定义的 768, 88, 272 维度映射)
    aligner = IISFD_AlignmentModule(d=config['d_model'], max_L=config['max_L']).to(config['device'])

    # 3.4-3.6 节的核心 IISFD 模型
    model = IISFD_Model(d=config['d_model']).to(config['device'])

    # 将两个模块的参数放入一个优化器
    optimizer = optim.Adam(
        list(aligner.parameters()) + list(model.parameters()),
        lr=config['lr'],
        weight_decay=1e-5
    )

    # --- 4. 训练循环 ---
    print("Start Training IISFD...")
    best_acc = 0
    for epoch in range(config['epochs']):
        # 这里需要稍微修改 train_iisfd 的调用方式，因为我们把对齐和核心模型分开了
        train_acc, train_loss = run_epoch(aligner, model, train_loader, optimizer, config, is_train=True)

        # 验证阶段
        val_loss, val_acc = run_epoch(aligner, model, val_loader, None, config, is_train=False)

        print(f"Epoch {epoch + 1}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_iisfd_model.pth')

    # ===================== 测试集评估（极简版） =====================
    # 加载最佳模型
    model.load_state_dict(torch.load('best_iisfd_model.pth'))
    aligner.eval()
    model.eval()

    preds_list = []
    labels_list = []

    with torch.no_grad():
        for batch in test_loader:
            audio, visual, text, labels = batch
            text = text.to(config['device'])
            audio = audio.to(config['device'])
            visual = visual.to(config['device'])
            labels = labels.to(config['device'])

            ht, ha, hv = aligner(text, audio, visual)
            logits, _, _ = model(ht, ha, hv)
            pred = torch.argmax(logits, dim=1)

            preds_list.append(pred.cpu())
            labels_list.append(labels.cpu())

    # 计算指标
    y_pred = torch.cat(preds_list).numpy()
    y_true = torch.cat(labels_list).numpy()

    print("\n===== 测试结果 =====")
    print(f"测试准确率: {accuracy_score(y_true, y_pred):.4f}")
    print("混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


def run_epoch(aligner, model, loader, optimizer, config, is_train=True):
    """
    对 train_iisfd 的进一步封装，支持训练和验证
    """
    if is_train:
        model.train()
        aligner.train()
    else:
        model.eval()
        aligner.eval()

    total_loss = 0
    correct = 0
    total_samples = 0

    device = config['device']

    preds_list = []
    labels_list = []
    # 核心训练逻辑 (对应你之前问的 train_iisfd)
    for batch in loader:
        xa_raw, xv_raw, xt_raw, labels = [b.to(device) for b in batch]

        # 1. 映射到统一维度 Hm
        ht, ha, hv = aligner(xt_raw, xa_raw, xv_raw)

        # 2. 进入核心模型 (特征分解、融合、预测)
        if is_train:
            # 这里的逻辑与之前给出的 train_iisfd 内部一致
            logits, recons, feats = model(ha, hv, ht)

            # 计算三种 Loss 并反向传播 (代码见前一次回答)
            loss = calculate_all_losses(logits, recons, feats, (ha, hv, ht), labels, config)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pred = torch.argmax(logits, dim=1)
            preds_list.append(pred.cpu())
            labels_list.append(labels.cpu())
        else:
            with torch.no_grad():
                logits, _, _ = model(ha, hv, ht)
                # 计算准确率
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total_samples += labels.size(0)

    if is_train:
        # 计算指标
        y_pred = torch.cat(preds_list).numpy()
        y_true = torch.cat(labels_list).numpy()
        return accuracy_score(y_true, y_pred), total_loss / len(loader)
    else:
        return 0, correct / total_samples  # 返回验证集的 Acc


def parse_args():
    config = Config()
    parser = argparse.ArgumentParser()

    # 从 Config 类中动态添加参数
    parser.add_argument('--d-model', type=int, default=config.d_model, help='统一投影后的维度')
    parser.add_argument('--max-L', type=int, default=config.max_L, help='统一时序步长')
    parser.add_argument('--batch-size', type=int, default=config.batch_size, help='Batch Size')
    parser.add_argument('--lr', type=float, default=config.lr, help='学习率')
    parser.add_argument('--epochs', type=int, default=config.epochs, help='训练轮数')
    parser.add_argument('--alpha', type=float, default=config.alpha, help='重构损失权重')
    parser.add_argument('--beta', type=float, default=config.beta, help='对比学习权重')
    parser.add_argument('--k-prime', type=int, default=config.k_prime, help='k_prime 参数')
    parser.add_argument('--temperature', type=float, default=config.temperature, help='对比学习温度参数')
    parser.add_argument('--device', type=str, default=config.device, help='训练设备')

    args = parser.parse_args()

    # 构建最终配置字典
    final_config = {
        'd_model': args.d_model,
        'max_L': args.max_L,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'epochs': args.epochs,
        'alpha': args.alpha,
        'beta': args.beta,
        'k_prime': args.k_prime,
        'temperature': args.temperature,
        'device': args.device
    }

    # 打印配置
    print("===== 当前训练配置 =====")
    for k, v in final_config.items():
        print(f"  {k}: {v}")

    return final_config


if __name__ == "__main__":
    parse_config = parse_args()
    main(parse_config)
