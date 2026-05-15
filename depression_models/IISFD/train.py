import argparse

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from torch import nn, optim
import torch.nn.functional as F

from depression_models.IISFD.config import Config
from depression_models.IISFD.daic_dataset import daic_dataloader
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
            # 1. 正对集合 P_intra: (Cm, Cn) m!=n [对应 Eq. 13]
            # 共有 (a,v), (a,t), (t,v) 三组对称对，代码遍历 6 次（含交换顺序）
            pos_sims = []
            for m in range(3):
                for n in range(3):
                    if m == n: continue
                    sim = torch.cosine_similarity(c_list[m][i:i + 1], c_list[n][i:i + 1]) / self.tau
                    pos_sims.append(torch.exp(sim))

            # 2. 负对集合 N_intra: (Cm, Sn) 任意 m, n [对应 Eq. 14]
            # 【重要修改】：根据原文 Eq. 14，此处应包含 3x3=9 种组合
            neg_sims_sum = 0
            for m in range(3):  # 公共特征模态
                for n in range(3):  # 特定特征模态
                    sim = torch.cosine_similarity(c_list[m][i:i + 1], s_list[n][i:i + 1]) / self.tau
                    neg_sims_sum += torch.exp(sim)

            # 3. 计算本样本的 Intra Loss [对应 Eq. 12]
            # 对 6 个正对分别计算 InfoNCE 损失并取均值
            for p_exp in pos_sims:
                curr_intra += -torch.log(p_exp / (p_exp + neg_sims_sum))
            loss_intra += curr_intra / 6.0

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


def calculate_all_losses(logits, recons, feats, inputs_H, labels, config, mode='multimodal'):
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

    # --- 1. 预测损失 L_mulpre (Eq. 11) ---
    # 论文使用标准的交叉熵损失进行分类
    # l_mulpre = F.cross_entropy(logits, labels)
    weights = torch.tensor([1.0, 1.5]).to(logits.device)
    l_mulpre = F.cross_entropy(logits, labels, weight=weights)

    # 单模态只进行类间对比
    if mode != 'multimodal':
        l_inter = torch.tensor(0.0).to(logits.device)

        if beta > 0:
            # 计算样本间的相似度矩阵 [Batch, Batch]
            feat_norm = F.normalize(feats, p=2, dim=1)
            sim_matrix = torch.mm(feat_norm, feat_norm.t())

            batch_size = labels.size(0)
            tau = config.get('temperature', 0.07)
            k_prime = config.get('k_prime', 2)

            for i in range(batch_size):
                # 找到同类样本 (Positive)
                same_mask = (labels == labels[i]).float()
                same_mask[i] = 0  # 排除自身

                if same_mask.sum() > 0:
                    # 样本间正对：取相似度最高的同类
                    pos_idx = torch.argmax(sim_matrix[i] * same_mask)
                    pos_sim = sim_matrix[i, pos_idx] / tau

                    # 样本间负对：取相似度最高的 k_prime 个异类 (Hard Negatives)
                    diff_mask = (labels != labels[i]).float()
                    if diff_mask.sum() >= k_prime:
                        neg_values, _ = torch.topk(sim_matrix[i] * diff_mask, k=k_prime)
                        neg_sim_sum = torch.exp(neg_values / tau).sum()

                        l_inter += -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + neg_sim_sum))

            l_inter = l_inter / batch_size

        return l_mulpre + beta * l_inter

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
    train_loader, val_loader, test_loader = daic_dataloader(config)
    # --- 3. 模型初始化 ---
    # 3.3 节的特征提取与对齐模块 (包含前文定义的 768, 88, 272 维度映射)
    aligner = IISFD_AlignmentModule(d=config['d_model'], max_L=config['max_L'], dropout=config['dropout']).to(config['device'])

    # 3.4-3.6 节的核心 IISFD 模型
    model = IISFD_Model(d=config['d_model'], dropout=config['dropout']).to(config['device'])

    # 将两个模块的参数放入一个优化器
    optimizer = optim.Adam(
        list(aligner.parameters()) + list(model.parameters()),
        lr=config['lr'],
        weight_decay=1e-5
    )

    # --- 4. 训练循环 ---
    print("Start Training IISFD...")
    best_macro_f1 = 0
    for epoch in range(config['epochs']):
        # 1. 训练阶段：接收 6 个返回值
        train_loss, train_acc, train_pre, train_f1, train_recall, train_macro_f1 = run_epoch(
            aligner, model, train_loader, optimizer, config, is_train=True
        )

        # 2. 验证阶段：接收 6 个返回值 (验证阶段 loss 通常为 0，除非你在 run_epoch 里也计算了 val_loss)
        val_loss, val_acc, val_pre, val_f1, val_recall, val_macro_f1 = run_epoch(
            aligner, model, val_loader, None, config, is_train=False
        )

        # 3. 打印日志 (包含更多维度，方便观察是否过拟合)
        print(f"Epoch {epoch + 1}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train Macro-F1: {train_macro_f1:.4f} | "
              f"Val Acc: {val_acc:.4f} | Val Macro-F1: {val_macro_f1:.4f} | Val Precision: {val_pre:.4f}")

        # 4. 保存最佳模型：以 Macro F1 为准
        # 注意：初始化时请确保 best_macro_f1 = 0.0
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            # 建议同时保存对齐器和模型，因为它们是成对生效的
            torch.save({
                'model_state_dict': model.state_dict(),
                'aligner_state_dict': aligner.state_dict(),
                'config': config,
                'macro_f1': val_macro_f1
            }, 'best_iisfd_model.pth')
            print(f"--- Best Model Saved (Macro-F1: {best_macro_f1:.4f}) ---")

    # ===================== 测试集评估（增强版） =====================
    # 加载最佳模型（适配之前保存的字典格式）
    checkpoint = torch.load('best_iisfd_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    aligner.load_state_dict(checkpoint['aligner_state_dict'])

    aligner.eval()
    model.eval()

    preds_list = []
    labels_list = []

    with torch.no_grad():
        for batch in test_loader:
            # 保持与 run_epoch 一致的解包顺序
            xa_raw, xv_raw, xt_raw, labels, _ = [b.to(config['device']) for b in batch]

            # 1. 映射
            ht, ha, hv = aligner(xt_raw, xa_raw, xv_raw)

            # 2. 预测
            logits, _, _ = model(ha, hv, ht)
            pred = torch.argmax(logits, dim=1)

            preds_list.append(pred.cpu())
            labels_list.append(labels.cpu())

    # 合并结果
    y_pred = torch.cat(preds_list).numpy()
    y_true = torch.cat(labels_list).numpy()

    # 计算所有指标
    test_acc = accuracy_score(y_true, y_pred)
    test_pre = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    test_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    test_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    test_macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print("\n===== 测试结果 =====")
    print(f"准确率 (Acc): {test_acc:.4f}")
    print(f"精确率 (Pre): {test_pre:.4f}")
    print(f"召回率 (Recall): {test_recall:.4f}")
    print(f"F1 Score: {test_f1:.4f}")
    print(f"Macro F1: {test_macro_f1:.4f}")

    print("\n混淆矩阵:")
    print(confusion_matrix(y_true, y_pred))


def run_epoch(aligner, model, loader, optimizer, config, is_train=True):
    """
    对 train_iisfd 的进一步封装，支持训练和验证，并返回多维度指标
    """
    if is_train:
        model.train()
        aligner.train()
    else:
        model.eval()
        aligner.eval()

    total_loss = 0
    device = config['device']

    all_preds = []
    all_labels = []

    for batch in loader:
        xa_raw, xv_raw, xt_raw, labels, _ = [b.to(device) for b in batch]

        # 1. 映射到统一维度 Hm
        # 验证模式下通常也需要关闭梯度计算以节省显存
        with torch.set_grad_enabled(is_train):
            ht, ha, hv = aligner(xt_raw, xa_raw, xv_raw)

            # 2. 进入核心模型
            logits, recons, feats = model(ha, hv, ht, missing_modal=config['missing_modal'], mode=config['mode'])

            # 只有训练模式才计算 loss 和更新梯度
            if is_train:
                loss = calculate_all_losses(logits, recons, feats, (ha, hv, ht), labels, config, mode=config['mode'])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # 统一收集预测结果和真实标签
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    # 合并所有 batch 的结果
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()

    # 计算各项指标
    metrics = {
        "loss": total_loss / len(loader) if is_train else 0.0,
        "acc": accuracy_score(y_true, y_pred),
        "pre": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1": f1_score(y_true, y_pred, average='weighted', zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average='macro', zero_division=0)
    }

    return metrics["loss"], metrics["acc"], metrics["pre"], metrics["f1"], metrics["recall"], metrics["macro_f1"]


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
    parser.add_argument('--dropout', type=str, default=config.dropout, help='dropout')
    parser.add_argument('--missing-modal', type=str, default=config.missing_modal,
                        choices=['text', 'audio', 'visual'], help='消融实验：移除的模态'),
    parser.add_argument('--mode', type=str, default=config.mode, help='单模态')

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
        'device': args.device,
        'dropout': args.dropout,
        'missing_modal': args.missing_modal,
        'mode': args.mode,
    }

    # 打印配置
    print("===== 当前训练配置 =====")
    for k, v in final_config.items():
        print(f"  {k}: {v}")

    return final_config


if __name__ == "__main__":
    parse_config = parse_args()
    main(parse_config)
