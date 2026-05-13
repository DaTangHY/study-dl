import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
from torch.nn.utils.rnn import pack_padded_sequence

from dataset.daicwoz_d_dataset import daicwoz_d_dataloader
from depression_models.IISFD.daic_dataset import daic_dataloader
from dataset.aloha_dataset import aloha_dataloader


class BiLSTMUnimodal(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.5):
        """
        input_dim: 对应模态的原始维度 (如文本768, 音频88, 或视觉272)
        hidden_dim: LSTM 的隐藏层维度
        dropout: 丢弃率
        """
        super(BiLSTMUnimodal, self).__init__()

        # 定义双向 LSTM
        # batch_first=True 保证输入形状为 (batch, seq_len, feat_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # 这里的维度是 hidden_dim * 2，因为是双向的 (正向末状态 + 反向末状态)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 2)

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)

        # LSTM 返回: output, (h_n, c_n)
        # h_n 形状: (num_layers * num_directions, batch, hidden_dim)
        _, (h, _) = self.lstm(x)

        # 提取最后一层双向的隐藏状态
        # h[0]: 正向最后状态 (Last hidden state of the forward RNN)
        # h[1]: 反向最后状态 (Last hidden state of the backward RNN)
        # 拼接后维度变为 [batch, hidden_dim * 2]
        feat = torch.cat([h[0], h[1]], dim=1)

        feat = self.dropout(feat)
        logits = self.classifier(feat)

        return logits


class BiLSTMMultimodalFusion(nn.Module):
    def __init__(self, t_dim=768, a_dim=88, v_dim=272, hidden_dim=128, dropout=0.5):
        """
        t_dim, a_dim, v_dim: 分别对应文本、音频、视觉的原始维度
        hidden_dim: 每个 LSTM 的隐藏层维度
        """
        super(BiLSTMMultimodalFusion, self).__init__()

        # 1. 定义三个模态各自的 BiLSTM 提取器
        self.lstm_t = nn.LSTM(t_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.lstm_a = nn.LSTM(a_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.lstm_v = nn.LSTM(v_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)

        # 2. 融合后的全连接层
        # 每个 BiLSTM 输出 2 * hidden_dim，三个模态拼接后为 6 * hidden_dim
        combined_dim = hidden_dim * 2 * 3

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

    def _get_lstm_feat(self, lstm, x, lengths):
        # 1. 打包序列
        packed_x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)

        # 2. 传入 LSTM
        # 对于 PackedSequence，LSTM 的输出 h 会自动对应到每个样本的最后一个非 padding 位置
        _, (h, _) = lstm(packed_x)

        # 3. 提取最后一层的正向和反向隐藏状态
        # h 形状: (num_layers * 2, batch, hidden_dim)
        # h[-2] 是最后一层的正向，h[-1] 是最后一层的反向
        feat = torch.cat([h[-2], h[-1]], dim=1)  # [batch, hidden_dim * 2]
        return feat

    def forward(self, x_t, x_a, x_v, lengths):
        # 分别处理三个模态
        feat_t = self._get_lstm_feat(self.lstm_t, x_t, lengths)
        feat_a = self._get_lstm_feat(self.lstm_a, x_a, lengths)
        feat_v = self._get_lstm_feat(self.lstm_v, x_v, lengths)

        # 横向拼接融合
        fused_feat = torch.cat([feat_t, feat_a, feat_v], dim=1)

        # 分类
        fused_feat = self.dropout(fused_feat)
        logits = self.classifier(fused_feat)

        return logits


def compute_metrics(all_labels, all_preds):
    """通用指标计算函数"""
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return acc, prec, recall, f1


def evaluation(model, loader, device, criterion):
    """在给定数据集上运行推理并计算指标"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            x_a, x_v, x_t, labels, lens = [b.to(device) for b in batch]
            logits = model(x_t, x_a, x_v, lens)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    # 使用 classification_report 获取输出字典
    # 假设 0 为非抑郁，1 为抑郁
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, report, cm


def train_baseline(model, train_loader, val_loader, test_loader, config):
    device = torch.device(config['device'])
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0

    # 打印表头
    header = f"{'Epoch':^5} | {'Set':^5} | {'Loss':^8} | {'Acc':^6} | {'Prec':^6} | {'Rec':^6} | {'F1':^6}"
    print(header)
    print("-" * len(header))

    for epoch in range(config['epochs']):
        # --- 训练阶段 ---
        model.train()
        train_preds = []
        train_labels = []
        train_loss_sum = 0

        for batch in train_loader:
            x_a, x_v, x_t, labels, lens = [b.to(device) for b in batch]

            optimizer.zero_grad()
            logits = model(x_t, x_a, x_v, lens)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            # 收集训练指标
            train_loss_sum += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.detach().cpu().numpy())
            train_labels.extend(labels.detach().cpu().numpy())

        # 计算本轮训练集指标
        t_loss = train_loss_sum / len(train_loader)
        t_acc, t_prec, t_rec, t_f1 = compute_metrics(train_labels, train_preds)

        # --- 验证阶段 ---
        avg_loss, acc, report, cm = evaluation(model, val_loader, device, criterion)

        # 提取yiyulei正类(1)和负类(0)的指标
        # 注意：classification_report 字典的键通常是字符串形式的类别标签
        p_report = report['1']
        n_report = report['0']

        # 打印当前 Epoch 结果
        # 第一行：打印训练集整体情况（假设 t_xxx 变量已在之前定义）
        print(
            f"{epoch + 1:^5} | {'Train':^5} | {t_loss:^8.4f} | {t_acc:^6.3f} | {t_prec:^6.3f} | {t_rec:^6.3f} | {t_f1:^6.3f}")

        # 第二行：打印验证集 负类 (Negative) 情况
        print(
            f"{'':^5} | {'Val_N':^5} | {avg_loss:^8.4f} | {acc:^6.3f} | {n_report['precision']:^6.3f} | {n_report['recall']:^6.3f} | {n_report['f1-score']:^6.3f}")

        # 第三行：打印验证集 正类 (Positive) 情况
        print(
            f"{'':^5} | {'Val_P':^5} | {'':^8} | {'':^6} | {p_report['precision']:^6.3f} | {p_report['recall']:^6.3f} | {p_report['f1-score']:^6.3f}")

        print("-" * len(header))

        # 基于验证集 F1 保存最优模型
        if n_report['f1-score'] > best_val_f1:
            best_val_f1 = n_report['f1-score']
            torch.save(model.state_dict(), 'best_baseline_model.pth')

    # --- 最终测试 ---
    print("\n" + "=" * 20 + " Final Test Performance " + "=" * 20)
    model.load_state_dict(torch.load('best_baseline_model.pth'))
    avg_loss, acc, report, cm = evaluation(model, test_loader, device, criterion)

    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Overall Accuracy: {acc:.4f}")
    print("-" * 30)

    # 打印负类指标 (类别 "0")
    print(f"[Negative Class]")
    print(f"Precision: {report['0']['precision']:.4f}")
    print(f"Recall:    {report['0']['recall']:.4f}")
    print(f"F1-Score:  {report['0']['f1-score']:.4f}")

    print("-" * 30)

    # 打印正类指标 (类别 "1")
    print(f"[Positive Class]")
    print(f"Precision: {report['1']['precision']:.4f}")
    print(f"Recall:    {report['1']['recall']:.4f}")
    print(f"F1-Score:  {report['1']['f1-score']:.4f}")

    # 或者使用更直观的矩阵格式打印
    print("\nMatrix Format:")
    print(cm)


# --- 调用示例 ---
config = {
    'max_L': 85,
    'lr': 1e-4,
    'epochs': 50,  # 100 轮
    'batch_size': 8,
    'device': 'cuda:1' if torch.cuda.is_available() else 'cpu'
}

# 实例化模型 (根据你之前的维度设定)
baseline_model = BiLSTMMultimodalFusion(t_dim=768, a_dim=88, v_dim=272, hidden_dim=16, dropout=0.7)
# baseline_model = BiLSTMUnimodal(input_dim=768, hidden_dim=16, dropout=0.7)

# 开始训练
train_loader, val_loader, test_loader = daic_dataloader(config, is_mean_agg=False)
train_baseline(baseline_model, train_loader, val_loader, test_loader, config)
