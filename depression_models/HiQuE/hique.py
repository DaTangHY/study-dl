import os
import argparse
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, recall_score, precision_score, f1_score
import seaborn as sns

sys.path.append("/home/shidh/project/study-dl")

from utils.plt_dynamic_saver import DynamicPlot

# 导入上一环节生成的 PyTorch 模型类
from fusionmodel import HIQUEMoldel, audio_model, text_model, visual_model, Bimodal_AV, Bimodal_AT, Bimodal_VT, BiLSTMFusion, Conv1dFusion

# 配置常量
MAX_SEQ_LEN = 85


def set_global_determinism(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_features(daic_df, is_train):
    """
    保持与原代码逻辑一致的数据加载过程
    """
    daic = daic_df[['Participant_ID', 'PHQ_Binary', 'PHQ_Score', 'Gender']]
    audio_features_list = []
    visual_features_list = []
    text_features_list = []
    y_depression = []
    y_score = []
    y_gender = []

    for row in daic.values:
        name, binary, score, gender = row

        # Audio
        a_feat = []
        for i in range(MAX_SEQ_LEN):
            path = f"./whisper/feature_extraction/audio/{name}/{i}.csv"
            if os.path.exists(path):
                df = pd.read_csv(path)
                a_feat.append(df.iloc[0].values)
            else:
                a_feat.append(np.zeros(88))
        a_feat = np.array(a_feat, dtype=np.float32)

        # Text
        t_feat = []
        for i in range(MAX_SEQ_LEN):
            path = f"./whisper/feature_extraction/text/{name}/{i}_roberta.npy"
            if os.path.exists(path):
                t_feat.append(np.load(path))
            else:
                t_feat.append(np.zeros(768))
        t_feat = np.array(t_feat, dtype=np.float32)

        # Video
        v_feat = []
        for i in range(MAX_SEQ_LEN):
            path = f"./whisper/feature_extraction/video/{name}/{i}_v.npy"
            if os.path.exists(path):
                v_feat.append(np.load(path))
            else:
                v_feat.append(np.zeros(272))
        v_feat = np.array(v_feat, dtype=np.float32)

        # ====================== 【论文核心：抑郁样本扩增3倍】 ======================
        if is_train and binary == 1:
            # 原始样本
            audio_features_list.append(a_feat)
            visual_features_list.append(v_feat)
            text_features_list.append(t_feat)
            y_depression.append(binary)
            y_score.append(score)
            y_gender.append(gender)

            # 生成第1个增强样本
            a1, v1, t1 = augment_depression_sample(a_feat, v_feat, t_feat)
            audio_features_list.append(a1)
            visual_features_list.append(v1)
            text_features_list.append(t1)
            y_depression.append(1)
            y_score.append(score)
            y_gender.append(gender)

            # 生成第2个增强样本
            a2, v2, t2 = augment_depression_sample(a_feat, v_feat, t_feat)
            audio_features_list.append(a2)
            visual_features_list.append(v2)
            text_features_list.append(t2)
            y_depression.append(1)
            y_score.append(score)
            y_gender.append(gender)

        else:
            # 非抑郁 / 测试集 → 不扩增
            audio_features_list.append(a_feat)
            visual_features_list.append(v_feat)
            text_features_list.append(t_feat)
            y_depression.append(binary)
            y_score.append(score)
            y_gender.append(gender)

    # 标准化
    audio_features_list = scale_modal_features(audio_features_list)
    visual_features_list = scale_modal_features(visual_features_list)
    text_features_list = scale_modal_features(text_features_list)

    return (np.array(audio_features_list, dtype=np.float32),
            np.array(visual_features_list, dtype=np.float32),
            np.array(text_features_list, dtype=np.float32),
            np.array(y_depression, dtype=np.int64),
            np.array(y_score),
            np.array(y_gender))


def scale_modal_features(feat_list):
    feat_array = np.array(feat_list, dtype=np.float32)  # (N, 85, D)
    n_samples, seq_len, n_dims = feat_array.shape

    # 展平以便按特征维度计算均值和标准差
    feat_reshaped = feat_array.reshape(-1, n_dims)

    # 使用 StandardScaler
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(feat_reshaped)

    # 重新转回原始形状
    return feat_scaled.reshape(n_samples, seq_len, n_dims)


# 严格按照论文：85个QA中随机掩码10个，生成新样本
def augment_depression_sample(audio, visual, text, mask_num=10):
    mask_idx = np.random.choice(85, mask_num, replace=False)
    # 三个模态同时掩码
    audio_aug = audio.copy()
    visual_aug = visual.copy()
    text_aug = text.copy()

    audio_aug[mask_idx] = 0.0
    visual_aug[mask_idx] = 0.0
    text_aug[mask_idx] = 0.0

    return audio_aug, visual_aug, text_aug


def class_report_save(y_pred, y_true, name):
    sensitivty = recall_score(y_true, y_pred)
    specificity = recall_score(y_true, y_pred, pos_label=0)
    precision = precision_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    os.makedirs('./result/classification_reports', exist_ok=True)
    with open(f'./result/classification_reports/{name}_cr.txt', 'w') as f:
        print(classification_report(y_true, y_pred), file=f)
        print(f"\nsensitivity: {sensitivty}\nspecificity: {specificity}\nprecision: {precision}\nf1: {f1}", file=f)
        print("\nConfusion Matrix:", file=f)
        print(confusion_matrix(y_true, y_pred), file=f)


def draw_confusion_matrix(y_true, y_pred, path, title, classname):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(5.5, 4))
    sns.heatmap(
        pd.DataFrame(cm_norm, index=classname, columns=classname),  # 颜色用概率
        annot=pd.DataFrame(cm, index=classname, columns=classname),# 数字用真实数量
        fmt="d",
        cmap="Blues"
    )
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close()


def main(options):
    set_global_determinism(options.seed)
    device = torch.device(f"cuda:{options.gpu}" if torch.cuda.is_available() else "cpu")

    exp_name = f"{options.name}_{options.epochs}_{options.dropout}_{options.lr}_{options.batch_size}_{options.seed}"

    # 1. 加载数据
    train_df = pd.read_csv("./labels/train_split.csv")
    val_df = pd.read_csv("./labels/dev_split.csv")
    test_df = pd.read_csv("./labels/test_split.csv")

    def create_loader(df, is_train):
        a, v, t, y, _, _ = get_features(df, is_train)
        # 将第二维打乱顺序
        # a_idx = torch.randperm(85)
        # v_idx = torch.randperm(85)
        # t_idx = torch.randperm(85)
        # avt_idx = torch.randperm(85)
        # a = a[:, avt_idx, :]
        # v = v[:, avt_idx, :]
        # t = t[:, avt_idx, :]

        dataset = TensorDataset(torch.from_numpy(a), torch.from_numpy(v), torch.from_numpy(t), torch.from_numpy(y))
        if is_train:
            return DataLoader(dataset, batch_size=options.batch_size, shuffle=True), (a, v, t, y)
        else:
            return DataLoader(dataset, batch_size=options.batch_size, shuffle=False), (a, v, t, y)

    train_loader, _ = create_loader(train_df, True)
    val_loader, _ = create_loader(val_df, False)
    test_loader, test_raw = create_loader(test_df, False)

    # 2. 初始化模型
    model = HIQUEMoldel(MAX_SEQ_LEN, dropout=options.dropout)
    model.to(device)
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,  # 建议设置在 1e-2 到 1e-4 之间
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = optim.AdamW(optimizer_grouped_parameters, lr=options.lr)
    criterion = nn.CrossEntropyLoss()

    # 3. 训练循环
    best_val_weighted_f1 = 0.0
    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

    # 绘制损失曲线
    plotter = DynamicPlot(filename=f'result/figure/loss/{exp_name}.png', x_limit=options.epochs)
    plotter.add_curve('train_loss')
    plotter.add_curve('val_loss')
    plotter.add_curve('train_acc')
    plotter.add_curve('val_acc')
    plotter.add_curve('train_f1')
    plotter.add_curve('val_f1')
    for epoch in range(options.epochs):
        model.train()
        train_loss, train_acc = 0, 0
        train_y_true = []
        train_y_pred = []
        for a, v, t, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{options.epochs}"):
            a, v, t, y = a.to(device), v.to(device), t.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(a, v, t)
            if type(outputs) == tuple:
                outputs = outputs[0]
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_acc += (outputs.argmax(1) == y).type(torch.float).mean().item()

            y_pred = outputs.argmax(dim=1)
            train_y_true.extend(y.cpu().numpy())
            train_y_pred.extend(y_pred.cpu().numpy())

        train_weighted_f1 = f1_score(train_y_true, train_y_pred, average='weighted')
        print(f"Train Loss: {train_loss / len(train_loader):.4f}, "
              f"Train Acc: {train_acc / len(train_loader):.4f}, "
              f"Train Weighted F1: {train_weighted_f1:.4f}")

        # 验证步
        model.eval()
        val_loss, val_acc = 0, 0
        val_y_true = []
        val_y_pred = []
        with torch.no_grad():
            for a, v, t, y in val_loader:
                a, v, t, y = a.to(device), v.to(device), t.to(device), y.to(device)
                outputs = model(a, v, t)
                if type(outputs) == tuple:
                    outputs = outputs[0]
                val_loss += criterion(outputs, y).item()
                val_acc += (outputs.argmax(1) == y).type(torch.float).mean().item()

                y_pred = outputs.argmax(dim=1)
                val_y_true.extend(y.cpu().numpy())
                val_y_pred.extend(y_pred.cpu().numpy())

        # 记录 History
        history['loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_accuracy'].append(val_acc / len(val_loader))

        val_weighted_f1 = f1_score(val_y_true, val_y_pred, average='weighted')
        print(f"Val Loss: {val_loss / len(val_loader):.4f},"
              f" Val Acc: {val_acc / len(val_loader):.4f}, "
              f"Val Weighted F1: {val_weighted_f1:.4f}")

        # 保存最佳模型
        if val_weighted_f1 > best_val_weighted_f1:
            best_val_weighted_f1 = val_weighted_f1
            os.makedirs("./model", exist_ok=True)
            torch.save(model.state_dict(), f"./model/{exp_name}.pt")
            print(f"--- Best Model Saved (Weighte-F1: {best_val_weighted_f1:.4f}) ---")

        # 更新损失曲线
        plotter.bulk_update({
            'train_loss': round(train_loss / len(train_loader), 4),
            'train_acc': round(train_acc / len(train_loader), 4),
            'val_loss': round(val_loss / len(val_loader), 4),
            'val_acc': round(val_acc / len(val_loader), 4),
            'train_f1': round(train_weighted_f1, 4),
            'val_f1': round(val_weighted_f1, 4),
        })

        # 简单的早停机制
        # val_acc = val_acc / len(val_loader)
        # if val_acc > 0.72:
        #     break

    # 4. 测试与评估
    model.load_state_dict(torch.load(f"./model/{exp_name}.pt"))
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        if isinstance(model, HIQUEMoldel):
            a_test, v_test, t_test, y_test = [torch.from_numpy(x).to(device) for x in test_raw[:4]]
            raw_features = torch.cat((a_test.mean(dim=1), v_test.mean(dim=1), t_test.mean(dim=1)), dim=1).cpu().numpy()
            preds_proba, fused, weights = model(a_test, v_test, t_test)
            preds_proba = preds_proba.cpu().numpy()
            latent_features = fused.cpu().numpy()
            y_pred = np.argmax(preds_proba, axis=1)
            y_true = y_test.cpu().numpy()
            labels = y_true

            # 保存t-SNE
            plot_tsne(raw_features, latent_features, labels, f"./result/figure/tsne/{exp_name}_tsne.png")

            # 保存模态权重的堆叠柱状图
            weights = weights.cpu().numpy()
            plot_modality_weights_stacked(weights, range(1, weights.shape[0] + 1),f"./result/figure/sbc/{exp_name}_sbc.png")
        else:
            a_test, v_test, t_test, y_test = [torch.from_numpy(x).to(device) for x in test_raw[:4]]
            preds_proba= model(a_test, v_test, t_test).cpu().numpy()
            y_pred = np.argmax(preds_proba, axis=1)
            y_true = y_test.cpu().numpy()

    # 保存结果
    os.makedirs("./result/softmax", exist_ok=True)
    pd.DataFrame(preds_proba).to_csv(f"./result/softmax/y_pred.csv", index=False)
    pd.DataFrame(y_pred).to_csv(f"./result/softmax/y_pred_argmax.csv", index=False)

    # zero_division=0 表示如果分母为0，则结果设为0（不再报错）
    test_weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    print(f"Test Weighted F1: {test_weighted_f1:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))
    draw_confusion_matrix(y_true, y_pred, f"./result/figure/cm/{exp_name}_cm.png", "A+V+T", ["Normal", "Depression"])
    class_report_save(y_pred, y_true, exp_name)


def plot_tsne(raw_features, latent_features, labels, path):
    tsne = TSNE(n_components=2, random_state=42)
    embedded_raw = tsne.fit_transform(raw_features)  # 原始特征
    embedded_latent = tsne.fit_transform(latent_features)  # 融合后特征

    label_names = {0: "no-depressed", 1: "depressed"}
    plot_labels = [label_names[label] for label in labels]

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=embedded_raw[:, 0], y=embedded_raw[:, 1], hue=plot_labels, palette='viridis')
    plt.title("Original Concatenated Features")

    plt.subplot(1, 2, 2)
    sns.scatterplot(x=embedded_latent[:, 0], y=embedded_latent[:, 1], hue=plot_labels, palette='viridis')
    plt.title("After Cross-Attention Fusion")

    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_modality_weights_stacked(all_weights, participant_ids, path):
    """
    all_weights: numpy array, 形状为 (N, 3), 对应 [AV, AT, VT]
    participant_ids: 列表或数组, 对应每个样本的被试编号 (Participant_ID)
    """
    # 转换为 DataFrame 方便操作
    df = pd.DataFrame(all_weights, columns=['Audio-Visual (AV)', 'Audio-Text (AT)', 'Visual-Text (VT)'])
    df['ID'] = [str(i) for i in participant_ids]  # 转为字符串防止绘图当成连续数值

    # 绘图设置
    plt.figure(figsize=(20, 8))

    # 获取索引
    indices = np.arange(len(df))
    width = 0.7  # 柱子宽度

    # 依次向上堆叠
    # 第一层：AV
    plt.bar(indices, df['Audio-Visual (AV)'], width, label='AV Fusion', color='#3498db', edgecolor='white')

    # 第二层：AT (底座是 AV)
    plt.bar(indices, df['Audio-Text (AT)'], width, bottom=df['Audio-Visual (AV)'],
            label='AT Fusion', color='#e74c3c', edgecolor='white')

    # 第三层：VT (底座是 AV + AT)
    plt.bar(indices, df['Visual-Text (VT)'], width, bottom=df['Audio-Visual (AV)'] + df['Audio-Text (AT)'],
            label='VT Fusion', color='#2ecc71', edgecolor='white')

    # 装饰图表
    plt.title('Modality Weight Distribution per Participant', fontsize=16)
    plt.xlabel('Participant ID', fontsize=12)
    plt.ylabel('Weight Proportion (Total = 1.0)', fontsize=12)

    # 设置横轴标签，旋转 90 度防止重叠
    plt.xticks(indices, df['ID'], rotation=90, fontsize=8)

    # 将图例放在外面
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))

    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--name", type=str, default="hique_pt")
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
