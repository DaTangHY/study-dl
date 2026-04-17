# hique_pytorch.py

import os
import argparse
from glob import glob
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 导入 PyTorch 版 fusionmodel
from fusionmodel import hique

# 配置参数
use_gpu = "1"
learning_rate = 2e-4
epochs = 50
batch_size = 2
MAX_SEQ_LEN = 85
SEED = 9821

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = use_gpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seeds(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_global_determinism(seed):
    set_seeds(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'  # 保留，虽无影响
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    torch.set_num_threads(1)


def get_features(daic):
    daic = daic[['Participant_ID', 'PHQ_Binary', 'PHQ_Score', 'Gender']]
    audio_features_list = []
    visual_features_list = []
    text_features_list = []
    y_depression = []
    y_score = []
    y_gender = []

    for row in daic.values:
        name, binary, score, gender = row

        audio_feat = []
        for i in range(85):
            path = f"./feature_extraction/audio/{name}/{i}.csv"
            if os.path.exists(path):
                df = pd.read_csv(path)
                audio_feat.append(df.iloc[0].values)
            else:
                audio_feat.append(np.zeros(88))
        audio_features_list.append(np.array(audio_feat))

        text_feat = []
        for i in range(85):
            path = f"./feature_extraction/text/{name}/{i}_bert.npy"
            if os.path.exists(path):
                text_feat.append(np.load(path))
            else:
                text_feat.append(np.zeros(768))
        text_features_list.append(np.array(text_feat))

        visual_feat = []
        for i in range(85):
            path = f"./feature_extraction/video/{name}/{i}_v.npy"
            if os.path.exists(path):
                visual_feat.append(np.load(path))
            else:
                visual_feat.append(np.zeros(4096))
        visual_features_list.append(np.array(visual_feat))

        if binary == 0:
            y_depression.append([1, 0])
        else:
            y_depression.append([0, 1])

        y_score.append(score)
        if gender == 0:
            y_gender.append([1, 0])
        else:
            y_gender.append([0, 1])

    return (np.array(audio_features_list, dtype=np.float32),
            np.array(visual_features_list, dtype=np.float32),
            np.array(text_features_list, dtype=np.float32),
            np.array(y_depression, dtype=np.float32),
            np.array(y_score, dtype=np.float32),
            np.array(y_gender, dtype=np.float32))


class DepressionDataset(Dataset):
    def __init__(self, audio, visual, text, labels):
        self.audio = torch.from_numpy(audio)
        self.visual = torch.from_numpy(visual)
        self.text = torch.from_numpy(text)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.audio[idx], self.visual[idx], self.text[idx], self.labels[idx]


def class_report(y_pred, y_true, name):
    sensitivity = recall_score(y_true, y_pred)
    specificity = recall_score(y_true, y_pred, pos_label=0)
    precision = precision_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average='macro')
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    with open(f'./result/classification_reports/{name}_cr.txt', 'w') as f:
        print(classification_report(y_true, y_pred), file=f)
        print("", file=f)
        print("sensitivity: ", sensitivity, file=f)
        print("specificity: ", specificity, file=f)
        print("precision: ", precision, file=f)
        print("f1: ", f1, file=f)
        print("macro_precision: ", macro_precision, file=f)
        print("macro_recall: ", macro_recall, file=f)
        print("macro_f1: ", macro_f1, file=f)
        print("", file=f)
        print("Confusion Matrix: ", file=f)
        print(confusion_matrix(y_true, y_pred), file=f)


def smooth_curve(points, factor=0.8):
    smoothed = []
    for p in points:
        if smoothed:
            smoothed.append(smoothed[-1] * factor + p * (1 - factor))
        else:
            smoothed.append(p)
    return smoothed


def plot_history(train_vals, val_vals, name, save_dir):
    plt.figure()
    x_len = np.arange(len(val_vals))
    plt.plot(x_len, smooth_curve(val_vals), marker='.', c='red', label=f"val_{name}")
    plt.plot(x_len, smooth_curve(train_vals), marker='.', c='blue', label=f"train_{name}")
    plt.legend(loc='upper right')
    plt.grid()
    plt.xlabel('epoch')
    plt.ylabel(name)
    plt.savefig(f"./result/figure/{save_dir}_{name}.png")
    plt.close()


def draw_confusion_matrix(y_true, y_pred, path, title, classname):
    cm = confusion_matrix(y_true, y_pred)
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm = np.round(cm, 2)
    df_cm = pd.DataFrame(cm, index=classname, columns=classname)
    plt.figure(figsize=(5.5, 4))
    sns.heatmap(df_cm, annot=True, cmap="Blues")
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(path)
    plt.close()


def train_one_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for audio, visual, text, labels in dataloader:
        audio, visual, text, labels = audio.to(device), visual.to(device), text.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(audio, visual, text)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * audio.size(0)
        preds = torch.argmax(outputs, dim=1)
        true_labels = torch.argmax(labels, dim=1)
        total_correct += (preds == true_labels).sum().item()
        total_samples += audio.size(0)

    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for audio, visual, text, labels in dataloader:
            audio, visual, text, labels = audio.to(device), visual.to(device), text.to(device), labels.to(device)
            outputs = model(audio, visual, text)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * audio.size(0)
            preds = torch.argmax(outputs, dim=1)
            true_labels = torch.argmax(labels, dim=1)
            total_correct += (preds == true_labels).sum().item()
            total_samples += audio.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main(options):
    epochs = options.epochs
    batch_size = options.batch_size
    learning_rate = options.lr
    name = options.name
    loss_name = options.loss
    dropout = options.dropout
    SEED = options.seed

    name = f"{name}_{epochs}_{dropout}_{learning_rate}_{batch_size}_{SEED}"

    # 加载数据
    train_df = pd.read_csv("./labels/train_split.csv")
    val_df = pd.read_csv("./labels/dev_split.csv")
    test_df = pd.read_csv("./labels/test_split.csv")

    X_train_audio, X_train_visual, X_train_text, y_train, y_train_score, y_train_gender = get_features(train_df)
    X_val_audio, X_val_visual, X_val_text, y_val, y_val_score, y_val_gender = get_features(val_df)
    X_test_audio, X_test_visual, X_test_text, y_test, y_test_score, y_test_gender = get_features(test_df)

    print("Train dataset shapes:", X_train_audio.shape, X_train_visual.shape, X_train_text.shape, y_train.shape)
    print("Val dataset shapes:", X_val_audio.shape, X_val_visual.shape, X_val_text.shape, y_val.shape)
    print("Test dataset shapes:", X_test_audio.shape, X_test_visual.shape, X_test_text.shape, y_test.shape)

    train_dataset = DepressionDataset(X_train_audio, X_train_visual, X_train_text, y_train)
    val_dataset = DepressionDataset(X_val_audio, X_val_visual, X_val_text, y_val)
    test_dataset = DepressionDataset(X_test_audio, X_test_visual, X_test_text, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 模型
    model = hique(MAX_SEQ_LEN, learning_rate, loss_name, dropout)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()  # 原 categorical_crossentropy
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 保存最佳模型
    best_val_loss = float('inf')
    checkpoint_path = f"./model/{name}.pt"
    os.makedirs("./model", exist_ok=True)
    os.makedirs("./result/classification_reports", exist_ok=True)
    os.makedirs("./result/figure", exist_ok=True)
    os.makedirs("./result/softmax", exist_ok=True)
    os.makedirs("./result/figure/cm", exist_ok=True)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Saved best model with val_loss {val_loss:.4f}")

    # 加载最佳模型测试
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for audio, visual, text, labels in test_loader:
            audio, visual, text = audio.to(device), visual.to(device), text.to(device)
            outputs = model(audio, visual, text).cpu().numpy()
            all_preds.append(outputs)
            all_labels.append(labels.numpy())
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 保存 softmax 输出
    pd.DataFrame(all_preds).to_csv(f"./result/softmax/y_pred.csv", index=False)
    y_pred_argmax = np.argmax(all_preds, axis=1)
    pd.DataFrame(y_pred_argmax).to_csv(f"./result/softmax/y_pred_argmax.csv", index=False)

    y_true = np.argmax(all_labels, axis=1)

    print("\nTest Classification Report:")
    print(classification_report(y_true, y_pred_argmax))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred_argmax))

    draw_confusion_matrix(y_true=y_true, y_pred=y_pred_argmax,
                          path=f"./result/figure/cm/{name}_confusion_matrix.png",
                          title="Audio+Vision+Text", classname=["Normal", "Depression"])

    class_report(y_pred_argmax, y_true, name)

    # 绘制损失与准确率曲线
    plot_history(train_losses, val_losses, 'loss', name)
    plot_history(train_accs, val_accs, 'accuracy', name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="1")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=85)
    parser.add_argument("--name", type=str, default="av")
    parser.add_argument("--loss", type=str, default="binary_crossentropy")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    SEED = args.seed
    set_global_determinism(SEED)
    main(args)
