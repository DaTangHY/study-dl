import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
import pandas as pd

# 从你现有的文件中导入
from fusionmodel import HIQUEMoldel
from hique import get_features, MAX_SEQ_LEN

# 1. 在 objective 外部加载特征到内存
train_df = pd.read_csv("./labels/train_split.csv")
val_df = pd.read_csv("./labels/dev_split.csv")
print("正在预加载数据至内存，请稍候...")
train_data = get_features(train_df, is_train=True)  # 返回 (a, v, t, y...)
val_data = get_features(val_df, is_train=False)
print("加载完成！")


def objective(trial):
    # --- 1. 配置搜索空间 ---
    lr = trial.suggest_float("lr", 5e-5, 5e-4, log=True)
    dropout = trial.suggest_float("dropout", 0.3, 0.7)
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    a_train, v_train, t_train, y_train = train_data[0], train_data[1], train_data[2], train_data[3]
    a_val, v_val, t_val, y_val = val_data[0], val_data[1], val_data[2], val_data[3]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(a_train), torch.from_numpy(v_train),
                      torch.from_numpy(t_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True
    )

    # --- 3. 初始化模型 ---
    model = HIQUEMoldel(max_seq_len=85, dropout=dropout).to(device)  #
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # --- 4. 短周期训练循环 ---
    for epoch in range(150):  # 搜索时不需要跑满 150 epoch
        model.train()
        for a, v, t, y in train_loader:
            a, v, t, y = a.to(device), v.to(device), t.to(device), y.to(device)
            optimizer.zero_grad()
            outputs, *_ = model(a, v, t)
            loss = criterion(outputs, y)  #
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            # 验证集直接全量计算或小 batch
            val_out, *_ = model(torch.from_numpy(a_val).to(device),
                            torch.from_numpy(v_val).to(device),
                            torch.from_numpy(t_val).to(device))
            all_preds = val_out.argmax(1).cpu().numpy()
            all_true = y_val

        current_f1 = f1_score(all_true, all_preds, average='weighted')

        # 汇报进度并支持剪枝 (如果这一组参数明显不行，提前跳过)
        trial.report(current_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return current_f1


if __name__ == "__main__":
    # 创建研究对象，目标是最大化 F1
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)  # 建议先跑 30 组尝试

    print("最佳参数:", study.best_params)
    print("最佳权重 F1:", study.best_value)
