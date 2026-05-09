import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, accuracy_score

# 从原有文件导入核心组件
from model import IISFD_AlignmentModule, IISFD_Model
from train import DAICDataset, create_weighted_sampler, calculate_all_losses
from config import Config

# ===================== 1. 全局配置与数据加载 =====================
# 预加载数据（避免每次 trial 重复加载）
config_base = Config()
dataset = DAICDataset(config_base.max_L)
total_len = len(dataset)
train_len = int(0.7 * total_len)
val_len = int(0.1 * total_len)
test_len = total_len - train_len - val_len

torch.manual_seed(42)
train_dataset, val_dataset, _ = random_split(dataset, [train_len, val_len, test_len])
train_labels = torch.tensor([data[-1] for data in train_dataset])
val_labels = torch.tensor([data[-1] for data in val_dataset])


# ===================== 2. Optuna 目标函数 =====================
def objective(trial):
    # --- 2.1 定义搜索空间 ---
    params = {
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),  # 学习率（对数搜索）
        "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16]),
        "alpha": trial.suggest_float("alpha", 0.1, 1.0),  # 重构损失权重
        "beta": trial.suggest_float("beta", 0.01, 0.5),  # 对比损失权重
        "temperature": trial.suggest_float("temperature", 0.01, 0.1),  # 对比学习温度
        "k_prime": trial.suggest_categorical("k_prime", [1, 2, 3]),  # 硬负采样数
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
    }

    # --- 2.2 数据加载器（按当前 trial 参数更新） ---
    sampler = create_weighted_sampler(train_labels)
    train_loader = DataLoader(
        train_dataset, batch_size=params["batch_size"], sampler=sampler
    )
    val_loader = DataLoader(val_dataset, batch_size=params["batch_size"], shuffle=False)

    # --- 2.3 模型初始化 ---
    aligner = IISFD_AlignmentModule(d=64, max_L=config_base.max_L).to(params["device"])
    model = IISFD_Model(d=64).to(params["device"])
    optimizer = optim.Adam(
        list(aligner.parameters()) + list(model.parameters()),
        lr=params["lr"],
        weight_decay=1e-5
    )

    # --- 2.4 短周期训练（调优无需全量 epoch） ---
    best_f1 = 0.0
    for epoch in range(50):  # 调优阶段减少训练轮数
        # 训练步骤
        aligner.train()
        model.train()
        for batch in train_loader:
            xa_raw, xv_raw, xt_raw, labels = [b.to(params["device"]) for b in batch]

            # 特征对齐 + 模型前向
            ht, ha, hv = aligner(xt_raw, xa_raw, xv_raw)
            logits, recons, feats = model(ha, hv, ht)

            # 计算总损失
            loss_config = {
                "alpha": params["alpha"], "beta": params["beta"],
                "temperature": params["temperature"], "k_prime": params["k_prime"]
            }
            loss = calculate_all_losses(
                logits, recons, feats, (ha, hv, ht), labels, loss_config
            )

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证步骤
        aligner.eval()
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                xa_raw, xv_raw, xt_raw, labels = [b.to(params["device"]) for b in batch]
                ht, ha, hv = aligner(xt_raw, xa_raw, xv_raw)
                logits, _, _ = model(ha, hv, ht)

                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(labels.cpu().numpy())

        # 计算加权F1（更适合不平衡数据集）
        current_f1 = f1_score(all_true, all_preds, average="weighted")
        best_f1 = max(best_f1, current_f1)

        # 早停剪枝（性能差的trial提前终止）
        trial.report(current_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_f1


# ===================== 3. 启动调优 =====================
if __name__ == "__main__":
    # 创建调优研究（最大化加权F1）
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10)  # 预热10轮后剪枝
    )

    # 运行调优（建议先跑30轮，根据资源调整）
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    # 输出最优结果
    print("\n===== 最优参数 =====")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")
    print(f"\n最优加权F1分数: {study.best_value:.4f}")

    # 保存最优参数（可选）
    import json

    with open("best_hparams.json", "w") as f:
        json.dump(study.best_params, f, indent=4)