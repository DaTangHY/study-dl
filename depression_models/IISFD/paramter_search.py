import optuna
import torch
import torch.optim as optim
from sklearn.metrics import f1_score
import json

# 从原有文件导入核心组件
from model import IISFD_AlignmentModule, IISFD_Model
from train import calculate_all_losses
from daic_dataset import daic_dataloader  # 直接使用你封装的加载器


# ===================== 1. Optuna 目标函数 =====================
def objective(trial):
    # --- 1.1 定义搜索空间 ---
    # 包含学习率、Batch Size 以及损失函数的权重超参数
    params = {
        "lr": trial.suggest_float("lr", 5e-6, 5e-4, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "alpha": trial.suggest_float("alpha", 0.05, 0.5),  # 重构损失权重
        "beta": trial.suggest_float("beta", 0.05, 0.5),  # 对比损失权重
        "temperature": trial.suggest_float("temperature", 0.05, 0.15),  # 对比学习温度
        "k_prime": trial.suggest_categorical("k_prime", [1, 2, 4]),  # 硬负采样数
        "max_L": trial.suggest_categorical("max_L", [32, 64, 85, 100]),  # 最大填充长度
        "device": torch.device("cuda:1" if torch.cuda.is_available() else "cpu")  # 优先使用 GPU
    }

    # --- 1.2 使用你封装的 daic_dataloader ---
    # 传入 trial 建议的 batch_size
    train_loader, val_loader, _ = daic_dataloader(params, is_mean_agg=False)

    # --- 1.3 模型初始化 ---
    # 初始化对齐模块和核心模型
    aligner = IISFD_AlignmentModule(d=64, max_L=params["max_L"]).to(params["device"])
    model = IISFD_Model(d=64).to(params["device"])

    optimizer = optim.Adam(
        list(aligner.parameters()) + list(model.parameters()),
        lr=params["lr"],
        weight_decay=1e-5
    )

    # --- 1.4 训练与验证循环 ---
    best_val_macro_f1 = 0.0

    for epoch in range(100):  # 建议搜索阶段设置 30 轮左右
        # 训练阶段
        aligner.train()
        model.train()
        for batch in train_loader:
            # 按照 daic_dataloader 返回的顺序解包
            # 返回顺序：audio, visual, text, label, lens
            xa, xv, xt, labels, _ = [b.to(params["device"]) for b in batch]

            # 对齐与前向传播
            # aligner 接收顺序：text, audio, visual
            ht, ha, hv = aligner(xt, xa, xv)
            logits, recons, feats = model(ha, hv, ht)

            # 计算混合损失
            loss = calculate_all_losses(logits, recons, feats, (ha, hv, ht), labels, params)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证阶段
        aligner.eval()
        model.eval()
        all_preds, all_true = [], []

        with torch.no_grad():
            for batch in val_loader:
                xa, xv, xt, labels, _ = [b.to(params["device"]) for b in batch]
                ht, ha, hv = aligner(xt, xa, xv)
                logits, _, _ = model(ha, hv, ht)

                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(labels.cpu().numpy())

        # 计算 Macro F1 (抑郁检测任务的关键指标)
        current_macro_f1 = f1_score(all_true, all_preds, average="macro", zero_division=0)

        # 剪枝逻辑：如果当前 trial 表现明显不如之前的 trial，提前终止
        trial.report(current_macro_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if current_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = current_macro_f1

    return best_val_macro_f1


# ===================== 2. 启动调优 =====================
if __name__ == "__main__":
    # 创建研究对象，目标是最大化 Macro F1
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10)  # 10轮后开始剪枝
    )

    print("开始参数搜索...")
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print("\n===== 搜索完成 =====")
    print(f"最佳 Macro F1: {study.best_value:.4f}")
    print("最佳参数组合:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # 将最优参数保存为 JSON
    with open("best_iisfd_params.json", "w") as f:
        json.dump(study.best_params, f, indent=4)