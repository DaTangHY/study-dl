import os
import pandas as pd
from tqdm import tqdm
import numpy as np

audio_base_path = "./whisper/feature_extraction/audio/"
p_ids = os.listdir(audio_base_path)

print("正在扫描语音特征文件...")
for pid in tqdm(p_ids):
    pid_path = os.path.join(audio_base_path, pid)
    if not os.path.isdir(pid_path):
        continue

    csv_files = [f for f in os.listdir(pid_path) if f.endswith('.csv')]
    for csv_f in csv_files:
        full_path = os.path.join(pid_path, csv_f)
        try:
            df = pd.read_csv(full_path)
            if df.isnull().values.any():
                print(f"\n发现地雷文件！ID: {pid}, 文件: {csv_f}")
                print("含有 NaN 的列名:", df.columns[df.isnull().any()].tolist())
                df = pd.read_csv(path).fillna(0)  # 将所有 NaN 替换为 0
        except Exception as e:
            print(f"文件读取失败 ID: {pid}, 原因: {e}")