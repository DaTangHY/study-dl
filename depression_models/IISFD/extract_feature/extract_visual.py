"""
结合论文4.4.2节所描述方法，从DAIC-WOZ数据集XXX_CLNF_features.txt中提取视觉特征
从每个topic的视频片段中提取68*2*2=272维向量
"""
import os
from glob import glob

import numpy as np
import pandas as pd
from tqdm import tqdm

print('工作目录: ', os.getcwd())

# ----------------------
# 1. 处理483_P.csv（分段标注）
# ----------------------
def process_qa_segments(p_path):
    # 读取并筛选有效问题（1-85）
    df = pd.read_csv(p_path)

    # 初始化85个问题的段列表（缺失用(0,0)）
    qa_segments = []
    for i, row in df.iterrows():
        # 如果第一行是Participant的发言，那么跳过
        if (i == 0) & (row["speaker"] == "Participant"):
            continue
        # 跳过对Ellie说话特征的提取
        if row["speaker"] == "Ellie":
            continue
        # 跳过空白对话
        if pd.isna(row["text"]):
            continue

        start = float(row["start_time"])
        end = float(row["stop_time"])
        qa_segments.append((start, end))

    return qa_segments


# ----------------------
# 2. 处理人脸关键点（483_CLNF_features.txt）
# ----------------------
def load_landmarks(landmark_path):
    # 处理缺失值 -1.  # IND
    df_landmark = pd.read_csv(landmark_path, header=0, na_values=["-1.#IND", " #IND", " -1.#IND"])

    timestamps = df_landmark.iloc[:, 1].values.astype(float)  # 第2列是时间戳

    # 提取x0~x67（4-71列）和y0~y67（72-139列），重塑为[帧数,68,2]
    success = df_landmark.iloc[:, 3].astype(int).values
    x_coords = df_landmark.iloc[:, 4:72].fillna(0).astype(float).values  # (N,68)
    y_coords = df_landmark.iloc[:, 72:140].fillna(0).astype(float).values  # (N,68)
    landmarks = np.stack([x_coords, y_coords], axis=2)  # (N,68,2)

    return success, landmarks, timestamps


# ----------------------
# 3. 提取HiQuE视觉特征（85×272）
# ----------------------
def extract_visual_feature(id, qa_segments, success, landmarks, timestamps, fps=30):
    visual_feat = []

    for start, end in qa_segments:
        if start == 0 and end == 0:
            continue  # 缺失段，保持零向量

        # 筛选时间范围内的帧
        mask = (timestamps >= start) & (timestamps <= end)
        segment_landmarks = landmarks[mask]
        segment_success = success[mask]

        # 采样，将30fps降为1fps
        unique_sec = np.unique(np.floor(timestamps[mask]).astype(int))
        sampled = []
        for sec in unique_sec:
            indices = np.where(np.floor(timestamps[mask]) == sec)[0]
            if len(indices) > 0:
                # 筛选出首个success=1的帧
                for idx in indices:
                    if segment_success[idx] == 1:
                        sampled.append(segment_landmarks[idx])
                        break
        sampled = np.array(sampled)

        if len(sampled) == 0:
            continue

        # 展平为[采样帧数, 136]，计算均值和方差
        flat = sampled.reshape(len(sampled), -1)
        mean_feat = flat.mean(axis=0)
        var_feat = flat.var(axis=0)

        # 拼接为272维特征
        feat_272 = np.concatenate([mean_feat, var_feat])  # (272,)
        visual_feat.append(feat_272)

    return visual_feat


# ----------------------
# 4. 主函数调用
# ----------------------
if __name__ == "__main__":
    dataset_path = "../data/agg_text/*"
    p_id = sorted(glob(dataset_path), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    for p in tqdm(p_id):
        id = p.split("/")[-1].split("_")[0]
        # TODO 跳过[451, 458, 480]号被试，因为对话均是Participant，无Ellie
        if int(id) in [451, 458, 480]:
            continue
        # 步骤1：获取85个问题的分段帧
        qa_segments = process_qa_segments(p)

        # 步骤2：获取人脸关键点
        success, landmarks, timestamps = load_landmarks(f"/home/dingyi/Data/DAIC2017/data/{id}_P/{id}_CLNF_features.txt")
        print(f"有效人脸关键点帧数：{landmarks.shape[0]}")

        # 步骤3：提取视觉特征并保存
        visual_feat = extract_visual_feature(id, qa_segments, success, landmarks, timestamps)
        os.makedirs(f"../data/extraction/visual/", exist_ok=True)
        np.save(f"../data/extraction/visual/{id}_v.npy", np.array(visual_feat))
