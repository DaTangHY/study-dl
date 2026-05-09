import os
import re
from glob import glob

import pandas as pd
from tqdm import tqdm


def aggregate_transcript(file_path):
    # 读取原始 CSV 文件
    df = pd.read_csv(file_path)

    aggregated_data = []
    current_speaker = None
    current_text_list = []
    current_start = None
    current_stop = None

    for _, row in df.iterrows():
        speaker = row['speaker']
        raw_val = str(row['value']).strip()
        start_t = row['start_time']
        stop_t = row['stop_time']

        # --- 文本清洗逻辑 ---
        if speaker == 'Ellie':
            # 提取 Ellie 圆括号内的实际台词
            match = re.search(r'\((.*)\)', raw_val)
            clean_text = match.group(1) if match else raw_val
        else:
            # 移除被试文本中的尖括号标记，如 <laughter>, <sync>, <n> 等
            clean_text = re.sub(r'<[^>]+>', '', raw_val)
            # 移除多余的空格
            clean_text = " ".join(clean_text.split())

        # --- 聚合逻辑 ---
        if speaker == current_speaker:
            # 说话人相同时，追加文本并更新结束时间
            if clean_text:  # 仅在清洗后仍有文字内容时追加
                current_text_list.append(clean_text)
            current_stop = stop_t
        else:
            # 说话人改变时，保存上一段聚合好的对话
            if current_speaker is not None:
                aggregated_data.append({
                    'speaker': current_speaker,
                    'start_time': current_start,
                    'stop_time': current_stop,
                    'text': " ".join(current_text_list)
                })

            # 初始化新说话人的数据块
            current_speaker = speaker
            current_start = start_t
            current_stop = stop_t
            current_text_list = [clean_text] if clean_text else []

    # 处理最后一段对话
    if current_speaker is not None:
        aggregated_data.append({
            'speaker': current_speaker,
            'start_time': current_start,
            'stop_time': current_stop,
            'text': " ".join(current_text_list)
        })

    return pd.DataFrame(aggregated_data)


def agg():
    data_list = sorted(glob("/home/dingyi/Data/DAIC2017/data/*_P"),
                       key=lambda x: int(x.split("/")[-1].split("_")[0]))

    for i in tqdm(data_list):
        id = i.split("/")[-1].split("_")[0]
        print(id)
        # try:

        file_path = f"/home/dingyi/Data/DAIC2017/data/{id}_P/{id}_TRANSCRIPT.csv"
        agg_df = aggregate_transcript(file_path)
        os.makedirs(f"../data/agg_text", exist_ok=True)
        agg_df.to_csv(f"../data/agg_text/{id}_P.csv", index=False)


if __name__ == '__main__':
    agg()
