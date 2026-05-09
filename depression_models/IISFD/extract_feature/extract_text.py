import os
from glob import glob

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import RobertaTokenizer, RobertaModel
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("设备: ", device)

print('工作目录: ', os.getcwd())


def extract_text_features(sentences):
    # sentences: 列表，包含受试者的N句话
    model_name = '/home/shidh/huggingface/roberta-base'
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaModel.from_pretrained(model_name)
    model.to(device)

    print("RoBERTa Model Loaded.")

    features = []
    for sent in sentences:
        inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            # 提取 [CLS] 向量 (Batch=1, Seq, 768) -> (768,)
            cls_feat = outputs.last_hidden_state[0, 0, :]
            features.append(cls_feat)

    return torch.stack(features)  # 返回 shape: (N, 768)


def main():
    data_list = sorted(glob("../data/agg_text/*"),
                       key=lambda x: int(x.split("/")[-1].split("_")[0]))

    segments = []
    for i in tqdm(data_list):
        id = i.split("/")[-1].split("_")[0]
        # TODO 跳过[451, 458, 480]号被试，因为对话均是Participant，无Ellie
        if int(id) in [451, 458, 480]:
            continue

        df = pd.read_csv(f"../data/agg_text/{id}_P.csv")

        sentences = []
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

            sentences.append(row["text"])
        print(f"Participant {id} has {len(sentences)} segments.")
        features_tensor = extract_text_features(sentences)

        np.save(f"../data/extraction/text/{id}_roberta.npy", features_tensor.cpu().numpy())

        # 在csv文件中记录每个被试的片段数
        segments.append({'id': id, 'segments_num': len(sentences)})

    segments_df = pd.DataFrame(segments)
    segments_df.to_csv("../data/segments.csv", index=False, encoding="utf-8")


if __name__ == '__main__':
    main()
