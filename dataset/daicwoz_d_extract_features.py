import os

import pandas as pd
import numpy as np
from transformers import RobertaTokenizer, RobertaModel
import torch

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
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


def main(labels_path, dir_pattern):
    df = pd.read_csv(labels_path)
    sentences = []
    id = ""
    for _, row in df.iterrows():
        if id == "":
            id = row["sample_id"]
        if pd.isna(row["text"]):  # 跳过空文本
            continue
        if row["sample_id"] == id:
            sentences.append(row["text"])
        else:
            print(f"Participant {id} has {len(sentences)} segments.")
            features_tensor = extract_text_features(sentences)
            np.save(dir_pattern + f"{id}_roberta.npy", features_tensor.cpu().numpy())

            # 复位
            id = row["sample_id"]
            sentences = [row["text"]]


if __name__ == '__main__':
    main("/usr/data/shidh/daicwoz_d/daicwoz_d.csv", "/usr/data/shidh/daicwoz_d/text/")
