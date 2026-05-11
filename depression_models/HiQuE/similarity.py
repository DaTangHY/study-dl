import pandas as pd
from glob import glob
from sklearn.preprocessing import StandardScaler
import numpy as np
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
import os
from evaluate import load
from sklearn.metrics.pairwise import cosine_similarity

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# model_name = '/home/shidh/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594'
# tokenizer = BertTokenizer.from_pretrained(model_name)
# model = BertModel.from_pretrained(model_name)

print("BERT Model Loaded.")

bertscore = load("/home/shidh/huggingface/bertscore")

df = pd.read_csv("./300_TRANSCRIPT_FINAL.csv")
df_col = ['topic_idx', 'topic', 'question_x', 'type']
df = df[df_col]

ques = df["question_x"].tolist()
q_type = df["type"].tolist()

cleaned_text = sorted(glob("./whisper/data/cleaned_text/*"), key=lambda x: int(x.split("/")[-1].split("_")[0]))

for text in tqdm(cleaned_text):

    pid = text.split("/")[-1].split("_")[0]
    tmp_df = pd.read_csv(text)
    copy_df = tmp_df.copy()

    for i, row in copy_df.iterrows():

        speaker = row["speaker"]
        if speaker == "Participant":
            copy_df.loc[i, "topic_idx"] = int(0)
            copy_df.loc[i, "topic"] = int(0)

        else:
            simliarity = []
            text = row["text"]
            # --- 优化点：批量计算 ---
            # 将当前 text 复制多份，使其长度与 ques 一致
            predictions = [text] * len(ques)
            references = ques

            results = bertscore.compute(
                predictions=predictions,
                references=references,
                lang="en",
                model_type="/home/shidh/huggingface/roberta-large",
                num_layers=17,
                device="cuda:1"  # <--- 关键：指定在 GPU 上运行
            )

            # results["f1"] 现在是一个列表，包含了 text 与所有 ques 的分数
            f1_scores = np.array(results["f1"])
            idx = np.argmax(f1_scores)

            copy_df.loc[i, "topic_idx"] = int(idx)
            copy_df.loc[i, "topic"] = ques[idx]
            copy_df.loc[i, "type"] = q_type[idx]

    copy_df.to_csv("./whisper/data/embed_text/" + pid + "_P.csv", index=False)
