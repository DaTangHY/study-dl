import pandas as pd
from glob import glob
from sklearn.preprocessing import StandardScaler
import numpy as np
from tqdm import tqdm
from transformers import BertTokenizer, BertModel, RobertaTokenizer, RobertaModel
import os
import torch

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("设备: ", device)

os.chdir("../")
print('工作目录: ', os.getcwd())


def main():
    model_name = '/home/shidh/huggingface/roberta-base'
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    model = RobertaModel.from_pretrained(model_name)
    model.to(device)

    print("RoBERTa Model Loaded.")

    data_list = sorted(glob("./whisper/data/embed_text/*"), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    for i in tqdm(data_list):
        id = i.split("/")[-1].split("_")[0]
        print(id)
        os.makedirs(f"./whisper/feature_extraction/text/{id}", exist_ok=True)
        # try:

        df = pd.read_csv(f"./whisper/data/embed_text/{id}_P.csv")

        for i, row in df.iterrows():
            q_id = int(row["topic_idx"])
            # TODO 应该提取被试说话的特征
            # 如果第一行是Participant的发言，那么跳过
            if (i == 0) & (row["speaker"] == "Participant"):
                continue
            # 跳过对Ellie说话特征的提取
            if q_id == 0:
                continue
            # 如果到最后一行则跳过
            if i == df.shape[0] - 1:
                continue

            answer = df.iloc[i + 1]["text"]
            encoded_input = tokenizer(answer, return_tensors='pt', truncation=True, max_length=512)
            # 将输入数据移动到 GPU
            encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
            with torch.no_grad():
                outputs = model(**encoded_input)
                # cls_token = outputs.pooler_output.cpu().numpy().ravel()
                # np.save(f"./whisper/feature_extraction/text/{id}/{q_id}_bert.npy", cls_token)
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy().ravel()
                np.save(f"./whisper/feature_extraction/text/{id}/{q_id}_roberta.npy", features)

        # except Exception as e:
        #     print(f"处理{id}_P.csv时发生异常", e)
        #     np.save(f"./whisper/feature_extraction/text/{id}/{q_id}_bert.npy", np.zeros(768))


if __name__ == '__main__':
    main()
