import numpy as np
import librosa
import soundfile as sf
import pandas as pd
from glob import glob
import os
from tqdm import tqdm


def open_wav(file_name, origin_rate):
    data, rate = librosa.load(file_name, sr=origin_rate)

    return data, rate


def split_wav(data, sample_rate, start, end):
    start = start * sample_rate
    end = end * sample_rate
    start = int(start)
    end = int(end)

    return data[start:end]


def get_info(data):
    # input: wav file 한개
    id = data.split("/")[-1].split("_")[0]
    # 编码需要修改为utf-8，因为原始韩文编码不匹配，转录文本中存在部分中文
    df = pd.read_csv(f"./whisper/data/embed_text/{id}_P.csv", encoding='utf-8')

    wav_data, sample_rate = open_wav(data, 16000)

    if os.path.exists(f"./whisper/data/wav/{id}"):
        pass
    else:
        os.mkdir(f"./whisper/data/wav/{id}")

        # df = df.dropna()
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
            start = float(df.iloc[i + 1]["start"])
            end = float(df.iloc[i + 1]["end"])
            wav = split_wav(wav_data, sample_rate, start, end)

            sf.write(f"./whisper/data/wav/{id}/{q_id}.wav", wav, 16000)


if __name__ == '__main__':

    total_id = sorted(glob("./whisper/data/cleaned_text/*"), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    for id in tqdm(total_id):
        pid = id.split("/")[-1].split("_")[0]
        if os.path.exists(f"./whisper/data/cleaned_text/{pid}_P.csv"):
            get_info(f"/home/dingyi/Data/DAIC2017/data/{pid}_P/{pid}_AUDIO.wav")
        else:
            print(f"{pid} does not have transcript")
