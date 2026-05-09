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
    df = pd.read_csv(f"../data/agg_text/{pid}_P.csv", encoding='utf-8')

    wav_data, sample_rate = open_wav(data, 16000)

    os.makedirs(f"../data/wav/", exist_ok=True)
    if os.path.exists(f"../data/wav/{id}"):
        pass
    else:
        os.mkdir(f"../data/wav/{id}")

        # df = df.dropna()
        count = 0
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

            start = row["start_time"]
            end = row["stop_time"]
            wav = split_wav(wav_data, sample_rate, start, end)

            sf.write(f"../data/wav/{id}/{count}.wav", wav, 16000)
            count += 1


if __name__ == '__main__':

    total_id = sorted(glob("../data/agg_text/*"), key=lambda x: int(x.split("/")[-1].split("_")[0]))
    for id in tqdm(total_id):
        pid = id.split("/")[-1].split("_")[0]
        # TODO 跳过[451, 458, 480]号被试，因为对话均是Participant，无Ellie
        if int(pid) in [451, 458, 480]:
            continue
        if os.path.exists(f"../data/agg_text/{pid}_P.csv"):
            get_info(f"/home/dingyi/Data/DAIC2017/data/{pid}_P/{pid}_AUDIO.wav")
        else:
            print(f"{pid} does not have transcript")
