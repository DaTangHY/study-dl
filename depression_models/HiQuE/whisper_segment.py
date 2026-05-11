import whisper
from glob import glob
import pandas as pd
from tqdm import tqdm

model = whisper.load_model("/home/shidh/whisper/base.pt")


def split_sentence(text):
    text = text.replace('"', '')
    sentences = text.split('?')

    sentences = [s.replace('"', '') for s in sentences]
    return sentences


# sorted是排序函数，key指定排序规则，例如sorted([-3,1,5,2], key=lambda x: x**2)，按照所排序数字的平方大小排序
# glob是文件操作库，用于正则查找文件夹. 例如glob("/home/shidh/project/*")可以将project目录下所有文件夹返回为一个列表
dataset_path = "/home/dingyi/Data/DAIC2017/data/*/"
# 由于data下有文件也有文件夹，所以用.../*/只筛选出文件夹，且x.split("/")[-1]同步修改为x.split("/")[-2]
p_id = sorted(glob(dataset_path), key=lambda x: int(x.split("/")[-2].split("_")[0]))
for p in tqdm(p_id):
    id = p.split("/")[-2].split("_")[0]
    result = model.transcribe(p + f"{id}_AUDIO.wav")

    col = ['start', 'end', 'text']
    df = pd.DataFrame(columns=col)

    for i in range(len(result["segments"])):
        df.loc[i] = [result["segments"][i]['start'], result["segments"][i]['end'], result["segments"][i]['text']]

    df.to_csv(f"./whisper/segment/{id}_P.csv", index=False)

    # post processing / if Question : Ellie alse Participant

    for i, row in df.iterrows():
        if row["text"].endswith("?"):
            df.loc[i, "speaker"] = "Ellie"

        else:
            df.loc[i, "speaker"] = "Participant"

    df.to_csv(f"./whisper/data/text/{id}_P.csv", index=False)

