import os
import time
from glob import glob
import numpy as np
import pandas as pd
# import audb
import audiofile
import opensmile
from tqdm import tqdm

smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)

print('工作目录: ', os.getcwd())

data = sorted(glob("../data/wav/*"))

for file in tqdm(data):

    file_data = sorted(glob(f"{file}/*.wav"))
    id = file.split('/')[-1].split('.')[0]

    os.makedirs(f"../data/extraction/audio", exist_ok=True)

    features = []
    for file_split in file_data:
        signal, sampling_rate = audiofile.read(
            file=file_split,
            always_2d=True,
        )

        data = smile.process_signal(
            signal=signal,
            sampling_rate=sampling_rate,
        )
        features.extend(data.values)
    np.save(f"../data/extraction/audio/{id}_a.npy", np.array(features))
