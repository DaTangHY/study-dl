import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class CMDCDataset(Dataset):
    def __init__(self, data_root, subject_info_path, folds_config,
                 fold=0, is_train=True, mode='question',
                 modal_types=['text', 'audio', 'video']):
        """
        CMDC数据集 PyTorch Dataset (内存缓存 + 真实多模态解析精简版)
        """
        self.data_root = data_root
        self.folds_config = folds_config
        self.fold = fold
        self.is_train = is_train
        self.mode = mode
        self.modal_types = modal_types

        # 1. 建立 被试ID -> 标签、视频可用性 映射
        self.subject_labels, self.subject_video_status = self._load_subject_info(subject_info_path)

        # 2. 一次性将全量数据加载至内存缓存中,优先寻找已经加载好的
        self.global_cache_path = '/home/shidh/dataset/cmdc/global_cache.pt'
        if os.path.exists(self.global_cache_path):
            self.global_cache = torch.load("/home/shidh/dataset/cmdc/global_cache.pt", weights_only=False)
        else:
            self.global_cache = {}
            self._preload_all_data_to_cache()
            torch.save(self.global_cache, "/home/shidh/dataset/cmdc/global_cache.pt")

        # 3. 根据当前 Fold 的 range 范围和模态可用性，动态提取和过滤样本
        self.samples = self._build_samples_from_cache()

    def _load_subject_info(self, path):
        """静态解析 SubjectInfo.xlsx 建立映射"""
        df = pd.read_excel(path)
        labels_dict = {}
        video_status_dict = {}

        for _, row in df.iterrows():
            sub_id = str(row.iloc[0]).strip()
            labels_dict[sub_id] = 1 if sub_id.startswith('MDD') else 0
            # 依据准确的列名 VideoAvailabe 提取视频可用性
            video_status_dict[sub_id] = int(row['VideoAvailabe'])

        return labels_dict, video_status_dict

    def _preload_all_data_to_cache(self):
        """精准提取真实文件特征入内存"""
        print("正在解析并预加载全量多模态特征至内存缓存中...")

        for sub_id, label in self.subject_labels.items():
            sub_dir = os.path.join(self.data_root, sub_id)
            if not os.path.exists(sub_dir):
                continue

            self.global_cache[sub_id] = {
                'label': label,
                'has_video': self.subject_video_status.get(sub_id, 0),
                'questions': {}
            }

            # 扫描该被试下所有的 Q1 ~ Q12 音频文件作为该题存在的基准
            audio_files = glob.glob(os.path.join(sub_dir, "Q*.wav.csv"))
            for fpath in audio_files:
                q_id = os.path.basename(fpath).split('.')[0]
                # 避免"/usr/data/zhanghb/CMDC_Dataset/data/HC17/Q5-.wav.csv"触发bug

                # 需要在这里提前校验目标音频视频文本模态数据是否存在
                q_data = {}
                if 'text' in self.modal_types:
                    csv_path = os.path.join(sub_dir, f"vector_{q_id}.csv")
                    if not os.path.exists(csv_path):
                        q_id = q_id.replace('-', '')
                        csv_path = os.path.join(sub_dir, f"vector_{q_id}.csv")
                    if not os.path.exists(csv_path):
                        print(f'{q_id}缺少vector_{q_id}.csv文件，跳过{q_id}')
                        continue
                    q_data['text'] = self._load_bert_embedding(csv_path)

                if 'audio' in self.modal_types:
                    csv_path = os.path.join(sub_dir, f"{q_id}.wav.csv")
                    if not os.path.exists(csv_path):
                        print(f'{q_id}缺少{q_id}.wav.csv文件，跳过{q_id}')
                        continue
                    q_data['audio'] = self._load_egemaps_feature(csv_path)

                if 'video' in self.modal_types and self.global_cache[sub_id]['has_video'] == 1:
                    csv_path = os.path.join(sub_dir, f"{q_id}.csv")
                    if not os.path.exists(csv_path):
                        print(f'{q_id}缺少{q_id}.csv文件，跳过{q_id}')
                        continue
                    q_data['video'] = self._load_openface_feature(csv_path)

                self.global_cache[sub_id]['questions'][q_id] = q_data

            print(f"{sub_dir}加载完成")
        print(f"预加载完成！已成功缓存 {len(self.global_cache)} 个被试的解析特征。")

    def _load_bert_embedding(self, csv_path):
        """单行无表头的纯数值 BERT 向量 (1, 768)"""
        df = pd.read_csv(csv_path, header=None)
        return torch.tensor(df.values.astype(np.float32), dtype=torch.float32)

    def _load_egemaps_feature(self, csv_path):
        """ARFF 格式 eGeMAPS 专属音频特征 (1, 88)"""
        data_line_idx = 0
        with open(csv_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if line.strip().startswith('@data'):
                    data_line_idx = idx + 1
                    break
        df = pd.read_csv(csv_path, skiprows=data_line_idx, header=None)
        numeric_feats = df.iloc[:, 1:-1].values.astype(np.float32)
        return torch.tensor(numeric_feats, dtype=torch.float32)

    def _load_openface_feature(self, csv_path):
        """带有帧序列的有表头 OpenFace 视觉时序特征 (帧数, 维度)"""
        df = pd.read_csv(csv_path)
        feats = df.select_dtypes(include=[np.number]).values.astype(np.float32)
        return torch.tensor(feats, dtype=torch.float32)

    def _build_samples_from_cache(self):
        """整合五折下标范围与视频可用性，动态切片"""
        current_fold_cfg = self.folds_config[self.fold]
        mdd_range = current_fold_cfg["train_mdd"] if self.is_train else current_fold_cfg["test_mdd"]
        hc_range = current_fold_cfg["train_hc"] if self.is_train else current_fold_cfg["test_hc"]

        active_subjects = [f"MDD{idx:02d}" for idx in mdd_range] + [f"HC{idx:02d}" for idx in hc_range]

        samples_list = []
        for sub_id in active_subjects:
            if sub_id not in self.global_cache:
                continue
            sub_cache = self.global_cache[sub_id]

            # 若多模态指定需要视频，而该被试没有录制视频，则在二分类中严格剔除
            if 'video' in self.modal_types and sub_cache['has_video'] == 0:
                continue

            if self.mode == 'question':
                # 问题级样本粒度
                for q_id, q_data in sub_cache['questions'].items():
                    samples_list.append({
                        'subject_id': sub_id,
                        'question_id': q_id,
                        'label': sub_cache['label'],
                        **q_data
                    })
            elif self.mode == 'subject':
                # 保留被试级样本粒度 (打包单人所有问题 Q1~Q12)
                samples_list.append({
                    'subject_id': sub_id,
                    'label': sub_cache['label'],
                    'questions': sub_cache['questions']  # 包含完整的全题字典
                })
        return samples_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        data_dict = {
            'subject_id': sample['subject_id'],
            'label': torch.tensor(sample['label'], dtype=torch.long)
        }

        if self.mode == 'question':
            data_dict['question_id'] = sample['question_id']
            for modal in self.modal_types:
                if modal in sample:
                    data_dict[modal] = sample[modal]
        elif self.mode == 'subject':
            # 还原被试级模式输出：直接将某人该折被激活动态模态的所有问题打包回传
            data_dict['questions'] = sample['questions']

        return data_dict


# --- 动态填充 Collate Function (处理不等长帧打包) ---
def cmdc_collate_fn(batch):
    result = {}
    result['subject_id'] = [sample['subject_id'] for sample in batch]
    result['label'] = torch.stack([sample['label'] for sample in batch])

    # 如果是被试级大样本（字典嵌套），不进行强制时序 padding，直接返回列表由模型处理
    if 'questions' in batch[0]:
        result['questions'] = [sample['questions'] for sample in batch]
        return result

    if 'question_id' in batch[0]:
        result['question_id'] = [sample['question_id'] for sample in batch]

    if 'text' in batch[0]:
        result['text'] = torch.stack([sample['text'] for sample in batch]).squeeze(1)

    if 'audio' in batch[0]:
        result['audio'] = torch.stack([sample['audio'] for sample in batch]).squeeze(1)

    if 'video' in batch[0]:
        video_feats = [sample['video'] for sample in batch]
        video_dims = video_feats[0].shape[-1]
        max_video_len = max([f.shape[0] for f in video_feats])

        padded_video = torch.zeros(len(batch), max_video_len, video_dims)
        video_mask = torch.zeros(len(batch), max_video_len, dtype=torch.float32)

        for i, feat in enumerate(video_feats):
            l = feat.shape[0]
            padded_video[i, :l, :] = feat
            video_mask[i, :l] = 1.0

        result['video'] = padded_video
        result['video_mask'] = video_mask

    return result



# --- main函数测试区 ---
if __name__ == '__main__':
    # 模拟官方 5 折硬编码字典
    MY_FOLDS = [
        {"train_mdd": range(1, 21), "train_hc": range(1, 41), "test_mdd": range(21, 27), "test_hc": range(41, 53)},
        {"train_mdd": range(7, 27), "train_hc": range(13, 53), "test_mdd": range(1, 7), "test_hc": range(1, 13)},
        {"train_mdd": list(range(13, 27)) + list(range(1, 7)), "train_hc": list(range(25, 53)) + list(range(1, 13)),
         "test_mdd": range(7, 12), "test_hc": range(13, 25)},
        {"train_mdd": list(range(19, 27)) + list(range(1, 13)), "train_hc": list(range(34, 53)) + list(range(1, 25)),
         "test_mdd": range(13, 19), "test_hc": range(25, 37)},
        {"train_mdd": list(range(25, 27)) + list(range(1, 19)), "train_hc": list(range(49, 53)) + list(range(1, 37)),
         "test_mdd": range(19, 25), "test_hc": range(37, 49)},
    ]

    # ⚠️ 请确保您环境中的以下路径正确，这里为单文件执行环境模拟示例
    DATA_ROOT = "/usr/data/zhanghb/CMDC_Dataset/data"
    INFO_XLSX = "/usr/data/zhanghb/CMDC_Dataset/SubjectInfo.xlsx"

    # ------------------ 测试 1: 问题级 (mode='question') 多模态 ------------------
    print("\n--- [测试一] 开始初始化问题级第0折多模态训练集 ---")
    dataset_q = CMDCDataset(
        data_root=DATA_ROOT, subject_info_path=INFO_XLSX, folds_config=MY_FOLDS,
        fold=0, is_train=True, mode='question', modal_types=['text', 'audio', 'video']
    )
    loader_q = DataLoader(dataset_q, batch_size=4, shuffle=True, collate_fn=cmdc_collate_fn)

    print(f"问题级样本总数: {len(dataset_q)}")
    for batch in loader_q:
        print(">> 问题级 Batch 载入成功:")
        print("   被试 ID 列表:", batch['subject_id'])
        print("   问题 ID 列表:", batch['question_id'])
        print("   标签 Tensor 形状:", batch['label'].shape)
        print("   BERT 文本向量形状:", batch['text'].shape)  # (4, 768)
        print("   eGeMAPS 音频功能特征:", batch['audio'].shape)  # (4, 88)
        print("   OpenFace 视觉填充形状:", batch['video'].shape)  # (4, Max_Frames, Visual_Dim)
        print("   视觉有效 Frame 掩码:", batch['video_mask'].shape)
        break

    # ------------------ 测试 2: 被试级 (mode='subject') 双模态 ------------------
    print("\n--- [测试二] 开始初始化被试级第1折双模态训练集 ---")
    dataset_s = CMDCDataset(
        data_root=DATA_ROOT, subject_info_path=INFO_XLSX, folds_config=MY_FOLDS,
        fold=1, is_train=True, mode='subject', modal_types=['text', 'audio']
    )
    loader_s = DataLoader(dataset_s, batch_size=2, shuffle=True, collate_fn=cmdc_collate_fn)

    print(f"被试级样本总数: {len(dataset_s)}")
    for batch in loader_s:
        print(">> 被试级 Batch 载入成功:")
        print("   被试 ID 列表:", batch['subject_id'])
        print("   标签 Tensor 形状:", batch['label'].shape)
        # 被试级返回单人所有题目的全量复合字典列表
        print("   首个被试的可用题数:", len(batch['questions'][0].keys()))
        print("   首个被试 Q1 题的音频特征形状:", batch['questions'][0]['Q1']['audio'].shape)
        break