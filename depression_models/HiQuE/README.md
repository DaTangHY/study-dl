## 执行步骤
### 步骤1-4：数据预处理
需要`conda activate whisper`在whisper环境下执行
``` shell
# 步骤 1：使用 Whisper 转录音频并标注说话人（Ellie = 提问者）
python whisper_segment.py
 
# 步骤 2：聚合连续的同说话人语句
python preprocess.py
 
# 步骤 3：将 WAV 文件分割为独立的问答片段
python split_wav.py
 
# 步骤 4：通过 BERTScore 将访谈者问题映射到 85 个预定义主题
python similarity.py
```
在步骤4中，需要创建300_TRANSCRIPT_FINAL.csv文件，该文件内容源自HiQuE的Table5以及Topic Modeling Based Multi-modal Depression Detection一文的Table1，其中问题“what do you do to relax”和“can you give me an example of that”的topic缺失，是我自己补充的
### 步骤 5：特征提取
参考论文4.4.2节，视觉特征使用extract_visual_new.py提取
## 问题
### 1. 365_P.csv文件读取错误
/home/shidh/project/study-dl/depression_models/HiQuE/whisper/data/cleaned_text/365_P.csv文件中部分语音被转录为中文，导致split_wav.py的如下代码报错

`UnicodeDecodeError: 'cp949' codec can't decode byte 0xf0 in position 242: illegal multibyte sequence`

将编码修改为utf-8后报错消失
```python
df = pd.read_csv(f"./whisper/data/cleaned_text/{id}_P.csv", encoding='cp949')
```
**可以观察到文本转录的质量比较差**

### 2.同一被试不同模态的切片数不一致
TODO 同一个被试的切片数应该是一致的，当前是不一致的，例如300的VAT各模态切片数分别为17,58,24

### 3.模型训练出现nan
通过debug定位到每轮的第13个batch出现问题，使用脚本csv_find_err.py发现错误

发现地雷文件！ID: 430, 文件: 70.csv ，所有列均为空。

根本原因是70.wav切出来是0秒的

### 4.文件结构
```text
HiQuE/
├── README.md                          │
├── code/                              # ★ 主流水线 — 按顺序运行
│   ├── whisper_segment.py             # 步骤 1：Whisper 转录 + 说话人标注，按照问句区分提问人 /text
│   ├── preprocess.py                  # 步骤 2：按说话人聚合语句，将说话人的连续多句话聚合为一句话 /clean_text P300共57段
│   ├── split_wav.py                   # 步骤 3：将音频按照2中聚合后的结果分割为问答片段 /wav P300共57段
│   ├── similarity.py                  # 步骤 4：基于 BERTScore 的问题到主题映射 /embed_text P300共57段
│   │
│   ├── feature_extraction/
│   │   ├── extract_audio.py           # 步骤 5a：OpenSMILE eGeMAPSv02 音频特征 /feature_extraction/audio P300共57段
│   │   ├── extract_visual.py          # 步骤 5b：VGG16 视觉特征 /feature_extraction/video/ P300共16段，应当是topic_idx ∈ [0, 85]
│   │   ├── extract_bert.py            # 步骤 5c：BERT CLS token 文本嵌入 /feature_extraction/text/ P300共23段，应当是topic_idx ∈ [0, 85]，应该是被试的话
│   │   └── feature.sh                 # 按顺序运行所有 5a–5c 的 Shell 脚本
│   │
│   ├── fusionmodel.py                 # 模型架构定义
│   └── hique.py                       # ★ 步骤 6：训练和评估入口
│
└── embedding/                         # 嵌入编码器对比工具
    ├── bart.py                        # BART 编码器实验
    ├── bert.py                        # BERT 编码器实验
    ├── codeLlama.py                   # CodeLlama 编码器实验
    ├── glove.py                       # GloVe 编码器实验
    └── roberta.py                     # RoBERTa 编码器实验

```


## 实验
### 1.分析类别不平衡对模型的影响
参考原文中3.1节解决类别不平衡的方法，在训练集上用随机掩码方法生成抑郁样本，最终训练集上共141个样本，抑郁样本为72个，非抑郁样本为69个