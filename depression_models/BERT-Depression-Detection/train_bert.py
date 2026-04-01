import pandas as pd
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import os

# 由于cuda0满了，所以需要切换为cuda2
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# load dataset
# load_dataset加载本地文件时，虽然第一个参数名称为path，但意义为指明文件类型
ds = load_dataset('csv', data_files='depression_dataset_reddit_twitter.csv')
ds_split = ds['train'].train_test_split(test_size=0.2, seed=42)
train_dataset = ds_split['train']
test_dataset = ds_split['test']

print('Label distribution in the dataset:')
print(train_dataset.to_pandas()['is_depression'].value_counts())

# load model
model_name = '/home/shidh/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name,  num_labels=2)


# split dataset
def tokenize(batch):
    # batch 结构：
    # {
    #     'clean_text': ['text1', 'text2', 'text3', ...],
    #     'is_depression': [0, 1, 0, ...]
    # }
    return tokenizer(batch["clean_text"], padding="max_length", truncation=True, max_length=128)


# Hugging Face datasets库中map函数，map函数的返回值会被合并（merge）到原数据集中，而不是替换整个数据集
train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.rename_column("is_depression", "labels")
test_dataset = test_dataset.rename_column("is_depression", "labels")

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# train
# TrainingArguments可用于快速搭建训练流程，避免pytorch的复杂过程
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1.5e-5,
    per_device_train_batch_size=20,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
    load_best_model_at_end=True,
    logging_dir="./logs",
    fp16=True,
    push_to_hub=False
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {'accuracy': accuracy_score(labels, predictions)}


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

trainer.train()

model.save_pretrained("./bert_depression_model")
tokenizer.save_pretrained("./bert_depression_model")
