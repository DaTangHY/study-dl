"""
使用bert生成批量文本的表征向量
"""

from transformers import BertTokenizer, BertModel

model_name = '/home/shidh/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594'

tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)

text = 'this is one sentence'
# 分词，并采用编码表示，并在句首添加[CLS]，句尾添加[SEP]，结果为[ 101, 2023, 2003, 2028, 6251,  102]
input = tokenizer(text, return_tensors='pt')
# 仅进行分词，结果为['this', 'is', 'one', 'sentence']
tokens = tokenizer.tokenize(text)
# **将字典的键值对解包为关键字参数传递给函数
output = model(**input)

# BERT的[CLS]向量是BERT模型在输入序列开头添加的特殊标记（[CLS]）对应的输出向量，被设计为全句语义的聚合表示，常用于句子级任务
cls_embedding = output.last_hidden_state[:, 0, :]
print('单个文本', cls_embedding.shape)

# BERT对句子批量处理
texts = [
    "This is the first text.",
    "Here is another example sentence.",
    "BERT can process multiple texts at once."
]

# to have batched tensors with the same length. 需要设置padding或者truncation为true
inputs = tokenizer(texts, return_tensors='pt', padding=True)
outputs = model(**inputs)
cls_embeddings = outputs.last_hidden_state[:, 0, :]
print(f'多段文本', cls_embeddings.shape)
