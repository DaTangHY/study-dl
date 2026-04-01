"""
bert掩码填充测试
"""
from transformers import BertForMaskedLM, BertTokenizer
import torch

model_name = '/home/shidh/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594'
model = BertForMaskedLM.from_pretrained(model_name)
tokenizer = BertTokenizer.from_pretrained(model_name)

# text = "The cat [MASK] on the mat."
# bert对大小写不敏感，但对拼写错误的单词异常敏感
text = "we can go to the bank to withdraw some [MASK]."
inputs = tokenizer(text, return_tensors='pt')

with torch.no_grad():
    outputs = model(**inputs)

# inputs["input_ids"]的shape是(1,13)
mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
logits = outputs.logits[0, mask_token_index]  # logits是一个张量
probs = torch.softmax(logits, dim=-1)

top_k = 5
top_indices = torch.topk(probs, top_k, dim=-1).indices[0].tolist()
top_tokens = tokenizer.convert_ids_to_tokens(top_indices)
top_probs = torch.topk(probs, top_k, dim=-1).values[0].tolist()

for token, prob in zip(top_tokens, top_probs):
    print(f"  {token}: {prob:.4f}")
