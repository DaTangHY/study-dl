# fusionmodel_pytorch.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class CrossTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(CrossTransformerBlock, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

        self.att1 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.att2 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.att_fusion = nn.MultiheadAttention(embed_dim * 2, num_heads, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim * 2, ff_dim * 2),
            nn.GELU(),
            nn.Linear(ff_dim * 2, embed_dim * 2),
        )

        self.layernorm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(embed_dim * 2, eps=1e-6)
        self.layernorm3 = nn.LayerNorm(embed_dim * 2, eps=1e-6)
        self.dropout1 = nn.Dropout(rate)
        self.dropout2 = nn.Dropout(rate)

    def forward(self, inputs1, inputs2):
        # inputs1, inputs2: (batch, seq_len, embed_dim)
        m1, _ = self.att1(inputs1, inputs2, inputs2)
        m1 = self.layernorm1(inputs1 + m1)

        m2, _ = self.att2(inputs2, inputs1, inputs1)
        m2 = self.layernorm1(inputs2 + m2)

        attn_output = torch.cat([m1, m2], dim=2)  # (batch, seq_len, embed_dim*2)
        out, _ = self.att_fusion(attn_output, attn_output, attn_output)
        # out = self.dropout1(out)  # optional, commented in original
        out = self.layernorm2(out + attn_output)
        ffn_output = self.ffn(out)
        # ffn_output = self.dropout2(ffn_output)
        return self.layernorm3(out + ffn_output)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

        self.att = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )
        self.layernorm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.dropout1 = nn.Dropout(rate)
        self.dropout2 = nn.Dropout(rate)

    def forward(self, inputs):
        # inputs: (batch, seq_len, embed_dim)
        attn_output, attn_scores = self.att(inputs, inputs, inputs)
        # attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        # ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output), attn_scores


class PositionEmbedding(nn.Module):
    def __init__(self, maxlen, embed_dim):
        super(PositionEmbedding, self).__init__()
        self.maxlen = maxlen
        self.embed_dim = embed_dim
        self.pos_emb = nn.Embedding(maxlen, embed_dim)
        self.register_buffer('positions', torch.arange(0, maxlen))

    def forward(self, x):
        # x: (batch, seq_len, embed_dim)
        positions = self.pos_emb(self.positions)  # (maxlen, embed_dim)
        positions = positions.unsqueeze(0)        # (1, maxlen, embed_dim)
        return x + positions[:, :x.size(1), :]


class FeatureEmbedding(nn.Module):
    # input shape: (batch_size, seq_len, embed_dim)
    # output shape: (batch_size, seq_len, embed_dim)
    def __init__(self, num_hid):
        super(FeatureEmbedding, self).__init__()
        self.num_hid = num_hid
        self.conv1 = nn.Conv1d(num_hid, num_hid, kernel_size=2, stride=1, padding='same')
        self.conv2 = nn.Conv1d(num_hid, num_hid, kernel_size=3, stride=1, padding='same')
        self.conv3 = nn.Conv1d(num_hid, num_hid, kernel_size=3, stride=1, padding='same')
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, seq_len, num_hid) -> transpose to (batch, num_hid, seq_len)
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        # x = self.relu(self.conv3(x))  # commented in original
        x = x.transpose(1, 2)  # back to (batch, seq_len, num_hid)
        return x


def get_embeddings(x, embed_dim, max_seq_len=None):
    # x is a placeholder for dimension info; we assume x.shape = (batch, seq_len, input_dim)
    # In PyTorch, we just return a module that can be applied to input tensors.
    embedding_layer = FeatureEmbedding(embed_dim)
    # We don't know max_seq_len here; pass it from caller or use x.shape[1]
    seq_len = x.shape[1] if hasattr(x, 'shape') else max_seq_len
    pos_embedding = PositionEmbedding(seq_len, embed_dim)
    return nn.Sequential(embedding_layer, pos_embedding)


def transformer_fusion(MAX_SEQ_LEN, lr=2e-4, loss='binary_crossentropy', dropout=0.5):
    class TransformerFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 8
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), self.embed_dim, MAX_SEQ_LEN)
            self.video_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 272), self.embed_dim, MAX_SEQ_LEN)
            self.audio_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.video_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_tf = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.pool = nn.AdaptiveAvgPool1d(1)  # GlobalAveragePooling1D
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(self.embed_dim * 2, 2)  # cross block output dim = embed_dim*2

        def forward(self, x1, x2):
            x1 = self.audio_embed(x1)
            x2 = self.video_embed(x2)
            x1, _ = self.audio_tf(x1)
            x2, _ = self.video_tf(x2)
            x3 = self.cross_tf(x1, x2)
            # (batch, seq, embed_dim*2) -> (batch, embed_dim*2, seq) -> pool -> (batch, embed_dim*2)
            x3 = x3.transpose(1, 2)
            x3 = self.pool(x3).squeeze(-1)
            x3 = self.dropout(x3)
            x3 = self.fc(x3)
            return F.softmax(x3, dim=1)

    return TransformerFusion()


def transformer_fusion_daic(MAX_SEQ_LEN, lr=2e-4):
    class TransformerFusionDAIC(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 4
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 25), self.embed_dim, MAX_SEQ_LEN)
            self.video_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 136), self.embed_dim, MAX_SEQ_LEN)
            self.audio_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.video_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_tf = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(0.75)
            self.fc = nn.Linear(self.embed_dim * 2, 2)

        def forward(self, x1, x2):
            x1 = self.audio_embed(x1)
            x2 = self.video_embed(x2)
            x1, _ = self.audio_tf(x1)
            x2, _ = self.video_tf(x2)
            x3 = self.cross_tf(x1, x2)
            x3 = x3.transpose(1, 2)
            x3 = self.pool(x3).squeeze(-1)
            x3 = self.dropout(x3)
            x3 = self.fc(x3)
            return F.softmax(x3, dim=1)

    return TransformerFusionDAIC()


def transformer_concat(MAX_SEQ_LEN, lr=2e-4):
    class TransformerConcat(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 8
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), self.embed_dim, MAX_SEQ_LEN)
            self.video_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 272), self.embed_dim, MAX_SEQ_LEN)
            self.text_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 768), self.embed_dim, MAX_SEQ_LEN)
            self.audio_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.video_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.text_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(0.5)
            self.fc = nn.Linear(self.embed_dim * 3, 2)

        def forward(self, x1, x2, x3):
            x1 = self.audio_embed(x1)
            x2 = self.video_embed(x2)
            x3 = self.text_embed(x3)
            x1, _ = self.audio_tf(x1)
            x2, _ = self.video_tf(x2)
            x3, _ = self.text_tf(x3)
            # concat along sequence dimension (axis=1) -> (batch, seq*3, embed_dim)
            x_cat = torch.cat([x1, x2, x3], dim=1)
            x_cat = x_cat.transpose(1, 2)
            x_cat = self.pool(x_cat).squeeze(-1)
            x_cat = self.dropout(x_cat)
            out = self.fc(x_cat)
            return F.softmax(out, dim=1)

    return TransformerConcat()


def cross_transformer_concat(MAX_SEQ_LEN, lr=2e-4):
    class CrossTransformerConcat(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 4
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), self.embed_dim, MAX_SEQ_LEN)
            self.video_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 272), self.embed_dim, MAX_SEQ_LEN)
            self.text_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 768), self.embed_dim, MAX_SEQ_LEN)
            self.cross_av = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_vt = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_ta = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(0.5)
            self.fc = nn.Linear(self.embed_dim * 2 * 3, 2)

        def forward(self, x1, x2, x3):
            x1 = self.audio_embed(x1)
            x2 = self.video_embed(x2)
            x3 = self.text_embed(x3)
            av = self.cross_av(x1, x2)
            av = self.pool(av.transpose(1, 2)).squeeze(-1)
            vt = self.cross_vt(x2, x3)
            vt = self.pool(vt.transpose(1, 2)).squeeze(-1)
            ta = self.cross_ta(x3, x1)
            ta = self.pool(ta.transpose(1, 2)).squeeze(-1)
            cat = torch.cat([av, vt, ta], dim=1)
            cat = self.dropout(cat)
            out = self.fc(cat)
            return F.softmax(out, dim=1)

    return CrossTransformerConcat()


# ... 其余类似函数可根据需要添加，此处省略以保持简洁，主要提供 hique 函数 ...

def hique(MAX_SEQ_LEN, lr=2e-4, loss='binary_crossentropy', dropout=0.5):
    class HiQue(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 4
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), self.embed_dim, MAX_SEQ_LEN)
            self.video_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 272), self.embed_dim, MAX_SEQ_LEN)
            self.text_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 768), self.embed_dim, MAX_SEQ_LEN)

            self.audio_tf1 = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.audio_tf2 = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.video_tf1 = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.video_tf2 = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.text_tf1 = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.text_tf2 = TransformerBlock(self.embed_dim, 1, self.embed_dim)

            self.cross_av = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_at = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_vt = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)

            self.pool = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(self.embed_dim * 2 * 3, 2)

        def forward(self, x1, x2, x3):
            x1 = self.audio_embed(x1)
            x2 = self.video_embed(x2)
            x3 = self.text_embed(x3)

            x1, _ = self.audio_tf1(x1)
            x1, _ = self.audio_tf2(x1)
            x2, _ = self.video_tf1(x2)
            x2, _ = self.video_tf2(x2)
            x3, _ = self.text_tf1(x3)
            x3, _ = self.text_tf2(x3)

            av = self.cross_av(x1, x2)
            av = self.pool(av.transpose(1, 2)).squeeze(-1)
            at = self.cross_at(x1, x3)
            at = self.pool(at.transpose(1, 2)).squeeze(-1)
            vt = self.cross_vt(x2, x3)
            vt = self.pool(vt.transpose(1, 2)).squeeze(-1)

            cat = torch.cat([av, at, vt], dim=1)
            cat = self.dropout(cat)
            out = self.fc(cat)
            return F.softmax(out, dim=1)

    return HiQue()


def audio_model(MAX_SEQ_LEN, lr=2e-4, loss='binary_crossentropy', dropout=0.5):
    class AudioModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), 8, MAX_SEQ_LEN)
            self.tf = TransformerBlock(8, 1, 8)
            self.pool = nn.AdaptiveAvgPool1d(1)
            # self.dropout = nn.Dropout(dropout)  # commented in original
            self.fc = nn.Linear(8, 2)

        def forward(self, x):
            x = self.embed(x)
            x, _ = self.tf(x)
            x = x.transpose(1, 2)
            x = self.pool(x).squeeze(-1)
            # x = self.dropout(x)
            x = self.fc(x)
            return F.softmax(x, dim=1)

    return AudioModel()

def transformer_fusion_at(MAX_SEQ_LEN, lr=2e-4, loss='binary_crossentropy', dropout=0.5):
    """
    PyTorch 版本: 融合音频 (88维) 和文本 (768维)，使用 CrossTransformerBlock。
    原始 TensorFlow 定义位于 fusionmodel.py 的 transformer_fusion_at 函数。
    """
    class TransformerFusionAT(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 8
            self.audio_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 88), self.embed_dim, MAX_SEQ_LEN)
            self.text_embed = get_embeddings(torch.zeros(1, MAX_SEQ_LEN, 768), self.embed_dim, MAX_SEQ_LEN)
            self.audio_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.text_tf = TransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.cross_tf = CrossTransformerBlock(self.embed_dim, 1, self.embed_dim)
            self.pool = nn.AdaptiveAvgPool1d(1)  # GlobalAveragePooling1D
            # self.dropout = nn.Dropout(dropout)  # 原始代码中这行被注释了
            self.fc = nn.Linear(self.embed_dim * 2, 2)  # cross block 输出维度是 embed_dim*2

        def forward(self, audio_input, text_input):
            # 嵌入
            audio_emb = self.audio_embed(audio_input)
            text_emb = self.text_embed(text_input)
            # 单独的 Transformer 编码
            audio_enc, _ = self.audio_tf(audio_emb)
            text_enc, _ = self.text_tf(text_emb)
            # 交叉注意力融合
            fused = self.cross_tf(audio_enc, text_enc)  # (batch, seq, embed_dim*2)
            # 全局平均池化
            fused = fused.transpose(1, 2)               # (batch, embed_dim*2, seq)
            fused = self.pool(fused).squeeze(-1)        # (batch, embed_dim*2)
            # 原始代码中没有 dropout，直接接全连接
            # fused = self.dropout(fused)
            out = self.fc(fused)
            return F.softmax(out, dim=1)

    return TransformerFusionAT()

# ... 其他模型函数类似转换，但不需要全部列举，重点在 hique 训练脚本 ...