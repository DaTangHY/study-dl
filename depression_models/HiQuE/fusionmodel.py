import torch
import torch.nn as nn
import torch.nn.functional as F


# --- 基础组件 ---

class FeatureEmbedding(nn.Module):
    """
    对应原代码中的 Conv1D 嵌入层。
    注意：Keras 的 'same' padding 在 PyTorch 中需要手动计算或使用 padding=kernel_size//2
    """

    def __init__(self, input_dim, num_hid):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, num_hid, kernel_size=2, stride=1, padding=1)  # approx same
        self.conv2 = nn.Conv1d(num_hid, num_hid, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # x shape: (batch, seq_len, feat_dim) -> 转为 (batch, feat_dim, seq_len) 给 Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = x[:, :, :-1]  # 修正由于 kernel_size=2 产生的 padding 偏移
        x = F.relu(self.conv2(x))
        return x.transpose(1, 2)  # 返回 (batch, seq_len, num_hid)


class PositionEmbedding(nn.Module):
    def __init__(self, maxlen, embed_dim, rate=0.2):
        super().__init__()
        self.pos_emb = nn.Embedding(maxlen, embed_dim)
        self.register_buffer("positions", torch.arange(maxlen))
        self.dropout = nn.Dropout(rate)

    def forward(self, x):
        # x shape: (batch, seq_len, embed_dim)
        pos = self.pos_emb(self.positions)
        x = x + pos
        return self.dropout(x + pos)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.6):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(rate),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(rate)
        )
        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.layernorm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(rate)

    def forward(self, x):
        # Self-attention
        attn_output, attn_scores = self.att(x, x, x)
        out1 = self.layernorm1(x + attn_output)
        # FFN
        ffn_output = self.ffn(out1)
        return self.layernorm2(out1 + ffn_output), attn_scores


class CrossTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att1 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.att2 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        # 融合后的维度是 embed_dim * 2 (因为 concat)
        self.att_fusion = nn.MultiheadAttention(embed_dim * 2, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim * 2, ff_dim * 2),
            nn.GELU(),
            nn.Linear(ff_dim * 2, embed_dim * 2)
        )
        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.layernorm2 = nn.LayerNorm(embed_dim * 2)
        self.layernorm3 = nn.LayerNorm(embed_dim * 2)

    def forward(self, inputs1, inputs2):
        # Cross Attention 1 (Q=in1, K=V=in2)
        m1, _ = self.att1(inputs1, inputs2, inputs2)
        m1 = self.layernorm1(inputs1 + m1)

        # Cross Attention 2 (Q=in2, K=V=in1)
        m2, _ = self.att2(inputs2, inputs1, inputs1)
        m2 = self.layernorm1(inputs2 + m2)

        # paper中仅采用拼接
        attn_output = torch.cat([m1, m2], dim=2)
        out, _ = self.att_fusion(attn_output, attn_output, attn_output)
        out = self.layernorm2(out + attn_output)

        ffn_output = self.ffn(out)
        return self.layernorm3(out + ffn_output)
        # ffn_output = self.ffn(attn_output)
        # return self.layernorm3(attn_output + ffn_output)


# --- 单模态模型 (Unimodal Models) ---

class UnimodalModel(nn.Module):
    """
    通用单模态模型类，对应原代码中 audio_model, visual_model, text_model 的逻辑。
    """

    def __init__(self, input_dim, max_seq_len, embed_dim=8, num_heads=1, ff_dim=8, dropout=0.5):
        super().__init__()
        # 1. Embedding 层 (使用已有的 Feature + Position Embedding)
        self.embedding = nn.Sequential(
            FeatureEmbedding(input_dim, embed_dim),
            PositionEmbedding(max_seq_len, embed_dim)
        )

        # 2. Transformer Block
        self.transformer = TransformerBlock(embed_dim, num_heads, ff_dim)

        # 3. 分类器
        # 原代码中使用 GlobalAveragePooling1D 对应 PyTorch 的 .mean(dim=1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 2)
        )

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.transformer(x)
        # Global Average Pooling 1D
        x = x.mean(dim=1)
        logits = self.classifier(x)
        return logits


# --- 封装函数 (保持原有接口风格) ---

def audio_model(MAX_SEQ_LEN, lr=2e-4, dropout=0.5):
    """音频单模态模型 (输入维度: 88)"""
    return UnimodalModel(input_dim=88, max_seq_len=MAX_SEQ_LEN, embed_dim=8, dropout=dropout)


def visual_model(MAX_SEQ_LEN, lr=2e-4, dropout=0.5):
    """视觉单模态模型 (输入维度: 272)"""
    return UnimodalModel(input_dim=272, max_seq_len=MAX_SEQ_LEN, embed_dim=8, dropout=dropout)


def text_model(MAX_SEQ_LEN, lr=2e-4, dropout=0.5):
    """文本单模态模型 (输入维度: 768)"""
    return UnimodalModel(input_dim=768, max_seq_len=MAX_SEQ_LEN, embed_dim=8, dropout=dropout)


# --- 双模态模型 (Bimodal Models) ---

class Bimodal_AV(nn.Module):
    def __init__(self, max_seq_len, audio_dim=88, video_dim=272, embed_dim=4, dropout=0.5):
        super().__init__()
        # 1. 嵌入层
        self.audio_emb = nn.Sequential(FeatureEmbedding(audio_dim, embed_dim),
                                       PositionEmbedding(max_seq_len, embed_dim))
        self.video_emb = nn.Sequential(FeatureEmbedding(video_dim, embed_dim),
                                       PositionEmbedding(max_seq_len, embed_dim))

        # 2. 问句感知模块 (模态内 Transformer)
        self.audio_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])
        self.video_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])

        # 3. 跨模态交互 (仅 A-V)
        self.cross_av = CrossTransformerBlock(embed_dim, 1, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim * 2, 2)  # CrossBlock输出为embed_dim*2

    def forward(self, audio, video):
        a = self.audio_emb(audio)
        v = self.video_emb(video)
        for block in self.audio_trans: a, _ = block(a)
        for block in self.video_trans: v, _ = block(v)

        # 跨模态融合与 GAP
        x_av = self.cross_av(a, v).mean(dim=1)
        return self.classifier(self.dropout(x_av))


class Bimodal_AT(nn.Module):
    def __init__(self, max_seq_len, audio_dim=88, text_dim=768, embed_dim=4, dropout=0.5):
        super().__init__()
        # 1. 嵌入层
        self.audio_emb = nn.Sequential(FeatureEmbedding(audio_dim, embed_dim),
                                       PositionEmbedding(max_seq_len, embed_dim))
        self.text_emb = nn.Sequential(FeatureEmbedding(text_dim, embed_dim), PositionEmbedding(max_seq_len, embed_dim))

        # 2. 问句感知模块
        self.audio_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])
        self.text_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])

        # 3. 跨模态交互 (仅 A-T)
        self.cross_at = CrossTransformerBlock(embed_dim, 1, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim * 2, 2)

    def forward(self, audio, text):
        a = self.audio_emb(audio)
        t = self.text_emb(text)
        for block in self.audio_trans: a, _ = block(a)
        for block in self.text_trans:  t, _ = block(t)

        x_at = self.cross_at(a, t).mean(dim=1)
        return self.classifier(self.dropout(x_at))


class Bimodal_VT(nn.Module):
    def __init__(self, max_seq_len, video_dim=272, text_dim=768, embed_dim=4, dropout=0.5):
        super().__init__()
        # 1. 嵌入层
        self.video_emb = nn.Sequential(FeatureEmbedding(video_dim, embed_dim),
                                       PositionEmbedding(max_seq_len, embed_dim))
        self.text_emb = nn.Sequential(FeatureEmbedding(text_dim, embed_dim), PositionEmbedding(max_seq_len, embed_dim))

        # 2. 问句感知模块
        self.video_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])
        self.text_trans = nn.ModuleList([TransformerBlock(embed_dim, 1, embed_dim) for _ in range(2)])

        # 3. 跨模态交互 (仅 V-T)
        self.cross_vt = CrossTransformerBlock(embed_dim, 1, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim * 2, 2)

    def forward(self, video, text):
        v = self.video_emb(video)
        t = self.text_emb(text)
        for block in self.video_trans: v, _ = block(v)
        for block in self.text_trans:  t, _ = block(t)

        x_vt = self.cross_vt(v, t).mean(dim=1)
        return self.classifier(self.dropout(x_vt))

# --- baseline ---


class BiLSTMFusion(nn.Module):
    def __init__(self, max_seq_len, x1_dim=88, x2_dim=272, x3_dim=768, hidden_dim=32, dropout=0.5):
        super(BiLSTMFusion, self).__init__()
        # PyTorch 中 Bidirectional LSTM 输出维度是 hidden_dim * 2
        self.lstm1 = nn.LSTM(x1_dim, hidden_dim, num_layers=3, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(x2_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.lstm3 = nn.LSTM(x3_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)

        # 每个 BiLSTM 输出 2 * hidden_dim，三个模态拼接后为 6 * hidden_dim
        combined_dim = hidden_dim * 2 * 3

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x1, x2, x3):
        # x shape: (batch, seq_len, feat_dim)
        # LSTM 返回: (output, (h_n, c_n))
        # h_n shape: (num_layers * num_directions, batch, hidden_size)
        _, (h1, _) = self.lstm1(x1)
        _, (h2, _) = self.lstm2(x2)
        _, (h3, _) = self.lstm3(x3)

        # 提取双向的最后隐藏状态并拼接
        # h[0] 是正向最后状态, h[1] 是反向最后状态
        x1_out = torch.cat([h1[0], h1[1]], dim=1)
        x2_out = torch.cat([h2[0], h2[1]], dim=1)
        x3_out = torch.cat([h3[0], h3[1]], dim=1)

        # 融合与分类
        x = torch.cat([x1_out, x2_out, x3_out], dim=1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class Conv1dFusion(nn.Module):
    def __init__(self, max_seq_len, x1_dim=88, x2_dim=272, num_filters=8, dropout=0.5):
        super(Conv1dFusion, self).__init__()

        # X1 卷积路径
        self.conv1_x1 = nn.Conv1d(x1_dim, num_filters, kernel_size=2, stride=2)
        self.conv2_x1 = nn.Conv1d(num_filters, num_filters, kernel_size=3, stride=2)

        # X2 卷积路径
        self.conv1_x2 = nn.Conv1d(x2_dim, num_filters, kernel_size=2, stride=2)
        self.conv2_x2 = nn.Conv1d(num_filters, num_filters, kernel_size=3, stride=2)

        # 计算 Flatten 后的维度
        # 在 Keras 中 Conv1D 的维度计算较为复杂，以下为模拟计算或动态获取
        # 假设输入长度经过两次卷积后的剩余长度为 L_out
        self.dropout = nn.Dropout(dropout)

        # 占位分类器，将在第一次 forward 时通过输入推断维度或根据 MAX_SEQ_LEN 预计算
        self.classifier = None
        self.num_filters = num_filters

    def _get_conv_output(self, x1, x2):
        # 转换维度: (B, S, F) -> (B, F, S)
        x1 = x1.transpose(1, 2)
        x2 = x2.transpose(1, 2)

        x1 = torch.relu(self.conv1_x1(x1))
        x1 = torch.relu(self.conv2_x1(x1))

        x2 = torch.relu(self.conv1_x2(x2))
        x2 = torch.relu(self.conv2_x2(x2))

        # Flatten: (B, F, S_new) -> (B, F * S_new)
        x1 = torch.flatten(x1, 1)
        x2 = torch.flatten(x2, 1)
        return torch.cat([x1, x2], dim=1)

    def forward(self, x1, x2):
        combined = self._get_conv_output(x1, x2)

        # 动态初始化分类层（适配 PyTorch 风格）
        if self.classifier is None:
            self.classifier = nn.Linear(combined.size(1), 2).to(combined.device)

        x = self.dropout(combined)
        return self.classifier(x)

# --- 核心模型 (HIQUE) ---

class HIQUEMoldel(nn.Module):
    """
    对应原代码中的 hique 函数逻辑
    """

    def __init__(self, max_seq_len, num_hid=4, dropout=0.5):
        super().__init__()
        # Embeddings
        self.audio_emb = nn.Sequential(FeatureEmbedding(88, 4), PositionEmbedding(max_seq_len, 4))
        self.video_emb = nn.Sequential(FeatureEmbedding(272, 4), PositionEmbedding(max_seq_len, 4))
        self.text_emb = nn.Sequential(FeatureEmbedding(768, 4), PositionEmbedding(max_seq_len, 4))

        # Transformer Blocks (2 layers each)
        self.audio_trans = nn.ModuleList([TransformerBlock(4, 1, 4) for _ in range(2)])
        self.video_trans = nn.ModuleList([TransformerBlock(4, 1, 4) for _ in range(2)])
        self.text_trans = nn.ModuleList([TransformerBlock(4, 1, 4) for _ in range(2)])

        # Cross Transformers
        self.cross_av = CrossTransformerBlock(4, 1, 4)
        self.cross_at = CrossTransformerBlock(4, 1, 4)
        self.cross_vt = CrossTransformerBlock(4, 1, 4)

        # 输入是三个分支拼接后的维度 (num_hid*2 * 3)，输出是3个权值
        self.weight_generator = nn.Sequential(
            nn.Linear(num_hid * 2 * 3, 12),
            nn.ReLU(),
            nn.Linear(12, 3),
            nn.Softmax(dim=-1)  # 保证每个样本的三个权重相加为1
        )

        self.dropout = nn.Dropout(dropout)
        # concat(av, at, vt) -> 8+8+8 = 24 dims
        self.classifier = nn.Linear(24, 2)

    def forward(self, audio, video, text):
        # 1. Embedding
        a = self.audio_emb(audio)
        v = self.video_emb(video)
        t = self.text_emb(text)

        # 2. Sequential Transformers
        for block in self.audio_trans: a, _ = block(a)
        for block in self.video_trans: v, _ = block(v)
        for block in self.text_trans:  t, _ = block(t)

        # 3. Cross Attention Fusion
        x_av = self.cross_av(a, v).mean(dim=1)  # GlobalAveragePooling1D
        x_at = self.cross_at(a, t).mean(dim=1)
        x_vt = self.cross_vt(v, t).mean(dim=1)

        combined = torch.cat([x_av, x_at, x_vt], dim=-1)
        # ====================== 【计算样本级权重】 ======================
        # weights shape: (batch_size, 3)
        weights = self.weight_generator(combined)
        # 将权重分配给对应的样本分支 (利用广播机制)
        # weights[:, 0:1] 取出的是 (batch_size, 1)
        x_av_weighted = x_av * weights[:, 0:1]
        x_at_weighted = x_at * weights[:, 1:2]
        x_vt_weighted = x_vt * weights[:, 2:3]
        # ==============================================================

        # 4. Final Output
        x = torch.cat([x_av_weighted, x_at_weighted, x_vt_weighted], dim=-1)
        # paper中采用加和方式
        # x = x_av + x_at + x_vt
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits, x, weights


# --- 辅助函数 ---

def get_hique_model(max_seq_len, lr=2e-4, dropout=0.5):
    model = HIQUEMoldel(max_seq_len, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()  # PyTorch 的 CrossEntropyLoss 对应 CategoricalCrossentropy
    return model, optimizer, criterion