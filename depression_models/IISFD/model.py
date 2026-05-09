import torch
import torch.nn as nn
import torch.nn.functional as F


class IISFD_AlignmentModule(nn.Module):
    def __init__(self, d=64, max_L=85):
        """
        d: 统一投影后的维度 (64)
        max_L: 统一填充后的时序步长
        """
        super(IISFD_AlignmentModule, self).__init__()
        self.d = d
        self.max_L = max_L

        # 原始维度定义
        self.orig_dims = {'text': 768, 'audio': 88, 'visual': 272}

        # 1. 标准化层 (对应原文: normalize the unimodal features)
        # 注意：标准化是在原始维度上进行的，或者在投影后。
        # 按照原文描述顺序，在投影前对原始维度进行 LayerNorm
        self.norm_t = nn.LayerNorm(self.orig_dims['text'])
        self.norm_a = nn.LayerNorm(self.orig_dims['audio'])
        self.norm_v = nn.LayerNorm(self.orig_dims['visual'])

        # 2. 投影层 (Projection Layer): 将不同维度映射到 64 维
        # 使用 Conv1d 捕获局部邻域信息 (kernel_size=3)
        self.proj_t = nn.Conv1d(in_channels=self.orig_dims['text'], out_channels=d, kernel_size=1)
        self.proj_a = nn.Conv1d(in_channels=self.orig_dims['audio'], out_channels=d, kernel_size=3, padding=1)
        self.proj_v = nn.Conv1d(in_channels=self.orig_dims['visual'], out_channels=d, kernel_size=3, padding=1)

    def pad_to_uniform(self, x, target_L):
        """
        将特征填充到统一最大时序步长 (Uniform maximum time step)
        x shape: (Batch, Seq_len, Dim)
        """
        current_L = x.shape[1]
        if current_L < target_L:
            # 在 dim=1 (时间轴) 进行末尾补零
            padding = (0, 0, 0, target_L - current_L)
            x = F.pad(x, padding, "constant", 0)
        else:
            x = x[:, :target_L, :]
        return x

    def forward(self, h_t, h_a, h_v):
        """
        输入维度:
        x_t (文本): [Batch, Seq_t, 768]
        x_a (音频): [Batch, Seq_a, 88]
        x_v (视觉): [Batch, Seq_v, 272]
        """

        # --- Step 1: Pad (填充到统一时序长度) ---
        # h_t = self.pad_to_uniform(x_t, self.max_L)
        # h_a = self.pad_to_uniform(x_a, self.max_L)
        # h_v = self.pad_to_uniform(x_v, self.max_L)

        # --- Step 2: Normalize (标准化) ---
        h_t = self.norm_t(h_t)
        h_a = self.norm_a(h_a)
        h_v = self.norm_v(h_v)

        # --- Step 3: Project (投影到统一 64 维) ---
        # Conv1d 期望输入形状为 [Batch, Channels, Length]
        h_t = self.proj_t(h_t.transpose(1, 2)).transpose(1, 2)  # -> [Batch, max_L, 64]
        h_a = self.proj_a(h_a.transpose(1, 2)).transpose(1, 2)  # -> [Batch, max_L, 64]
        h_v = self.proj_v(h_v.transpose(1, 2)).transpose(1, 2)  # -> [Batch, max_L, 64]

        return h_t, h_a, h_v


# --- 3.5.1 Attention Mechanism (SA & CMA) ---
class MultiHeadAttention(nn.Module):
    """
    通用多头注意力模块，支持 Self-Attention (SA) 和 Cross-Modal Attention (CMA) [cite: 120, 122]
    """

    def __init__(self, d_model=64, n_heads=8):
        super(MultiHeadAttention, self).__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, q_input, k_input, v_input):
        batch, seq_len, d_model = q_input.size()
        # 线性映射并分头 [cite: 120, 123]
        q = self.w_q(q_input).view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k_input).view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v_input).view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled Dot-Product Attention [cite: 121, 126]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v)

        output = output.transpose(1, 2).contiguous().view(batch, -1, d_model)
        return self.fc(output)


# --- 3.5.2 Cross-Modal Fusion Module (CMF) ---
class CMFModule(nn.Module):
    """
    跨模态融合单元：包含 MTE (Cross-Modal) 和 MHSA (Temporal) [cite: 126, 132]
    """

    def __init__(self, d=64):
        super(CMFModule, self).__init__()
        # MTE 模块中的双向 CMA [cite: 129, 130]
        self.mhcma_mn = MultiHeadAttention(d)
        self.mhcma_nm = MultiHeadAttention(d)

        # 时序依赖捕获 MHSA [cite: 127, 129]
        self.mhsa = MultiHeadAttention(d)

        self.ln = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.ReLU(),
            nn.Linear(d * 4, d)
        )

    def forward(self, Hm, Hn):
        # 1. MHCMA (Cross-Modal Attention) [cite: 130, 132]
        H_n_m = self.mhcma_nm(self.ln(Hm), self.ln(Hn), self.ln(Hn)) + Hm
        H_m_n = self.mhcma_mn(self.ln(Hn), self.ln(Hm), self.ln(Hm)) + Hn

        # 2. 特征融合 (Concatenation or Addition) [cite: 129]
        # 注：原文 Eq.6 描述为融合后经过 MHSA
        H_fused = H_n_m + H_m_n

        # 3. MHSA & FFN [cite: 129, 132]
        H_prime = self.mhsa(self.ln(H_fused), self.ln(H_fused), self.ln(H_fused)) + H_fused
        out = self.ffn(self.ln(H_prime)) + H_prime
        return out


# --- 3.4 Feature Decomposition & 3.6 Task ---
class IISFD_Model(nn.Module):
    def __init__(self, d=64):
        super(IISFD_Model, self).__init__()

        # 3.4 特征分解层 (MLP with Sigmoid)
        # Modality-common Encoder (共享参数 theta_C)
        self.common_mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.Sigmoid()
        )
        # Modality-specific Encoders (独立参数 theta_S) [cite: 111, 114]
        self.spec_a = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.Sigmoid())
        self.spec_v = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.Sigmoid())
        self.spec_t = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.Sigmoid())

        # 3.5.2 MFM 层次化融合结构 [cite: 136, 139]
        self.cmf_av = CMFModule(d)  # 融合音频与视觉 (细粒度) [cite: 133, 135]
        self.cmf_specific = CMFModule(d)  # 融合 (A,V) 与 文本特定特征 [cite: 136, 139]
        self.cmf_final = CMFModule(d)  # 最终融合 Specific 与 Common [cite: 139]

        # 3.6.1 单模态重构解码器 [cite: 145, 146]
        self.recon_a = nn.Linear(d * 2, d)
        self.recon_v = nn.Linear(d * 2, d)
        self.recon_t = nn.Linear(d * 2, d)

        # 3.6.2 抑郁检测解码器 [cite: 147, 149]
        self.classifier = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(),
            nn.Linear(d // 2, 2)  # [Non-depression, Depression]
        )

    def forward(self, Ha, Hv, Ht):
        # --- 3.4 Decompose Feature Representation ---
        Ca, Cv, Ct = self.common_mlp(Ha), self.common_mlp(Hv), self.common_mlp(Ht)
        Sa, Sv, St = self.spec_a(Ha), self.spec_v(Hv), self.spec_t(Ht)

        # --- 3.6.1 Unimodal Reconstruction (用于计算 Loss) ---
        Ua = self.recon_a(torch.cat([Ca, Sa], dim=-1))
        Uv = self.recon_v(torch.cat([Cv, Sv], dim=-1))
        Ut = self.recon_t(torch.cat([Ct, St], dim=-1))

        # --- 3.5.2 Multimodal Fusion Module (MFM) ---
        # 1. 融合音视频特定特征 [cite: 135, 139]
        S_av = self.cmf_av(Sa, Sv)
        # 2. 加入文本特定特征 [cite: 136, 139]
        S_avt = self.cmf_specific(S_av, St)
        # 3. 拼接所有公共特征 [cite: 139]
        C_avt = Ca + Cv + Ct  # 或原文符号表示的融合方式
        # 4. Specific 与 Common 的最终交互 [cite: 139, 140]
        M_final = self.cmf_final(S_avt, C_avt)

        # --- 3.6.2 MDD Task ---
        # 池化 (通常取首位或均值) 并分类 [cite: 147, 149]
        logits = self.classifier(M_final.mean(dim=1))

        return logits, (Ua, Uv, Ut), (Ca, Cv, Ct, Sa, Sv, St)


if __name__ == '__main__':
    # model = IISFD_Model()
    # h_a = torch.randn((8, 85, 64))
    # h_v = torch.randn((8, 85, 64))
    # h_t = torch.randn((8, 85, 64))
    # outputs = model(h_a, h_v, h_t)

    # 验证代码
    batch_size = 8
    max_seq = 200

    # 模拟输入
    text_in = torch.randn(batch_size, 50, 768)  # 文本原始50帧
    audio_in = torch.randn(batch_size, 150, 88)  # 音频原始150帧
    visual_in = torch.randn(batch_size, 120, 272)  # 视觉原始120帧

    model = IISFD_AlignmentModule(d=64, max_L=max_seq)
    ht, ha, hv = model(text_in, audio_in, visual_in)

    print(f"文本对齐后形状: {ht.shape}")  # torch.Size([8, 200, 64])
    print(f"音频对齐后形状: {ha.shape}")  # torch.Size([8, 200, 64])
    print(f"视觉对齐后形状: {hv.shape}")  # torch.Size([8, 200, 64])
