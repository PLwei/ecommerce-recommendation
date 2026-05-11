import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AttentionPooling(nn.Module):
    """注意力加权池化"""
    def __init__(self, embed_dim):
        super().__init__()
        self.att_fc = nn.Linear(embed_dim * 3, 1)

    def forward(self, seq_emb, target_emb, mask):
        T = seq_emb.size(1)
        target_emb = target_emb.unsqueeze(1).repeat(1, T, 1)
        cat = torch.cat([seq_emb, target_emb, seq_emb * target_emb], dim=-1)
        score = self.att_fc(cat).squeeze(-1)
        score[~mask] = -1e9
        attn_w = F.softmax(score, dim=-1)
        output = torch.bmm(attn_w.unsqueeze(1), seq_emb).squeeze(1)
        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=4, num_layers=1, dropout=0.1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                                   batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, seq_emb, mask):
        seq_emb = self.pos_encoder(seq_emb)
        output = self.transformer(seq_emb, src_key_padding_mask=~mask)
        seq_lens = mask.sum(dim=1) - 1
        batch_idx = torch.arange(output.size(0), device=output.device)
        last_out = output[batch_idx, seq_lens]
        return last_out

class MMoE(nn.Module):
    def __init__(self, input_dim, num_experts=3, expert_hidden=128, output_dim=64):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, expert_hidden), nn.ReLU(),
                          nn.Linear(expert_hidden, output_dim))
            for _ in range(num_experts)
        ])
        self.gate_ctr = nn.Linear(input_dim, num_experts)
        self.gate_cvr = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        expert_outs = [expert(x) for expert in self.experts]
        expert_outs = torch.stack(expert_outs, dim=1)  # [B, n, out_dim]
        gate_ctr = F.softmax(self.gate_ctr(x), dim=-1).unsqueeze(1)
        gate_cvr = F.softmax(self.gate_cvr(x), dim=-1).unsqueeze(1)
        feat_ctr = torch.bmm(gate_ctr, expert_outs).squeeze(1)
        feat_cvr = torch.bmm(gate_cvr, expert_outs).squeeze(1)
        return feat_ctr, feat_cvr