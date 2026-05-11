import torch
import torch.nn as nn
from model.layers import AttentionPooling, TransformerEncoder, MMoE

class RecModel(nn.Module):
    def __init__(self, user_num, item_num, embed_dim=64, max_seq_len=50,
                 num_heads=4, num_layers=1, num_experts=3, dropout=0.1):
        super().__init__()
        self.user_emb = nn.Embedding(user_num, embed_dim, padding_idx=0)
        self.item_emb = nn.Embedding(item_num, embed_dim, padding_idx=0)
        self.type_emb = nn.Embedding(4, embed_dim)
        self.attn_pool = AttentionPooling(embed_dim)
        self.transformer_enc = TransformerEncoder(embed_dim, num_heads, num_layers, dropout)
        self.mmoe = MMoE(input_dim=embed_dim * 4, num_experts=num_experts,
                         expert_hidden=128, output_dim=64)
        self.tower_ctr = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid()
        )
        self.tower_cvr = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid()
        )
        self.max_seq_len = max_seq_len

    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)

        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)

        attn_out = self.attn_pool(seq_emb, item_vec, mask)
        trans_out = self.transformer_enc(seq_emb, mask)

        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        feat_ctr, feat_cvr = self.mmoe(concat_feat)

        ctr_pred = self.tower_ctr(feat_ctr)
        cvr_pred = self.tower_cvr(feat_cvr)
        return ctr_pred, cvr_pred