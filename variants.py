import torch
import torch.nn as nn
from model.model import RecModel
from config import EMBED_DIM, MAX_SEQ_LEN

class ModelNoAttn(RecModel):
    """去掉注意力机制，改用平均池化"""
    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)

        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        # 平均池化代替注意力
        sum_emb = (seq_emb * mask.unsqueeze(-1).float()).sum(dim=1)
        attn_out = sum_emb / seq_len.unsqueeze(-1).float().clamp(min=1)

        trans_out = self.transformer_enc(seq_emb, mask)

        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        feat_ctr, feat_cvr = self.mmoe(concat_feat)
        return self.tower_ctr(feat_ctr), self.tower_cvr(feat_cvr)


class ModelNoTransformer(RecModel):
    """去掉Transformer，用平均池化代替序列编码"""
    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)

        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        attn_out = self.attn_pool(seq_emb, item_vec, mask)

        # 平均池化代替Transformer
        sum_emb = (seq_emb * mask.unsqueeze(-1).float()).sum(dim=1)
        trans_out = sum_emb / seq_len.unsqueeze(-1).float().clamp(min=1)

        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        feat_ctr, feat_cvr = self.mmoe(concat_feat)
        return self.tower_ctr(feat_ctr), self.tower_cvr(feat_cvr)


class ModelNoMMoE(RecModel):
    """去掉MMoE，改为共享双塔"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 用简单的共享全连接输出两个logits
        self.shared_tower = nn.Sequential(
            nn.Linear(EMBED_DIM * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Sigmoid()
        )

    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)

        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        attn_out = self.attn_pool(seq_emb, item_vec, mask)
        trans_out = self.transformer_enc(seq_emb, mask)

        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        preds = self.shared_tower(concat_feat)   # [B, 2]
        return preds[:, 0:1], preds[:, 1:2]