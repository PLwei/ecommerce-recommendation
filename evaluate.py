import torch
import torch.nn as nn
from model.model import RecModel
from utils.dataset import RecDataset
from utils.metrics import calc_auc_and_logloss
from config import *
from torch.utils.data import DataLoader
import pickle
import pandas as pd

with open(f'{PROCESSED_DIR}/stats.pkl', 'rb') as f:
    stats = pickle.load(f)
user_num = stats['user_num'] + 1
item_num = stats['item_num'] + 1

test_df = pd.read_pickle(f'{PROCESSED_DIR}/test.pkl')
seq_df = pd.read_pickle(f'{PROCESSED_DIR}/user_seq.pkl')
test_dataset = RecDataset(test_df, seq_df, MAX_SEQ_LEN)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

def evaluate(model):
    model.eval()
    ctr_trues, ctr_preds = [], []
    cvr_trues, cvr_preds = [], []
    with torch.no_grad():
        for batch in test_loader:
            user_id = batch['user_id'].to(DEVICE)
            target_item = batch['target_item'].to(DEVICE)
            seq_items = batch['seq_items'].to(DEVICE)
            seq_btypes = batch['seq_btypes'].to(DEVICE)
            seq_len = batch['seq_len'].to(DEVICE)
            ctr_label = batch['ctr_label'].cpu().numpy()
            cvr_label = batch['cvr_label'].cpu().numpy()

            ctr_pred, cvr_pred = model(user_id, target_item, seq_items, seq_btypes, seq_len)
            ctr_trues.extend(ctr_label)
            ctr_preds.extend(ctr_pred.cpu().numpy().squeeze())
            cvr_trues.extend(cvr_label)
            cvr_preds.extend(cvr_pred.cpu().numpy().squeeze())

    ctr_auc, _ = calc_auc_and_logloss(ctr_trues, ctr_preds)
    cvr_auc, _ = calc_auc_and_logloss(cvr_trues, cvr_preds)
    return ctr_auc, cvr_auc

# 1. 完整模型
print("=" * 40)
print("完整模型")
model = RecModel(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                 NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT).to(DEVICE)
model.load_state_dict(torch.load('./checkpoints/best_model.pth'))
ctr, cvr = evaluate(model)
print(f"CTR AUC: {ctr:.4f}, CVR AUC: {cvr:.4f}")

# 2. 去掉注意力（平均池化）
print("=" * 40)
print("去掉注意力")
class ModelNoAttn(RecModel):
    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)
        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        sum_emb = (seq_emb * mask.unsqueeze(-1).float()).sum(dim=1)
        attn_out = sum_emb / seq_len.unsqueeze(-1).float().clamp(min=1)
        trans_out = self.transformer_enc(seq_emb, mask)
        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        feat_ctr, feat_cvr = self.mmoe(concat_feat)
        return self.tower_ctr(feat_ctr), self.tower_cvr(feat_cvr)

model_noatt = ModelNoAttn(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                          NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT).to(DEVICE)
model_noatt.load_state_dict(torch.load('./checkpoints/best_model.pth'), strict=False)
ctr, cvr = evaluate(model_noatt)
print(f"CTR AUC: {ctr:.4f}, CVR AUC: {cvr:.4f}")

# 3. 去掉Transformer（平均池化代替）
print("=" * 40)
print("去掉Transformer")
class ModelNoTransformer(RecModel):
    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)
        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        attn_out = self.attn_pool(seq_emb, item_vec, mask)
        sum_emb = (seq_emb * mask.unsqueeze(-1).float()).sum(dim=1)
        trans_out = sum_emb / seq_len.unsqueeze(-1).float().clamp(min=1)
        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        feat_ctr, feat_cvr = self.mmoe(concat_feat)
        return self.tower_ctr(feat_ctr), self.tower_cvr(feat_cvr)

model_notrans = ModelNoTransformer(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                                   NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT).to(DEVICE)
model_notrans.load_state_dict(torch.load('./checkpoints/best_model.pth'), strict=False)
ctr, cvr = evaluate(model_notrans)
print(f"CTR AUC: {ctr:.4f}, CVR AUC: {cvr:.4f}")

# 4. 去掉MMoE（共享双塔）
print("=" * 40)
print("去掉MMoE")
class ModelNoMMoE(RecModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_tower = nn.Sequential(
            nn.Linear(EMBED_DIM * 4, 32), nn.ReLU(), nn.Linear(32, 2), nn.Sigmoid()
        )
    def forward(self, user_id, target_item, seq_items, seq_btypes, seq_len):
        user_vec = self.user_emb(user_id)
        item_vec = self.item_emb(target_item)
        seq_emb = self.item_emb(seq_items) + self.type_emb(seq_btypes)
        mask = torch.arange(self.max_seq_len).unsqueeze(0).to(seq_len.device) < seq_len.unsqueeze(1)
        attn_out = self.attn_pool(seq_emb, item_vec, mask)
        trans_out = self.transformer_enc(seq_emb, mask)
        concat_feat = torch.cat([user_vec, item_vec, attn_out, trans_out], dim=-1)
        preds = self.shared_tower(concat_feat)
        return preds[:, 0:1], preds[:, 1:2]

model_nommoe = ModelNoMMoE(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                           NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT).to(DEVICE)
model_nommoe.load_state_dict(torch.load('./checkpoints/best_model.pth'), strict=False)
ctr, cvr = evaluate(model_nommoe)
print(f"CTR AUC: {ctr:.4f}, CVR AUC: {cvr:.4f}")

print("=" * 40)
print("消融实验完成")