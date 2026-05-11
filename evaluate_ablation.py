import torch
import torch.nn as nn
from model.model import RecModel
from model.variants import ModelNoAttn, ModelNoTransformer, ModelNoMMoE
from utils.dataset import RecDataset
from utils.metrics import calc_auc_and_logloss
from config import *
from torch.utils.data import DataLoader
import pickle
import pandas as pd

# 加载测试数据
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

variants = ['full', 'no_attn', 'no_trans', 'no_mmoe']
model_classes = {
    'full': RecModel,
    'no_attn': ModelNoAttn,
    'no_trans': ModelNoTransformer,
    'no_mmoe': ModelNoMMoE
}

print("=" * 60)
print(f"{'变体':<20}{'CTR AUC':<12}{'CVR AUC':<12}")
print("-" * 60)

results = {}
for var in variants:
    checkpoint_path = f'./checkpoints/best_{var}.pth'
    model = model_classes[var](user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                               NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path))
    ctr, cvr = evaluate(model)
    results[var] = (ctr, cvr)
    print(f"{var:<20}{ctr:<12.4f}{cvr:<12.4f}")

print("=" * 60)
print("消融实验完成！请将以上结果填入论文表格。")