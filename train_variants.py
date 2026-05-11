import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import pickle
import pandas as pd
from model.model import RecModel
from model.variants import ModelNoAttn, ModelNoTransformer, ModelNoMMoE
from utils.dataset import RecDataset
from utils.metrics import calc_auc_and_logloss
from config import *
import os
from tqdm import tqdm
import argparse

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--variant', type=str, default='full',
                    choices=['full', 'no_attn', 'no_trans', 'no_mmoe'],
                    help='选择要训练的模型变体')
args = parser.parse_args()
variant = args.variant
print(f"训练变体: {variant}")

# 加载数据
with open(f'{PROCESSED_DIR}/stats.pkl', 'rb') as f:
    stats = pickle.load(f)
user_num = stats['user_num'] + 1   # 包括 padding
item_num = stats['item_num'] + 1

train_df = pd.read_pickle(f'{PROCESSED_DIR}/train.pkl')
val_df = pd.read_pickle(f'{PROCESSED_DIR}/val.pkl')
seq_df = pd.read_pickle(f'{PROCESSED_DIR}/user_seq.pkl')

train_dataset = RecDataset(train_df, seq_df, MAX_SEQ_LEN)
val_dataset = RecDataset(val_df, seq_df, MAX_SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 根据变体选择模型
if variant == 'full':
    model = RecModel(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                     NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT)
elif variant == 'no_attn':
    model = ModelNoAttn(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                        NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT)
elif variant == 'no_trans':
    model = ModelNoTransformer(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                               NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT)
elif variant == 'no_mmoe':
    model = ModelNoMMoE(user_num, item_num, EMBED_DIM, MAX_SEQ_LEN,
                        NUM_HEADS, NUM_LAYERS, NUM_EXPERTS, DROPOUT)

model = model.to(DEVICE)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

# 为每个变体创建独立的日志和 checkpoint 路径
log_dir = f'./logs/{variant}'
checkpoint_dir = './checkpoints'
os.makedirs(log_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)
writer = SummaryWriter(log_dir)

best_avg_auc = 0
checkpoint_path = f'{checkpoint_dir}/best_{variant}.pth'

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc=f'[{variant}] Epoch {epoch+1}'):
        user_id = batch['user_id'].to(DEVICE)
        target_item = batch['target_item'].to(DEVICE)
        seq_items = batch['seq_items'].to(DEVICE)
        seq_btypes = batch['seq_btypes'].to(DEVICE)
        seq_len = batch['seq_len'].to(DEVICE)
        ctr_label = batch['ctr_label'].unsqueeze(1).to(DEVICE)
        cvr_label = batch['cvr_label'].unsqueeze(1).to(DEVICE)

        ctr_pred, cvr_pred = model(user_id, target_item, seq_items, seq_btypes, seq_len)
        loss = criterion(ctr_pred, ctr_label) + 0.5 * criterion(cvr_pred, cvr_label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    writer.add_scalar('Loss/train', avg_loss, epoch)

    # 验证
    model.eval()
    ctr_trues, ctr_preds = [], []
    cvr_trues, cvr_preds = [], []
    with torch.no_grad():
        for batch in val_loader:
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

    ctr_auc, ctr_ll = calc_auc_and_logloss(ctr_trues, ctr_preds)
    cvr_auc, cvr_ll = calc_auc_and_logloss(cvr_trues, cvr_preds)
    writer.add_scalar('AUC/CTR_val', ctr_auc, epoch)
    writer.add_scalar('AUC/CVR_val', cvr_auc, epoch)
    print(f'[{variant}] Epoch {epoch+1}: Loss={avg_loss:.4f}, CTR AUC={ctr_auc:.4f}, CVR AUC={cvr_auc:.4f}')

    avg_auc = (ctr_auc + cvr_auc) / 2
    if avg_auc > best_avg_auc:
        best_avg_auc = avg_auc
        torch.save(model.state_dict(), checkpoint_path)
        print(f'  保存最佳模型到 {checkpoint_path} (avg AUC: {best_avg_auc:.4f})')

    scheduler.step()

writer.close()
print(f'[{variant}] 训练完成，最佳平均AUC: {best_avg_auc:.4f}')