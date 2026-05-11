import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import gc
from config import *

MIN_USER_ACTIONS = 5
MIN_ITEM_ACTIONS = 5
NEG_SAMPLE_RATIO = 1

os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1. 读取原始数据
print("1. 分块读取原始数据...")
columns = ['user_id', 'item_id', 'behavior_type', 'user_geohash', 'item_category', 'time']
chunks = []
for chunk in pd.read_csv(RAW_DATA_PATH, names=columns, header=None, skiprows=1, 
                         low_memory=False, chunksize=500000):
    chunk.drop(columns=['user_geohash'], inplace=True)
    chunk.dropna(subset=['user_id', 'item_id', 'time'], inplace=True)
    chunk['time'] = pd.to_datetime(chunk['time'], format='%Y-%m-%d %H')
    chunks.append(chunk)
    del chunk
    gc.collect()
df = pd.concat(chunks, ignore_index=True)
del chunks
gc.collect()
print(f"原始数据量: {len(df)}")

# 2. 行为类型编码 (0:点击,1:收藏,2:加购,3:购买)
df['btype'] = df['behavior_type'] - 1

# 3. 过滤低频用户和商品
print("2. 过滤低频用户和商品...")
user_counts = df['user_id'].value_counts()
item_counts = df['item_id'].value_counts()
valid_users = user_counts[user_counts >= MIN_USER_ACTIONS].index
valid_items = item_counts[item_counts >= MIN_ITEM_ACTIONS].index
df = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
df.reset_index(drop=True, inplace=True)
print(f"过滤后: {len(df)} 条, 用户: {df['user_id'].nunique()}, 商品: {df['item_id'].nunique()}")

# 4. ID编码
print("3. ID编码...")
le_user = LabelEncoder()
le_item = LabelEncoder()
le_category = LabelEncoder()
df['user_idx'] = le_user.fit_transform(df['user_id'])
df['item_idx'] = le_item.fit_transform(df['item_id'])
df['category_idx'] = le_category.fit_transform(df['item_category'])
user_num = df['user_idx'].nunique()
item_num = df['item_idx'].nunique()
category_num = df['category_idx'].nunique()
print(f"编码后: 用户{user_num}, 商品{item_num}, 类别{category_num}")

with open(f'{PROCESSED_DIR}/le_user.pkl', 'wb') as f:
    pickle.dump(le_user, f)
with open(f'{PROCESSED_DIR}/le_item.pkl', 'wb') as f:
    pickle.dump(le_item, f)
with open(f'{PROCESSED_DIR}/le_category.pkl', 'wb') as f:
    pickle.dump(le_category, f)

# 5. 划分数据集
print("4. 划分训练/验证/测试集...")
df = df.sort_values('time')
n = len(df)
train_end = int(n * 0.8)
val_end = int(n * 0.9)
train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()
print(f"训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")

# 6. 构造标签
print("5. 构造标签...")
train_df['ctr_label'] = 1
val_df['ctr_label'] = 1
test_df['ctr_label'] = 1
train_df['cvr_label'] = (train_df['behavior_type'] == 4).astype(int)
val_df['cvr_label'] = (val_df['behavior_type'] == 4).astype(int)
test_df['cvr_label'] = (test_df['behavior_type'] == 4).astype(int)

# 7. 构建行为序列
print("6. 构建用户行为序列...")
def build_sequences(group, max_len):
    group = group.sort_values('time')
    items = group['item_idx'].tolist()
    btypes = group['btype'].tolist()
    if len(items) > max_len:
        items = items[-max_len:]
        btypes = btypes[-max_len:]
        seq_len = max_len
    else:
        seq_len = len(items)
    pad_len = max_len - len(items)
    items = [0] * pad_len + items
    btypes = [0] * pad_len + btypes
    return pd.Series({'seq_items': items, 'seq_btypes': btypes, 'seq_len': seq_len})

seq_df = train_df.groupby('user_idx').apply(lambda x: build_sequences(x, MAX_SEQ_LEN)).reset_index()
seq_df.to_pickle(f'{PROCESSED_DIR}/user_seq.pkl')

# 8. CTR负采样
# ======================== 8. CTR负采样（训练/验证/测试都做） ========================
print("7. CTR负采样...")
np.random.seed(42)
all_items = set(df['item_idx'].unique())
user_all_pos_items = df.groupby('user_idx')['item_idx'].apply(set).to_dict()

def add_neg_samples(orig_df, user_pos_dict, all_items, neg_ratio=1):
    """为给定DataFrame添加负样本"""
    neg_samples = []
    for user, group in orig_df.groupby('user_idx'):
        pos_set = user_pos_dict.get(user, set())
        neg_cand = list(all_items - pos_set)
        n_neg = min(int(len(group) * neg_ratio), len(neg_cand))
        if n_neg > 0:
            sampled = np.random.choice(list(neg_cand), size=n_neg, replace=False)
            for neg_item in sampled:
                neg_samples.append({
                    'user_idx': user,
                    'item_idx': neg_item,
                    'category_idx': 0,
                    'btype': 0,
                    'ctr_label': 0,
                    'cvr_label': 0,
                    'time': None,
                    'behavior_type': 0
                })
    neg_df = pd.DataFrame(neg_samples)
    return pd.concat([orig_df, neg_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

train_df = add_neg_samples(train_df, user_all_pos_items, all_items)
val_df = add_neg_samples(val_df, user_all_pos_items, all_items)
test_df = add_neg_samples(test_df, user_all_pos_items, all_items)

print(f"负采样后 训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")

# 9. 保存数据
print("8. 保存数据...")
train_df.to_pickle(f'{PROCESSED_DIR}/train.pkl')
val_df.to_pickle(f'{PROCESSED_DIR}/val.pkl')
test_df.to_pickle(f'{PROCESSED_DIR}/test.pkl')

stats = {'user_num': user_num, 'item_num': item_num, 'category_num': category_num}
with open(f'{PROCESSED_DIR}/stats.pkl', 'wb') as f:
    pickle.dump(stats, f)

print("预处理完成！")