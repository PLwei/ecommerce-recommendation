import torch
from torch.utils.data import Dataset

class RecDataset(Dataset):
    def __init__(self, df, seq_df, max_seq_len=50):
        self.df = df.reset_index(drop=True)
        self.seq_dict = seq_df.set_index('user_idx').to_dict('index')
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        user_idx = row['user_idx']
        target_item = row['item_idx']
        ctr_label = row['ctr_label']
        cvr_label = row['cvr_label']

        seq_info = self.seq_dict.get(user_idx)
        if seq_info is None:
            seq_items = torch.zeros(self.max_seq_len, dtype=torch.long)
            seq_btypes = torch.zeros(self.max_seq_len, dtype=torch.long)
            seq_len = torch.tensor(0, dtype=torch.long)
        else:
            seq_items = torch.tensor(seq_info['seq_items'], dtype=torch.long)
            seq_btypes = torch.tensor(seq_info['seq_btypes'], dtype=torch.long)
            seq_len = torch.tensor(seq_info['seq_len'], dtype=torch.long)

        return {
            'user_id': torch.tensor(user_idx, dtype=torch.long),
            'target_item': torch.tensor(target_item, dtype=torch.long),
            'seq_items': seq_items,
            'seq_btypes': seq_btypes,
            'seq_len': seq_len,
            'ctr_label': torch.tensor(ctr_label, dtype=torch.float),
            'cvr_label': torch.tensor(cvr_label, dtype=torch.float)
        }