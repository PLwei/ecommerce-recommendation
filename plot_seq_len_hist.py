import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/raw/tianchi_mobile_recommend_train_user.csv',
                 names=['user_id','item_id','behavior_type','geohash','cat','time'],
                 header=None, skiprows=1)

seq_len = df.groupby('user_id').size()

plt.figure(figsize=(8,5))
plt.hist(seq_len.clip(upper=200), bins=50, color='#2B6EB0', edgecolor='white')
plt.xlabel('Sequence Length', fontsize=12)
plt.ylabel('Number of Users', fontsize=12)
plt.title('Fig.3-2 User Behavior Sequence Length Distribution', fontsize=13)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('fig3-2_seq_len_hist.png', dpi=300)
plt.show()