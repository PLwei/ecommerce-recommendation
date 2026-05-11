import pandas as pd
import matplotlib.pyplot as plt

# 读取数据（请确保路径正确）
df = pd.read_csv('data/raw/tianchi_mobile_recommend_train_user.csv',
                 names=['user_id','item_id','behavior_type','geohash','cat','time'],
                 header=None, skiprows=1)

counts = df['behavior_type'].value_counts().sort_index()
labels_dict = {1:'Click', 2:'Favorite', 3:'Cart', 4:'Purchase'}
labels = [labels_dict[i] for i in counts.index]
sizes = counts.values
colors = ['#66b3ff','#ffcc99','#99ff99','#ff9999']
explode = (0, 0, 0, 0.05)  # 突出购买

plt.figure(figsize=(6,6))
plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
        shadow=False, startangle=140, textprops={'fontsize':11})
plt.title('Fig.3-1 Distribution of User Behavior Types', fontsize=13)
plt.axis('equal')
plt.tight_layout()
plt.savefig('fig3-1_behavior_pie.png', dpi=300)
plt.show()