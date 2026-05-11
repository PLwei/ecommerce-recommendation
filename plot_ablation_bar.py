import matplotlib.pyplot as plt
import numpy as np

variants = ['Full', 'w/o Attn', 'w/o Trans', 'w/o MMoE']
ctr = [0.6882, 0.6859, 0.6873, 0.6942]
cvr = [0.6513, 0.6564, 0.6522, 0.6628]

x = np.arange(len(variants))
width = 0.32

plt.figure(figsize=(7, 5))
plt.bar(x - width/2, ctr, width, color='#2B6EB0', edgecolor='white', label='CTR AUC')
plt.bar(x + width/2, cvr, width, color='#E07B39', edgecolor='white', label='CVR AUC')

for i in range(len(variants)):
    plt.text(x[i] - width/2, ctr[i] + 0.001, f'{ctr[i]:.4f}', ha='center', va='bottom', fontsize=8)
    plt.text(x[i] + width/2, cvr[i] + 0.001, f'{cvr[i]:.4f}', ha='center', va='bottom', fontsize=8)

plt.xlabel('Model Variant', fontsize=12)
plt.ylabel('AUC', fontsize=12)
plt.title('Fig.5-2 Ablation Study Results', fontsize=13)
plt.xticks(x, variants)
plt.ylim(0.64, 0.71)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('fig5-2_ablation_bar.png', dpi=300)
plt.show()