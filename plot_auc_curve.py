import matplotlib.pyplot as plt
import numpy as np

# 数据
epochs = list(range(1, 11))
ctr_auc = [0.5000, 0.5000, 0.6479, 0.6870, 0.6971, 0.7029, 0.7172, 0.7168, 0.7147, 0.7226]
cvr_auc = [0.6390, 0.6391, 0.6512, 0.6692, 0.6730, 0.6762, 0.6895, 0.6851, 0.6814, 0.6859]

plt.figure(figsize=(8, 5))
plt.plot(epochs, ctr_auc, 'o-', color='#2B6EB0', linewidth=2, markersize=6, label='CTR AUC')
plt.plot(epochs, cvr_auc, 's--', color='#E07B39', linewidth=2, markersize=6, label='CVR AUC')

# 标注最佳点
plt.annotate(f'{ctr_auc[6]:.4f}', xy=(7, ctr_auc[6]), xytext=(8, ctr_auc[6]+0.01),
             arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9, color='#2B6EB0')
plt.annotate(f'{cvr_auc[6]:.4f}', xy=(7, cvr_auc[6]), xytext=(8, cvr_auc[6]-0.01),
             arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9, color='#E07B39')

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('AUC', fontsize=12)
plt.title('Fig.5-1 Training AUC Curves on Validation Set', fontsize=13)
plt.xticks(epochs)
plt.ylim(0.48, 0.75)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('fig5-1_auc_curve.png', dpi=300)
plt.show()