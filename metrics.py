from sklearn.metrics import roc_auc_score, log_loss
import numpy as np

def calc_auc_and_logloss(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    auc = roc_auc_score(y_true, y_pred)
    ll = log_loss(y_true, y_pred)
    return auc, ll

def recall_at_k(y_true, y_pred, k=50):
    order = np.argsort(y_pred)[::-1]
    topk = order[:k]
    hits = y_true[topk].sum()
    total_pos = y_true.sum()
    if total_pos == 0:
        return 0
    return hits / total_pos