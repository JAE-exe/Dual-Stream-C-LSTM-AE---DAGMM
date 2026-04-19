from sklearn.metrics import roc_auc_score

def compute_auc(scores, labels):
    return roc_auc_score(labels, scores)