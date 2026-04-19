import numpy as np

def temporal_pooling(err, mode="topk", k_ratio=0.1):
    """
    err: (num_patches,)
    """
    if len(err) == 0:
        return 0.0

    if mode == "mean":
        return err.mean()

    if mode == "p95":
        return np.percentile(err, 95)

    if mode == "mean_std":
        return err.mean() + err.std()

    if mode == "topk":
        k = max(1, int(len(err) * k_ratio))
        return np.mean(np.sort(err)[-k:])

    raise ValueError("Unknown pooling mode")