import numpy as np

def fuse(Eh, El, mode="max", alpha=0.5):
    if mode == "max":
        return np.maximum(Eh, El)
    return alpha * Eh + (1 - alpha) * El