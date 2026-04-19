import os
import torch
import numpy as np
import pandas as pd

from models.clstm_ae import CLSTMAE
from utils.audio import extract_mel_patches
from utils.pooling import temporal_pooling
from utils.metrics import compute_auc
from sklearn.metrics import average_precision_score, roc_curve

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMAL = ["Normal"]

model = CLSTMAE().to(DEVICE)
model.load_state_dict(torch.load("heart_ae.pth", weights_only=True))
model.eval()

df = pd.read_csv("data/HS.csv")

scores, labels = [], []

for _, row in df.iterrows():
    wav = row["Heart Sound ID"]
    if not wav.endswith(".wav"):
        wav += ".wav"

    path = os.path.join("data/heart", wav)
    if not os.path.exists(path):
        continue

    patches = extract_mel_patches(path)
    if len(patches) == 0:
        continue

    patches = torch.tensor(patches).float().unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        recon, z = model(patches)

    err = ((recon - patches) ** 2).mean(dim=(1,2,3)).cpu().numpy()
    recon_score = temporal_pooling(err)
    latent_score = torch.norm(z.mean(dim=1), dim=1).cpu().numpy().mean()

    score = 0.7 * recon_score + 0.3 * latent_score
    scores.append(score)

    labels.append(0 if row["Heart Sound Type"] in NORMAL else 1)

scores = np.array(scores)
scores = (scores - np.median(scores)) / (np.std(scores) + 1e-6)

labels = np.array(labels)

print("Heart ROC-AUC:", compute_auc(scores, labels))
print("Heart PR-AUC:", average_precision_score(labels, scores))

fpr, tpr, _ = roc_curve(labels, scores)
idx = np.argmin(np.abs(tpr - 0.9))
print("Heart FPR@90%TPR:", fpr[idx])