import os
import torch
import numpy as np
import pandas as pd

from models.clstm_ae import CLSTMAE
from models.dagmm import DAGMM
from utils.audio import extract_mel_patches
from utils.pooling import temporal_pooling

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------
# LOAD MODELS
# --------------------
heart = CLSTMAE().to(DEVICE)
lung  = CLSTMAE().to(DEVICE)

heart.load_state_dict(torch.load("heart_ae.pth", map_location=DEVICE))
lung.load_state_dict(torch.load("lung_ae.pth", map_location=DEVICE))

heart.eval()
lung.eval()

# --------------------
# COLLECT NORMAL LATENTS
# --------------------
Z_heart, Z_lung = [], []

df = pd.read_csv("data/Mix.csv")

for _, row in df.iterrows():
    if row["Heart Sound Type"] != "NH" or row["Lung Sound Type"] != "NL":
        continue

    wav = row["Mixed Sound ID"]
    if not wav.endswith(".wav"):
        wav += ".wav"

    path = os.path.join("data/mixed", wav)
    if not os.path.exists(path):
        continue

    patches = extract_mel_patches(path)
    if len(patches) == 0:
        continue

    x = torch.tensor(patches).float().unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        _, zh = heart(x)
        _, zl = lung(x)

    Z_heart.append(zh.mean(dim=1).cpu().numpy())
    Z_lung.append(zl.mean(dim=1).cpu().numpy())

if len(Z_heart) == 0:
    raise RuntimeError("❌ No normal mixed samples found for DAGMM")

Z_heart = np.vstack(Z_heart)
Z_lung  = np.vstack(Z_lung)

# --------------------
# TRAIN DAGMMs
# --------------------
dagmm_h = DAGMM()
dagmm_l = DAGMM()

dagmm_h.fit(Z_heart)
dagmm_l.fit(Z_lung)

import joblib
joblib.dump(dagmm_h, "dagmm_heart.pkl")
joblib.dump(dagmm_l, "dagmm_lung.pkl")

print("✅ DAGMM models trained")