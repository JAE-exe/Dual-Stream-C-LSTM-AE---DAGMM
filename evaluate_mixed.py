# evaluate_mixed.py
import os
import torch
import numpy as np
import pandas as pd
import joblib

from models.clstm_ae import CLSTMAE
from models.fusion_mlp import FusionMLP
from models.dagmm import DAGMM
from utils.audio import extract_mel_patches
from utils.pooling import temporal_pooling

# --------------------------------------------------
# DEVICE
# --------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# --------------------------------------------------
# LOAD AE MODELS
# --------------------------------------------------
heart = CLSTMAE().to(DEVICE)
lung  = CLSTMAE().to(DEVICE)

heart.load_state_dict(torch.load("heart_ae.pth", map_location=DEVICE))
lung.load_state_dict(torch.load("lung_ae.pth", map_location=DEVICE))

heart.eval()
lung.eval()

# --------------------------------------------------
# LOAD DAGMM (OPTIONAL BUT RECOMMENDED)
# --------------------------------------------------
dagmm_h, dagmm_l = None, None
if os.path.exists("dagmm_heart.pkl") and os.path.exists("dagmm_lung.pkl"):
    dagmm_h = joblib.load("dagmm_heart.pkl")
    dagmm_l = joblib.load("dagmm_lung.pkl")
    print("DAGMM models loaded")
else:
    print("DAGMM not found — skipping DAGMM energy")

# --------------------------------------------------
# LOAD FUSION MODEL (OPTIONAL)
# --------------------------------------------------
fusion = None
if os.path.exists("fusion_mlp.pth"):
    fusion = FusionMLP().to(DEVICE)
    fusion.load_state_dict(torch.load("fusion_mlp.pth", map_location=DEVICE))
    fusion.eval()
    print("Fusion MLP loaded")
else:
    print("Fusion MLP not found — using max fusion")

# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------
df = pd.read_csv("data/Mix.csv")
print("CSV columns:", df.columns.tolist())

scores = []
processed = 0
missing = 0

LAMBDA = 0.3  # DAGMM weight (safe, small)

# --------------------------------------------------
# EVALUATION LOOP
# --------------------------------------------------
for _, row in df.iterrows():

    wav = str(row["Mixed Sound ID"]).strip()
    if not wav.lower().endswith(".wav"):
        wav += ".wav"

    path = os.path.join("data", "mixed", wav)
    if not os.path.exists(path):
        missing += 1
        continue

    patches = extract_mel_patches(path)
    if len(patches) == 0:
        continue

    patches = torch.tensor(patches, dtype=torch.float32).unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        recon_h, zh = heart(patches)
        recon_l, zl = lung(patches)

    # --------------------------------------------------
    # Reconstruction error
    # --------------------------------------------------
    err_h = ((recon_h - patches) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
    err_l = ((recon_l - patches) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()

    Eh = temporal_pooling(err_h, mode="p95")
    El = temporal_pooling(err_l, mode="p95")

    # --------------------------------------------------
    # DAGMM energy (latent distribution shift)
    # --------------------------------------------------
    if dagmm_h is not None:
        zh_mean = zh.mean(dim=1).cpu().numpy()
        zl_mean = zl.mean(dim=1).cpu().numpy()

        energy_h = dagmm_h.energy(zh_mean).mean()
        energy_l = dagmm_l.energy(zl_mean).mean()

        Eh = Eh + LAMBDA * energy_h
        El = El + LAMBDA * energy_l

    # --------------------------------------------------
    # Fusion
    # --------------------------------------------------
    if fusion is not None:
        x = torch.tensor([[Eh, El]], dtype=torch.float32).to(DEVICE)
        score = fusion(x).item()
    else:
        score = max(Eh, El)

    scores.append(score)
    processed += 1

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------
scores = np.array(scores)

print(f"Processed mixed files: {processed}")
print(f"Missing files skipped: {missing}")

if len(scores) > 0:
    print(
        f"Score stats → "
        f"min={scores.min():.4f}, "
        f"mean={scores.mean():.4f}, "
        f"max={scores.max():.4f}"
    )
else:
    print("❌ No valid mixed samples processed")