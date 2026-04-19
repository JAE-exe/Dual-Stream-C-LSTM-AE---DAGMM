# train_fusion.py
import os
import torch
import numpy as np
import pandas as pd

from models.clstm_ae import CLSTMAE
from models.fusion_mlp import FusionMLP
from utils.audio import extract_mel_patches

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# -------------------------------
# Load pretrained AEs
# -------------------------------
heart_model = CLSTMAE().to(DEVICE)
lung_model  = CLSTMAE().to(DEVICE)

heart_model.load_state_dict(torch.load("heart_ae.pth", map_location=DEVICE))
lung_model.load_state_dict(torch.load("lung_ae.pth", map_location=DEVICE))

heart_model.eval()
lung_model.eval()

# -------------------------------
# Load metadata
# -------------------------------
df = pd.read_csv("data/Mix.csv")

NORMAL_HEART = ["NH"]
NORMAL_LUNG  = ["NL"]

scores_h, scores_l = [], []

# -------------------------------
# Collect NORMAL mixed samples ONLY
# -------------------------------
for _, row in df.iterrows():

    if not (
        row["Heart Sound Type"] in NORMAL_HEART and
        row["Lung Sound Type"] in NORMAL_LUNG
    ):
        continue

    wav = str(row["Mixed Sound ID"]).strip()
    if not wav.lower().endswith(".wav"):
        wav += ".wav"

    wav_path = os.path.join("data", "mixed", wav)
    if not os.path.exists(wav_path):
        continue

    patches = extract_mel_patches(wav_path)
    if len(patches) == 0:
        continue

    patches = torch.tensor(patches).float().unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        _, zh = heart_model(patches)
        _, zl = lung_model(patches)

    Eh = zh.mean(dim=(1, 2)).cpu().numpy().max()
    El = zl.mean(dim=(1, 2)).cpu().numpy().max()

    scores_h.append(Eh)
    scores_l.append(El)

# -------------------------------
# Safety check (IMPORTANT)
# -------------------------------
if len(scores_h) == 0:
    raise RuntimeError("❌ No NORMAL mixed samples found — cannot train fusion")

X = torch.tensor(
    np.column_stack([scores_h, scores_l]),
    dtype=torch.float32
).to(DEVICE)

y = torch.zeros(len(X), device=DEVICE)

print(f"Training fusion on {len(X)} NORMAL mixed samples")

# -------------------------------
# Train Fusion MLP
# -------------------------------
model = FusionMLP().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(300):
    pred = model(X)
    loss = ((pred - y) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1} | Loss {loss.item():.6f}")

torch.save(model.state_dict(), "fusion_mlp.pth")
print("✅ fusion_mlp.pth saved")