import os, joblib
import torch
import numpy as np
import pandas as pd

from models.clstm_ae import CLSTMAE
from utils.audio import extract_mel_patches
from utils.dagmm import LatentGMM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = CLSTMAE().to(DEVICE)
model.load_state_dict(torch.load("lung_ae.pth", weights_only=True))
model.eval()

df = pd.read_csv("data/LS.csv")

Z_all = []

for _, row in df.iterrows():
    if row["Lung Sound Type"] != "Normal":
        continue

    wav = str(row["Lung Sound ID"]).strip()
    if not wav.endswith(".wav"):
        wav += ".wav"

    path = os.path.join("data/lung", wav)
    if not os.path.exists(path):
        continue

    patches = extract_mel_patches(path)
    patches = torch.tensor(patches).float().unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        _, z = model(patches)

    z = z.mean(dim=1).cpu().numpy()
    Z_all.append(z)

Z_all = np.vstack(Z_all)

gmm = LatentGMM(n_components=2)
gmm.fit(Z_all)

joblib.dump(gmm, "lung_gmm.pkl")
print("Lung DAGMM trained")