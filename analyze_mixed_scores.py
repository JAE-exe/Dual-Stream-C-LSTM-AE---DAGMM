import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from models.clstm_ae import CLSTMAE
from utils.audio import extract_mel_patches
from utils.fusion import fuse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

heart = CLSTMAE().to(DEVICE)
lung = CLSTMAE().to(DEVICE)

heart.load_state_dict(torch.load("heart_ae.pth", weights_only=True))
lung.load_state_dict(torch.load("lung_ae.pth", weights_only=True))

heart.eval()
lung.eval()

df = pd.read_csv("data/Mix.csv")

groups = {
    "NH+NL": [],
    "NH+Abnormal": [],
    "Abnormal+NL": [],
    "Abnormal+Abnormal": []
}

for _, row in df.iterrows():
    wav = str(row["Mixed Sound ID"])
    if not wav.lower().endswith(".wav"):
        wav += ".wav"

    path = os.path.join("data/mixed", wav)
    if not os.path.exists(path):
        continue

    patches = extract_mel_patches(path)
    if len(patches) == 0:
        continue

    patches = torch.tensor(patches).float().unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        _, zh = heart(patches)
        _, zl = lung(patches)

    Eh = zh.mean(dim=(1,2)).cpu().numpy().max()
    El = zl.mean(dim=(1,2)).cpu().numpy().max()
    score = fuse(Eh, El, mode="max")

    h, l = row["Heart Sound Type"], row["Lung Sound Type"]

    if h == "NH" and l == "NL":
        groups["NH+NL"].append(score)
    elif h == "NH":
        groups["NH+Abnormal"].append(score)
    elif l == "NL":
        groups["Abnormal+NL"].append(score)
    else:
        groups["Abnormal+Abnormal"].append(score)

# Plot
plt.boxplot(groups.values(), labels=groups.keys())
plt.ylabel("Anomaly Score")
plt.title("Mixed Sound Anomaly Score Distributions")
plt.show()