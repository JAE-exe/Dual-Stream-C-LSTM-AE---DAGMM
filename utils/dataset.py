import os
import torch
from torch.utils.data import Dataset
from utils.audio import extract_mel_patches

class PatchAudioDataset(Dataset):
    def __init__(self, folder):
        self.files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".wav") and not f.startswith("._")
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        patches = extract_mel_patches(self.files[idx])

        # SAFETY: skip empty patch files
        if len(patches) == 0:
            return self.__getitem__((idx + 1) % len(self.files))

        patches = torch.tensor(patches).float().unsqueeze(1)
        return patches