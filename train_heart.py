import torch
from torch.utils.data import DataLoader
from models.clstm_ae import CLSTMAE
from utils.dataset import PatchAudioDataset

DEVICE = "cuda"

dataset = PatchAudioDataset("data/heart")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = CLSTMAE().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), 1e-3)
loss_fn = torch.nn.MSELoss()

for epoch in range(40):
    model.train()
    epoch_loss = 0

    for patches in loader:
        patches = patches.to(DEVICE)
        B, P, C, H, T = patches.shape
        patches = patches.view(-1, C, H, T)

        recon, _ = model(patches)
        loss = loss_fn(recon, patches)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss {epoch_loss / len(loader):.4f}")

torch.save(model.state_dict(), "heart_ae.pth")