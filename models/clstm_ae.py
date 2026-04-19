import torch
import torch.nn as nn

class CLSTMAE(nn.Module):
    def __init__(self, latent_dim=32, n_mels=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.lstm = nn.LSTM(
            input_size=32 * (n_mels // 4),
            hidden_size=latent_dim,
            batch_first=True
        )

        self.decoder_lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=32 * (n_mels // 4),
            batch_first=True
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 2, stride=2),
        )

    def forward(self, x):
        enc = self.encoder(x)
        B, C, H, T = enc.shape

        enc = enc.permute(0, 3, 1, 2).reshape(B, T, -1)
        z, _ = self.lstm(enc)

        dec, _ = self.decoder_lstm(z)
        dec = dec.reshape(B, T, C, H).permute(0, 2, 3, 1)

        recon = self.decoder(dec)
        return recon, z