import torch
import torch.nn as nn
from typing import Optional
from loguru import logger

class SequentialGenerativeCore(nn.Module):
    \"\"\"
    A modular sequential generative model architecture.
    Designed to model temporal dependencies in complex data streams.
    \"\"\"
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super(SequentialGenerativeCore, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder: Mapping sequence to latent representation
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder: Reconstructing sequence from latent space
        self.decoder_input = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)

        logger.info(f"Initialized Sequential Core [In: {input_dim}, Hidden: {hidden_dim}, Latent: {latent_dim}]")

    def encode(self, x: torch.Tensor):
        _, (h, _) = self.encoder(x)
        h = h[-1]
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, seq_len: int):
        z = self.decoder_input(z).unsqueeze(1).repeat(1, seq_len, 1)
        recon_x, _ = self.decoder(z)
        return recon_x

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, x.size(1)), mu, logvar

if __name__ == "__main__":
    # Internal test pass
    model = SequentialGenerativeCore(input_dim=10, hidden_dim=64, latent_dim=32)
    dummy_input = torch.randn(8, 20, 10) # [Batch, SeqLen, Dim]
    recon, mu, logvar = model(dummy_input)
    print(f"✅ Forward pass complete. Recon shape: {recon.shape}")