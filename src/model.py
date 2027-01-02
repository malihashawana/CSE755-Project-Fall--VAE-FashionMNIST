# src/model.py
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim=512, input_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.logvar = nn.Linear(hidden_dim // 2, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim=512, output_dim=784):
        super().__init__()
        self.side = int(output_dim ** 0.5)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),  # logits, NO sigmoid
        )

    def forward(self, z):
        logits = self.net(z)
        return logits.view(-1, 1, self.side, self.side)

def reparameterize(mu, logvar):
    eps = torch.randn_like(mu)
    return mu + torch.exp(0.5 * logvar) * eps


class VAE(nn.Module):
    def __init__(self, latent_dim, hidden_dim=512, input_dim=784):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.encoder = Encoder(latent_dim, hidden_dim, input_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar

    @torch.no_grad()
    def sample(self, n, device="cpu"):
        z = torch.randn(n, self.latent_dim, device=device)
        side = int(self.input_dim ** 0.5)
        return torch.sigmoid(self.decoder(z)).view(n, 1, side, side)