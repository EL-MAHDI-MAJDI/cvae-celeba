import torch
import torch.nn as nn
import torch.nn.functional as F


def down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())


class CVAE(nn.Module):
    def __init__(self, n_attrs, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        # encodeur : image + attributs ajoutes comme canaux
        self.enc = nn.Sequential(
            down(3 + n_attrs, 64), down(64, 128), down(128, 256), down(256, 512),
            nn.Flatten(),
        )
        self.mu = nn.Linear(512 * 4 * 4, latent_dim)
        self.logvar = nn.Linear(512 * 4 * 4, latent_dim)
        # decodeur : z + attributs
        self.fc = nn.Linear(latent_dim + n_attrs, 512 * 4 * 4)
        self.dec = nn.Sequential(
            up(512, 256), up(256, 128), up(128, 64),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x, y):
        y_map = y[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        h = self.enc(torch.cat([x, y_map], dim=1))
        return self.mu(h).float(), self.logvar(h).float().clamp(-10, 10)

    def decode(self, z, y):
        h = self.fc(torch.cat([z, y], dim=1)).view(-1, 512, 4, 4)
        return self.dec(h)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z, y), mu, logvar


def cvae_loss(x_hat, x, mu, logvar, beta=1.0):
    x_hat, mu, logvar = x_hat.float(), mu.float(), logvar.float()
    rec = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return rec + beta * kl, rec, kl
