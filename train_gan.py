"""CVAE-GAN: fine-tune the trained CVAE with a conditional discriminator."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as sn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src import config
from src.dataset import CelebA
from src.model import CVAE, cvae_loss
from src.perceptual import Perceptual

EPOCHS, BETA, ADV_WEIGHT, FM_WEIGHT = 10, 0.5, 5.0, 10.0
START = config.CKPT_PATH.parent / "cvae_v2_beta05.pt"
SAVE = config.CKPT_PATH.parent / "cvae_gan.pt"


class Discriminator(nn.Module):
    def __init__(self, n_attrs):
        super().__init__()
        chans = [3, 64, 128, 256, 512]
        self.blocks = nn.ModuleList(
            nn.Sequential(sn(nn.Conv2d(i, o, 4, 2, 1)), nn.LeakyReLU(0.2))
            for i, o in zip(chans[:-1], chans[1:]))
        self.out = sn(nn.Linear(512 * 4 * 4, 1))
        self.embed = sn(nn.Linear(n_attrs, 512 * 4 * 4, bias=False))

    def forward(self, x, y):
        feats = []
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        h = x.flatten(1)
        # realism score + agreement between image and attributes
        score = self.out(h).squeeze(1) + (h * self.embed(y)).sum(1)
        return score, feats


def main():
    device = "cuda"
    loader = DataLoader(CelebA("train"), batch_size=64, shuffle=True,
                        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_x, val_y = next(iter(DataLoader(CelebA("val"), batch_size=8)))
    val_x, val_y = val_x.to(device), val_y.to(device)
    torch.manual_seed(0)
    val_z = 0.8 * torch.randn(8, config.LATENT_DIM, device=device)

    model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(device)
    disc = Discriminator(len(config.ATTRS)).to(device)
    perceptual = Perceptual().to(device)
    opt_g = torch.optim.Adam(model.parameters(), lr=5e-5, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.999))

    ck = torch.load(SAVE if SAVE.exists() else START, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    start = 0
    if SAVE.exists():
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt"])
        opt_d.load_state_dict(ck["opt_d"])
        start = ck["epoch"] + 1

    for epoch in range(start, EPOCHS):
        model.train()
        bar = tqdm(loader, desc=f"GAN {epoch + 1}/{EPOCHS}")
        for x, y in bar:
            x, y = x.to(device), y.to(device)
            x_hat, mu, logvar = model(x, y)
            x_new = model.decode(torch.randn_like(mu), y)

            # 1) discriminator
            disc.requires_grad_(True)
            opt_d.zero_grad()
            d_loss = F.relu(1 - disc(x, y)[0]).mean() + 0.5 * (
                F.relu(1 + disc(x_hat.detach(), y)[0]).mean()
                + F.relu(1 + disc(x_new.detach(), y)[0]).mean())
            d_loss.backward()
            opt_d.step()

            # 2) CVAE (discriminator frozen)
            disc.requires_grad_(False)
            opt_g.zero_grad()
            _, real_feats = disc(x, y)
            score_rec, rec_feats = disc(x_hat, y)
            score_new, _ = disc(x_new, y)
            fm = sum(F.l1_loss(a, b.detach()) for a, b in zip(rec_feats, real_feats))
            adv = -0.5 * (score_rec.mean() + score_new.mean())
            vae, rec, kl = cvae_loss(x_hat, x, mu, logvar, BETA)
            g_loss = vae + config.PERC_WEIGHT * perceptual(x_hat, x) + ADV_WEIGHT * adv + FM_WEIGHT * fm
            if not torch.isfinite(g_loss) or not torch.isfinite(d_loss):
                raise SystemExit("NaN/inf: stopped, last saved epoch is kept")
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt_g.step()
            bar.set_postfix(rec=f"{rec.item():.0f}", D=f"{d_loss.item():.2f}", adv=f"{adv.item():.2f}")

        model.eval()
        with torch.no_grad():
            grid = torch.cat([val_x, model(val_x, val_y)[0], model.decode(val_z, val_y)])
        save_image(grid, config.OUT_DIR / f"gan_{epoch + 1:02d}.png", nrow=8)
        torch.save({"model": model.state_dict(), "disc": disc.state_dict(), "opt": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "epoch": epoch}, SAVE)


if __name__ == "__main__":
    main()
