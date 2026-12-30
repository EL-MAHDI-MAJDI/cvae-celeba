import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src import config
from src.dataset import CelebA
from src.model import CVAE, cvae_loss
from src.perceptual import Perceptual


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    loader = DataLoader(CelebA("train"), batch_size=config.BATCH_SIZE, shuffle=True,
                        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_x, val_y = next(iter(DataLoader(CelebA("val"), batch_size=8)))
    val_x, val_y = val_x.to(device), val_y.to(device)

    model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR)
    perceptual = Perceptual().to(device)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    start = 0
    if config.CKPT_PATH.exists():   # reprise automatique
        ck = torch.load(config.CKPT_PATH, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1

    config.OUT_DIR.mkdir(exist_ok=True)
    config.CKPT_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(start, config.EPOCHS):
        model.train()
        bar = tqdm(loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}")
        for x, y in bar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                x_hat, mu, logvar = model(x, y)
                perc = perceptual(x_hat, x)
            loss, rec, kl = cvae_loss(x_hat, x, mu, logvar, config.BETA)
            loss = loss + config.PERC_WEIGHT * perc
            scaler.scale(loss).backward()
            if not torch.isfinite(loss):
                raise SystemExit("Loss NaN/inf : arret, checkpoint precedent conserve")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            bar.set_postfix(rec=f"{rec.item():.1f}", kl=f"{kl.item():.1f}", perc=f"{perc.item():.2f}")

        model.eval()
        with torch.no_grad():
            recon = model(val_x, val_y)[0]
        save_image(torch.cat([val_x, recon]), config.OUT_DIR / f"recon_v2_{epoch + 1:02d}.png", nrow=8)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch},
                   config.CKPT_PATH)


if __name__ == "__main__":
    main()
