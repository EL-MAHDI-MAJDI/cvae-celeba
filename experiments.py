"""Latent interpolation and attribute editing on real test images."""
import argparse

import torch
from torchvision.utils import save_image

from src import config
from src.dataset import CelebA
from src.model import CVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="cvae_v2_beta2.pt")
    p.add_argument("--start", type=int, default=0, help="first test image")
    args = p.parse_args()

    model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(DEVICE)
    ck = torch.load(config.CKPT_PATH.parent / args.ckpt, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ck["model"])
    model.eval()

    data = CelebA("test")
    n = 8
    x, y = zip(*(data[i] for i in range(args.start, args.start + n)))
    x, y = torch.stack(x).to(DEVICE), torch.stack(y).to(DEVICE)
    tag = args.ckpt.replace(".pt", "")

    with torch.no_grad():
        z, _ = model.encode(x, y)   # z = mu, no random noise

        # 1) editing: one row per image; reconstruction, then one attribute flipped per column
        cols = [model.decode(z, y)]
        for i in range(len(config.ATTRS)):
            y2 = y.clone()
            y2[:, i] = 1 - y2[:, i]
            cols.append(model.decode(z, y2))
        grid = torch.stack(cols, dim=1).flatten(0, 1)
        save_image(grid, config.OUT_DIR / f"editing_{tag}.png", nrow=len(cols))
        save_image(x, config.OUT_DIR / f"editing_originals_{tag}.png", nrow=1)

        # 2) interpolation: from image a to image b (z and attributes together)
        steps = 10
        t = torch.linspace(0, 1, steps, device=DEVICE)[:, None]
        rows = []
        for a in range(0, n, 2):
            zs = (1 - t) * z[a] + t * z[a + 1]
            ys = (1 - t) * y[a] + t * y[a + 1]
            rows.append(model.decode(zs, ys))
        save_image(torch.cat(rows), config.OUT_DIR / f"interpolation_{tag}.png", nrow=steps)

    for i, row in enumerate(y.int().tolist()):
        print(f"image {i + 1}:", [a for a, v in zip(config.ATTRS, row) if v])
    print("Editing columns: reconstruction, then flipped", config.ATTRS)


if __name__ == "__main__":
    main()
