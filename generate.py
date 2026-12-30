import argparse

import torch
from torchvision.utils import save_image

from src import config
from src.model import CVAE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", nargs="*", default=[], choices=config.ATTRS)
    p.add_argument("-n", type=int, default=16)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(device)
    model.load_state_dict(torch.load(config.CKPT_PATH, map_location=device, weights_only=True)["model"])
    model.eval()

    y = torch.tensor([[float(a in args.attrs) for a in config.ATTRS]], device=device).repeat(args.n, 1)
    z = 0.7 * torch.randn(args.n, config.LATENT_DIM, device=device)
    with torch.no_grad():
        imgs = model.decode(z, y)
    config.OUT_DIR.mkdir(exist_ok=True)
    out = config.OUT_DIR / ("gen_" + ("_".join(args.attrs) or "none") + ".png")
    save_image(imgs, out, nrow=4)
    print("Image sauvegardee :", out)


if __name__ == "__main__":
    main()
