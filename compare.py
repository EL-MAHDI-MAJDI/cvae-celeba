import torch
from torchvision.utils import save_image

from src import config
from src.model import CVAE

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(device)
ck = torch.load(config.CKPT_PATH, map_location=device, weights_only=True)
model.load_state_dict(ck["model"])
model.eval()

torch.manual_seed(0)
n = 8
z = 0.8 * torch.randn(n, config.LATENT_DIM, device=device)
rows = []
with torch.no_grad():
    # ligne 1 : aucun attribut, puis un attribut par ligne (meme z par colonne)
    for i in range(-1, len(config.ATTRS)):
        y = torch.zeros(n, len(config.ATTRS), device=device)
        if i >= 0:
            y[:, i] = 1
        rows.append(model.decode(z, y))
save_image(torch.cat(rows), config.OUT_DIR / "compare.png", nrow=n)
print("outputs/compare.png :", ["none"] + config.ATTRS)
