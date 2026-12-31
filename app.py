"""Gradio demo: generate faces and edit the attributes of a photo."""
import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.transforms import functional as TF
from torchvision.utils import make_grid
from src import config
from src.model import CVAE
from src.dataset import CelebA

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = config.CKPT_PATH.parent


def load(net, path, key=None):
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    net.load_state_dict(state[key] if key else state)
    return net.to(DEVICE).eval()


model = load(CVAE(len(config.ATTRS), config.LATENT_DIM), CKPT_DIR / "cvae_gan.pt", "model")
clf = resnet18()
clf.fc = nn.Linear(clf.fc.in_features, len(config.ATTRS))
clf = load(clf, CKPT_DIR / "attr_clf.pt")   # created by evaluate.py

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def to_vector(names, n=1):
    return torch.tensor([[float(a in names) for a in config.ATTRS]], device=DEVICE).repeat(n, 1)


def to_pil(t, size):
    t = F.interpolate(t.cpu(), scale_factor=size, mode="bicubic").clamp(0, 1)
    return TF.to_pil_image(make_grid(t, nrow=4))


def prepare(img):
    img = img.convert("RGB")
    # same crop as training for CelebA images, center square otherwise
    side = 148 if img.size == (178, 218) else min(img.size)
    img = TF.resize(TF.center_crop(img, side), [config.IMG_SIZE, config.IMG_SIZE], antialias=True)
    return TF.to_tensor(img).unsqueeze(0).to(DEVICE)


@torch.no_grad()
def encode_bank(n=20000):
    loader = torch.utils.data.DataLoader(CelebA("train"), batch_size=128, shuffle=True,
                                         generator=torch.Generator().manual_seed(0))
    zs, ys = [], []
    for x, y in loader:
        y = y.to(DEVICE)
        zs.append(model.encode(x.to(DEVICE), y)[0])
        ys.append(y)
        if len(zs) * 128 >= n:
            break
    return torch.cat(zs), torch.cat(ys)


print("Encoding training images...")
BANK_Z, BANK_Y = encode_bank()


@torch.no_grad()
def generate(names, temperature, seed):
    torch.manual_seed(int(seed))
    y = to_vector(names, 8)
    z = BANK_Z[(BANK_Y == y[0]).all(1)]       # real images with the same attributes
    if len(z) < 300:                          # rare combination: use all images
        z = BANK_Z
    mean = z.mean(0)
    centered = z - mean
    eps = torch.randn(8, len(z), device=DEVICE) / (len(z) - 1) ** 0.5
    return to_pil(model.decode(mean + temperature * eps @ centered, y), 3)


@torch.no_grad()
def detect(img):
    if img is None:
        return [], []
    found = clf((prepare(img) - MEAN) / STD)[0] > 0
    names = [a for a, f in zip(config.ATTRS, found.tolist()) if f]
    return names, names   # checkboxes, original attributes


@torch.no_grad()
def edit(img, wanted, original):
    if img is None:
        raise gr.Error("Upload a photo first.")
    z, _ = model.encode(prepare(img), to_vector(original))
    return to_pil(model.decode(z, to_vector(wanted)), 4)


with gr.Blocks(title="CVAE CelebA") as demo:
    gr.Markdown("# Conditional VAE on CelebA\nResearch demo: 64x64 results, identity is only partly preserved.")
    with gr.Tab("Generate"):
        names = gr.CheckboxGroup(config.ATTRS, label="Attributes")
        temp = gr.Slider(0.3, 1.2, value=0.7, step=0.1, label="Variety")
        seed = gr.Number(value=0, precision=0, label="Seed")
        button = gr.Button("Generate", variant="primary")
        button.click(generate, [names, temp, seed], gr.Image(label="8 faces"))
    with gr.Tab("Edit a photo"):
        original = gr.State([])
        photo = gr.Image(type="pil", label="Face photo (centered, close-up)")
        wanted = gr.CheckboxGroup(config.ATTRS, label="Attributes (detected, change them)")
        apply = gr.Button("Apply", variant="primary")
        photo.change(detect, photo, [wanted, original])
        apply.click(edit, [photo, wanted, original], gr.Image(label="Result"))

if __name__ == "__main__":
    demo.launch()
