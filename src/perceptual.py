import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


class Perceptual(nn.Module):
    """Compare les images dans les features d'un VGG16 pre-entraine (fige)."""

    def __init__(self):
        super().__init__()
        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        f.requires_grad_(False)
        self.blocks = nn.ModuleList([f[:4], f[4:9], f[9:16]])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_hat, x):
        a, b = (x_hat - self.mean) / self.std, (x - self.mean) / self.std
        loss = 0.0
        for block in self.blocks:
            a, b = block(a), block(b)
            loss = loss + F.mse_loss(a.float(), b.float())
        return loss
