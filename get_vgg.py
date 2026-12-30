"""Download VGG16 weights from a Kaggle mirror into the PyTorch cache."""
import hashlib
import shutil
from pathlib import Path

import kagglehub
import torch

NAME = "vgg16-397923af.pth"
src = Path(kagglehub.dataset_download("mhiro2/pytorch-pretrained-models", path=NAME))

h = hashlib.sha256()
with open(src, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
# le nom officiel contient le debut du SHA-256 du fichier
if not h.hexdigest().startswith("397923af"):
    raise SystemExit("Wrong or incomplete file: " + str(src))

dest = Path(torch.hub.get_dir()) / "checkpoints"
dest.mkdir(parents=True, exist_ok=True)
shutil.copy(src, dest / NAME)
print("OK:", dest / NAME)
