import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import config


class CelebA(Dataset):
    """Version Kaggle de CelebA (jessicali9530/celeba-dataset)."""

    def __init__(self, split="train"):
        root = config.DATA_DIR
        self.img_dir = root / "img_align_celeba" / "img_align_celeba"
        attr = pd.read_csv(root / "list_attr_celeba.csv")
        part = pd.read_csv(root / "list_eval_partition.csv")
        df = attr.merge(part, on="image_id")
        df = df[df["partition"] == {"train": 0, "val": 1, "test": 2}[split]]
        self.files = df["image_id"].tolist()
        # les attributs sont -1/1, on les convertit en 0/1
        self.labels = torch.tensor((df[config.ATTRS].values + 1) // 2, dtype=torch.float32)
        flip = [transforms.RandomHorizontalFlip()] if split == "train" else []
        self.tf = transforms.Compose(flip + [
            transforms.CenterCrop(148),
            transforms.Resize(config.IMG_SIZE),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.img_dir / self.files[i]).convert("RGB")
        return self.tf(img), self.labels[i]
