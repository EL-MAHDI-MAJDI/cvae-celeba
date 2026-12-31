"""Evaluation quantitative des CVAE sur le test set de CelebA."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from src import config
from src.dataset import CelebA
from src.model import CVAE, cvae_loss
from src.perceptual import Perceptual

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = config.CKPT_PATH.parent
MODELS = {"beta=0.5": "cvae_v2_beta05.pt", "beta=2": "cvae_v2_beta2.pt", "cvae-gan": "cvae_gan.pt"}
CLF_PATH = CKPT_DIR / "attr_clf.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def loader(split, shuffle=False):
    return DataLoader(CelebA(split), batch_size=config.BATCH_SIZE, shuffle=shuffle,
                      num_workers=config.NUM_WORKERS, pin_memory=True)


def classifier():
    """ResNet18 entraine sur les vraies images, pour juger les images generees."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(net.fc.in_features, len(config.ATTRS))
    net.to(DEVICE)
    if CLF_PATH.exists():
        net.load_state_dict(torch.load(CLF_PATH, map_location=DEVICE, weights_only=True))
        return net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for epoch in range(3):
        for x, y in tqdm(loader("train", shuffle=True), desc=f"Classifieur {epoch + 1}/3"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net((x - MEAN) / STD), y).backward()
            opt.step()
    torch.save(net.state_dict(), CLF_PATH)
    return net.eval()


def predict(net, x):
    return (net((x - MEAN) / STD) > 0).float()


def balanced_accuracy(pred, true):
    pos = ((pred == 1) & (true == 1)).sum(0) / (true == 1).sum(0)
    neg = ((pred == 0) & (true == 0)).sum(0) / (true == 0).sum(0)
    return (pos + neg) / 2


def fmt(values):
    return " | ".join(f"{a}: {v:.1%}" for a, v in zip(config.ATTRS, values.tolist()))


def main():
    test = loader("test")
    clf = classifier()
    perceptual = Perceptual().to(DEVICE)

    with torch.no_grad():
        preds, trues = [], []
        for x, y in test:
            preds.append(predict(clf, x.to(DEVICE)).cpu())
            trues.append(y)
        print("Classifieur sur vraies images :",
              fmt(balanced_accuracy(torch.cat(preds), torch.cat(trues))))

        for name, filename in MODELS.items():
            path = CKPT_DIR / filename
            if not path.exists():
                print("Absent, ignore :", path)
                continue
            torch.manual_seed(0)
            model = CVAE(len(config.ATTRS), config.LATENT_DIM).to(DEVICE)
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["model"])
            model.eval()
            fid_gen = FrechetInceptionDistance(normalize=True).to(DEVICE)
            fid_rec = FrechetInceptionDistance(normalize=True).to(DEVICE)
            sums, n = torch.zeros(3), 0
            preds, targets = [], []
            for x, y in tqdm(test, desc=name):
                x, y = x.to(DEVICE), y.to(DEVICE)
                b = x.size(0)
                x_hat, mu, logvar = model(x, y)
                _, rec, kl = cvae_loss(x_hat, x, mu, logvar)
                sums += b * torch.stack([rec, kl, perceptual(x_hat, x)]).cpu()
                n += b

                z = torch.randn(b, config.LATENT_DIM, device=DEVICE)
                fake = model.decode(z, y)
                fid_gen.update(x, real=True)
                fid_gen.update(fake, real=False)
                fid_rec.update(x, real=True)
                fid_rec.update(x_hat, real=False)

                # attributs tires a 50/50 pour mesurer le controle
                wanted = torch.randint(0, 2, y.shape, device=DEVICE).float()
                preds.append(predict(clf, model.decode(z, wanted)).cpu())
                targets.append(wanted.cpu())

            rec, kl, perc = (sums / n).tolist()
            print(f"\n=== {name} ({n} images) ===")
            print(f"rec={rec:.1f}  kl={kl:.1f}  perc={perc:.2f}")
            print(f"FID reconstruction={fid_rec.compute().item():.1f}  "
                  f"FID generation={fid_gen.compute().item():.1f}")
            print("Attributs respectes :",
                  fmt(balanced_accuracy(torch.cat(preds), torch.cat(targets))))


if __name__ == "__main__":
    main()
