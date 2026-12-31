# Conditional VAE on CelebA

PyTorch implementation of a Conditional Variational Autoencoder (CVAE) that generates 64x64
faces controlled by four attributes: `Smiling`, `Eyeglasses`, `Male`, `Blond_Hair`.

## Results

Generated with the beta = 2 model. Each column uses the same latent vector z. Rows: no attribute, Smiling, Eyeglasses, Male, Blond_Hair.

![Attribute comparison](results/compare.png)

## Model

- Convolutional encoder and decoder, latent size 256.
- The attributes are added to the encoder as extra channels and concatenated to z in the decoder.
- Loss: pixel MSE + beta x KL divergence + VGG16 perceptual loss.
- CVAE-GAN variant: a conditional discriminator adds adversarial and feature matching losses.

## Quantitative evaluation

Computed on the CelebA test set (19,962 images). The beta = 2 model (epochs 51 to 65) and the
CVAE-GAN (10 epochs with a conditional discriminator) were both fine-tuned from the beta = 0.5 model.

| Metric | beta = 0.5 | beta = 2 | CVAE-GAN |
|---|---|---|---|
| Reconstruction loss (lower is better) | **52.0** | 99.5 | 52.9 |
| Perceptual loss (lower is better) | **13.38** | 18.17 | 13.74 |
| KL divergence | 220.0 | 68.8 | 225.4 |
| FID, reconstruction (lower is better) | 35.3 | 46.8 | **24.2** |
| FID, generation (lower is better) | 65.2 | 60.5 | **49.1** |

Attribute control: balanced accuracy of a ResNet18 classifier on generated faces.
The first column is the same classifier on real test images.

| Attribute | Real images | beta = 0.5 | beta = 2 | CVAE-GAN |
|---|---|---|---|---|
| Smiling | 92.0% | 88.6% | 94.2% | 87.6% |
| Eyeglasses | 97.9% | 93.4% | 98.6% | 94.4% |
| Male | 97.7% | 91.8% | 96.7% | 90.6% |
| Blond_Hair | 91.2% | 62.6% | 65.8% | 62.4% |

**Takeaways:** the CVAE-GAN gives the most realistic images (lowest FID). The beta = 2 model
follows the attributes best. Control of `Blond_Hair` remains weak in all models.

Generation metrics use z sampled from N(0, I), not the sampling method of the demo.

## Latent space experiments

Both experiments use the CVAE-GAN on real test images.

### Attribute editing

Each row is one test face. Columns: reconstruction, then `Smiling`, `Eyeglasses`, `Male`
and `Blond_Hair` flipped (added if absent, removed if present).

![Attribute editing](results/editing.png)

Smile and glasses edits work well. The `Male` edit also changes identity, and `Blond_Hair` is weak.

### Latent interpolation

Each row moves gradually from one face to another (latent vector and attributes).

![Latent interpolation](results/interpolation.png)

Transitions are smooth. Intermediate faces are blurrier when the two poses differ a lot.

## Project structure

    cvae-celeba/
    ├── src/
    │   ├── __init__.py
    │   ├── config.py        settings
    │   ├── dataset.py       CelebA loading
    │   ├── model.py         CVAE and loss
    │   └── perceptual.py    VGG16 perceptual loss
    ├── results/             images shown in this README
    ├── data/                dataset (not tracked)
    ├── checkpoints/         trained models (not tracked)
    ├── outputs/             generated images (not tracked)
    ├── download_data.py     download CelebA
    ├── train.py             train the CVAE
    ├── train_gan.py         train the CVAE-GAN
    ├── evaluate.py          losses, FID, attribute control
    ├── experiments.py       attribute editing and interpolation
    ├── generate.py          generate faces
    ├── compare.py           same z, different attributes
    ├── app.py               Gradio demo
    └── requirements.txt

## Installation

    python -m venv venv
    venv\Scripts\activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

## Usage

    python download_data.py
    python train.py
    python train_gan.py
    python generate.py --attrs Smiling Eyeglasses
    python compare.py
    python experiments.py --ckpt cvae_gan.pt

The settings are in `src/config.py`. To reproduce the training, use `BETA = 0.5` and
`EPOCHS = 50`, then set `BETA = 2.0` and `EPOCHS = 65` and run `train.py` again.

For the evaluation, copy the checkpoint after each stage to
`checkpoints/cvae_v2_beta05.pt` and `checkpoints/cvae_v2_beta2.pt`. `train_gan.py` starts
from the first one and saves `checkpoints/cvae_gan.pt`. Then run:

    python evaluate.py

## Demo

    pip install gradio
    python app.py

The Generate tab samples z from a Gaussian fitted to the latent codes of training images
with matching attributes (ex-post density estimation).
It requires `checkpoints/cvae_gan.pt` and `checkpoints/attr_clf.pt` (created by `evaluate.py`).

## Limitations

- Generated images are blurry, especially hair and background.
- FID is computed on 64x64 images, so it is not comparable with values from other protocols.
- Identity is only partly preserved, and small details are smoothed out.
- Results come from a single training run.

## Dataset

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), for non-commercial research only.
The dataset images are not included in this repository.
