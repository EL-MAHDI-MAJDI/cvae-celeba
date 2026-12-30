# Conditional VAE on CelebA

PyTorch implementation of a Conditional Variational Autoencoder that generates 64x64 faces
controlled by four attributes: `Smiling`, `Eyeglasses`, `Male`, `Blond_Hair`.

## Results

Each column uses the same latent vector z. Rows: no attribute, Smiling, Eyeglasses, Male, Blond_Hair.

![Attribute comparison](results/compare.png)

Values below are from the last training batch, so they are only indicative.

| Model | Beta | Latent size | Loss | Epochs | Reconstruction | KL |
|---|---|---|---|---|---|---|
| v1 | 1 | 128 | MSE + KL | 25 | ~108 | ~56 |
| v2 | 0.5 | 256 | MSE + KL + VGG16 perceptual | 50 | ~53 | ~216 |
| v2 fine-tuned | 2 | 256 | MSE + KL + VGG16 perceptual | 65 | ~97-109 | ~68-72 |

A lower beta gave better reconstructions. A higher beta gave cleaner random generation.
The repository contains the v2 code.

## Installation

    python -m venv venv
    venv\Scripts\activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

## Usage

    python download_data.py
    python train.py
    python generate.py --attrs Smiling Eyeglasses
    python compare.py

The settings are in `src/config.py`. The published values are `BETA = 2.0` and `EPOCHS = 65`.
The fine-tuned model was trained with `BETA = 0.5` up to epoch 50, then `BETA = 2.0`.

## Limitations

- Generated images are blurry, especially hair and background.
- No quantitative metric (such as FID) has been computed.

## Dataset

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), for non-commercial research only.
The images are not included in this repository.
