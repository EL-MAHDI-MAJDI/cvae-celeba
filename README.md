# Conditional VAE on CelebA

PyTorch implementation of a Conditional Variational Autoencoder (CVAE) that generates 64x64
faces controlled by four attributes: `Smiling`, `Eyeglasses`, `Male`, `Blond_Hair`.

## Results

Each column uses the same latent vector z. Rows: no attribute, Smiling, Eyeglasses, Male, Blond_Hair.

![Attribute comparison](results/compare.png)

## Model

- Convolutional encoder and decoder, latent size 256.
- The attributes are added to the encoder as extra channels and concatenated to z in the decoder.
- Loss: pixel MSE + beta x KL divergence + VGG16 perceptual loss.

## Quantitative evaluation

Computed on the CelebA test set (19,962 images).
The beta = 2 model was fine-tuned from the beta = 0.5 model (epochs 51 to 65).

| Metric | beta = 0.5 | beta = 2 |
|---|---|---|
| Reconstruction loss (lower is better) | **52.0** | 99.5 |
| Perceptual loss (lower is better) | **13.38** | 18.17 |
| KL divergence | 220.0 | 68.8 |
| FID, reconstruction (lower is better) | **35.3** | 46.8 |
| FID, generation (lower is better) | 65.2 | **60.5** |

Attribute control: balanced accuracy of a ResNet18 classifier on generated faces.
The first column is the same classifier on real test images.

| Attribute | Real images | beta = 0.5 | beta = 2 |
|---|---|---|---|
| Smiling | 92.0% | 88.6% | 94.2% |
| Eyeglasses | 97.9% | 93.4% | 98.6% |
| Male | 97.7% | 91.8% | 96.7% |
| Blond_Hair | 91.2% | 62.6% | 65.8% |

**Takeaways:** a lower beta gives better reconstructions. A higher beta gives better generation
and attribute control. Control of `Blond_Hair` remains weak.

## Latent space experiments

Both experiments use the beta = 2 model on real test images.

### Attribute editing

Each row is one test face. Columns: reconstruction, then `Smiling`, `Eyeglasses`, `Male`
and `Blond_Hair` flipped (added if absent, removed if present).

![Attribute editing](results/editing.png)

Smile and glasses edits work well. The `Male` edit also changes identity, and `Blond_Hair` is weak.

### Latent interpolation

Each row moves gradually from one face to another (latent vector and attributes).

![Latent interpolation](results/interpolation.png)

Transitions are smooth. Intermediate faces are blurrier when the two poses differ a lot.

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
    python experiments.py

The settings are in `src/config.py`. To reproduce the training, use `BETA = 0.5` and
`EPOCHS = 50`, then set `BETA = 2.0` and `EPOCHS = 65` and run `train.py` again.

For the evaluation, copy the checkpoint after each stage to
`checkpoints/cvae_v2_beta05.pt` and `checkpoints/cvae_v2_beta2.pt`, then run:

    python evaluate.py

## Limitations

- Generated images are blurry, especially hair and background.
- FID is computed on 64x64 images, so it is not comparable with values from other protocols.
- Identity is only partly preserved, and small details are smoothed out.
- Results come from a single training run.

## Dataset

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), for non-commercial research only.
The dataset images are not included in this repository.

## Demo

    pip install gradio
    python app.py
