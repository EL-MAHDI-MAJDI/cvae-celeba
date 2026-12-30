from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CKPT_PATH = ROOT / "checkpoints" / "cvae_v2.pt"

ATTRS = ["Smiling", "Eyeglasses", "Male", "Blond_Hair"]
IMG_SIZE = 64
LATENT_DIM = 256
BATCH_SIZE = 128      # reduire a 64 si "CUDA out of memory"
EPOCHS = 65
LR = 2e-4
BETA = 2.0
PERC_WEIGHT = 20.0    # poids de la perte perceptuelle
NUM_WORKERS = 4       # mettre 0 en cas de probleme sous Windows
