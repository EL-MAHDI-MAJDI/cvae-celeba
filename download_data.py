"""Download CelebA from Kaggle into data/. Run from the project root."""
import shutil
from pathlib import Path

import kagglehub

DATA = Path(__file__).resolve().parent / "data"
TMP = DATA / "_download"
NEEDED = ["img_align_celeba", "list_attr_celeba.csv", "list_eval_partition.csv"]


def main():
    if all((DATA / name).exists() for name in NEEDED):
        print("Dataset already present in", DATA)
        return

    DATA.mkdir(exist_ok=True)
    print("Downloading CelebA (more than 1 GB)...")
    path = Path(kagglehub.dataset_download(
        "jessicali9530/celeba-dataset", output_dir=str(TMP), force_download=True))

    for name in NEEDED:
        if not (DATA / name).exists():
            shutil.move(str(path / name), str(DATA / name))
    shutil.rmtree(TMP, ignore_errors=True)

    n = sum(1 for _ in (DATA / "img_align_celeba" / "img_align_celeba").glob("*.jpg"))
    print(f"Done: {n} images in {DATA}")


if __name__ == "__main__":
    main()
