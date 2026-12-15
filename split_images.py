"""
Pick the best images from a folder, then split them into training / testing /
validation folders.

Paste images (e.g. 500) into the `pool` folder, then run this script (or
double-click split_images.bat). It picks the --n (default 100) sharpest,
best-exposed, most varied frames the same way select_images.py does, shuffles
them (same order every run, see --seed) and copies them into:

    split/training/     60%
    split/testing/      30%
    split/validation/   10%

The originals stay in `pool`; nothing is moved or deleted, and `inbox` is not
touched.

Usage:
    python split_images.py                              # best 100 of pool -> split
    python split_images.py --src D:\\frames --out D:\\split --n 150
    python split_images.py --ratios 70 20 10            # training testing validation
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

from select_images import IMAGE_EXTS, pick_best

NAMES = ("training", "testing", "validation")


def split(items, ratios, seed=0):
    """Shuffle items and cut them into len(ratios) lists sized by ratios.
    The last list takes the rounding leftover, so nothing is lost."""
    items = list(items)
    random.Random(seed).shuffle(items)
    total, parts, start = sum(ratios), [], 0
    for r in ratios[:-1]:
        end = start + round(len(items) * r / total)
        parts.append(items[start:end])
        start = end
    parts.append(items[start:])
    return parts


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(here / "pool"))
    ap.add_argument("--out", default=str(here / "split"))
    ap.add_argument("--n", type=int, default=100, help="how many frames to pick")
    ap.add_argument("--drop", type=float, default=0.4,
                    help="fraction of lowest-quality frames to drop first")
    ap.add_argument("--ratios", type=float, nargs=3, default=[60, 30, 10],
                    metavar=("TRAIN", "TEST", "VAL"))
    ap.add_argument("--seed", type=int, default=0,
                    help="change to get a different shuffle")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    src.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        print(f"No images in {src}. Paste your images there and run again.")
        return

    paths = pick_best(paths, args.n, args.drop)
    for name, part in zip(NAMES, split(paths, args.ratios, args.seed)):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            print(f"NOTE: {folder} already had files; new ones are added next to them.")
        for p in part:
            shutil.copy2(p, folder / p.name)
        print(f"{name:<11} {len(part):>5} images -> {folder}")


if __name__ == "__main__":
    sys.exit(main())
