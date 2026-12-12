"""
Pick the N frames most worth annotating from a big folder.

Paste your frames (e.g. 500) into the `pool` folder, then run this script (or
double-click select_images.bat). It will:

  1. Score every frame for sharpness (blur) and exposure (too dark / washed out).
  2. Drop the worst --drop fraction (default 20%) on those scores.
  3. From what is left, pick the N most different scenes, so 30 near-identical
     frames of one street corner count once (farthest-point sampling on
     ResNet-18 image features).
  4. Copy the picks into `inbox`, ready for pathclear_autolabel.py.

The originals stay in `pool`; nothing is moved or deleted.

Usage:
    python select_images.py                         # pool -> inbox, 100 picks
    python select_images.py --src D:\\frames --n 150
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DARK, BRIGHT = 40, 215  # mean gray level outside this range = bad exposure


def quality(img):
    """(bad_exposure, sharpness) for a PIL image."""
    gray = np.asarray(img.convert("L").resize((640, round(640 * img.height / img.width))))
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return not (DARK <= gray.mean() <= BRIGHT), sharpness


def farthest_points(feats, n):
    """Indices of n rows of feats that are spread out as far as possible.
    Starts from row 0, so put the best image first."""
    if n >= len(feats):
        return list(range(len(feats)))
    picked = [0]
    dist = np.linalg.norm(feats - feats[0], axis=1)
    for _ in range(n - 1):
        i = int(dist.argmax())
        picked.append(i)
        dist = np.minimum(dist, np.linalg.norm(feats - feats[i], axis=1))
    return picked


def pick_best(paths, n, drop):
    """The n sharpest, best-exposed, most varied images in paths, in name order."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()  # 512-d image features instead of class scores
    model = model.to(device).eval()
    prep = weights.transforms()

    print(f"Scoring {len(paths)} images on {device}...")
    good, scores, feats, batch = [], [], [], []

    def flush():
        with torch.no_grad():
            feats.append(model(torch.stack(batch).to(device)).cpu().numpy())
        batch.clear()

    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
        except OSError as e:
            print(f"  skipping unreadable {p.name}: {e}")
            continue
        good.append(p)
        scores.append(quality(img))
        batch.append(prep(img))
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    if not good:
        return []
    feats = np.concatenate(feats)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)

    # Well-exposed before badly exposed, then sharpest first.
    order = sorted(range(len(good)), key=lambda i: (scores[i][0], -scores[i][1]))
    keep = order[:max(n, round(len(order) * (1 - drop)))]
    picks = [keep[i] for i in farthest_points(feats[keep], n)]
    n_bad = sum(s[0] for s in scores)
    print(f"Dropped {len(good) - len(keep)} blurry/badly exposed frames "
          f"({n_bad} badly exposed). Picked {len(picks)}.")
    return [good[i] for i in sorted(picks)]


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(here / "pool"))
    ap.add_argument("--out", default=str(here / "inbox"))
    ap.add_argument("--n", type=int, default=100, help="how many frames to pick")
    ap.add_argument("--drop", type=float, default=0.2,
                    help="fraction of lowest-quality frames to drop first")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    src.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        print(f"No images in {src}. Paste your frames there and run again.")
        return

    picks = pick_best(paths, args.n, args.drop)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in IMAGE_EXTS for p in out.iterdir()):
        print(f"NOTE: {out} already has images; the autolabeler will process those too.")
    for p in picks:
        shutil.copy2(p, out / p.name)
    print(f"Copied {len(picks)} picks to {out}.")


if __name__ == "__main__":
    sys.exit(main())
