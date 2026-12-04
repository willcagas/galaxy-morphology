"""Build src/plate_rings.webp, the sky plate behind the hero image.

    python plate.py                       # 16 x 9 grid, images from the eval folder
    python plate.py --images DIR

A seeded random sample of the 320 test galaxies, each zoomed in on its centre,
with the galaxies only trained Qwen got right ringed. The ringed share matches
the full test set (47 of 320), so the picture doesn't overstate it. Tiles with
bright foreground stars or satellite trails are skipped.
"""
import argparse
import json
import pathlib
import random
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "fieldtest"))
from enhance import enhance  # noqa: E402


def artifact(img):
    b, g, r = (img[..., i].astype(int) for i in range(3))
    return ((r > 170) & (g < 90)).mean() > 0.004 or ((g > 150) & (r < 90)).mean() > 0.002


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=pathlib.Path, default=ROOT / "experiments/eval-320/images")
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--rows", type=int, default=9)
    ap.add_argument("--zoom", type=float, default=1.6)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "src/plate_rings.webp")
    args = ap.parse_args()

    preds = json.loads((ROOT / "experiments/eval-320/predictions-320.json").read_text())
    ids = [g["id"] for g in preds["galaxies"]]
    only = set(preds["only_trained_qwen_correct"])
    imgs = {i: cv2.imread(str(args.images / f"{i}.jpg")) for i in ids}
    bad = {i for i, im in imgs.items() if artifact(im)}

    W, H, cols, rows = 3200, 1800, args.cols, args.rows
    n = cols * rows
    n_ring = round(n * len(only) / len(ids))
    rng = random.Random(20261203)
    ring = iter(rng.sample(sorted(only - bad), n_ring))
    rest = iter(rng.sample(sorted(set(ids) - only - bad), n - n_ring))
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    legend = {(0, c) for c in range(cols - max(3, cols // 3), cols)}  # under the legend pill
    free = [x for x in cells if x not in legend]
    rng.shuffle(free)
    ring_cells = set(free[:n_ring])

    xs = np.linspace(0, W, cols + 1).round().astype(int)
    ys = np.linspace(0, H, rows + 1).round().astype(int)
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = (12, 8, 8)
    circles = []
    for r, c in cells:
        gid = next(ring) if (r, c) in ring_cells else next(rest)
        big = enhance(imgs[gid])
        k = int(big.shape[0] / args.zoom)
        o = (big.shape[0] - k) // 2
        tw, th = xs[c + 1] - xs[c], ys[r + 1] - ys[r]
        side = max(tw, th)
        tile = cv2.resize(big[o:o + k, o:o + k], (side, side), interpolation=cv2.INTER_AREA)
        oy, ox = (side - th) // 2, (side - tw) // 2
        canvas[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = tile[oy:oy + th, ox:ox + tw]
        if (r, c) in ring_cells:
            circles.append(((xs[c] + xs[c + 1]) // 2, (ys[r] + ys[r + 1]) // 2, int(min(tw, th) * 0.43)))
    for x, y, rad in circles:
        cv2.circle(canvas, (x, y), rad, (0x84, 0x5D, 0xFF), 7, cv2.LINE_AA)  # #ff5d84
    cv2.imwrite(str(args.out), canvas, [cv2.IMWRITE_WEBP_QUALITY, 92])
    print(f"{args.out.name}: {n} galaxies, {n_ring} ringed, {len(bad)} skipped for artifacts")


if __name__ == "__main__":
    main()
