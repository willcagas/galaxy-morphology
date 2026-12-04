"""Local reference using a random forest on simple morphometric image features."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "galaxy-data"


def features(path):
    with Image.open(path) as photo:
        rgb = np.asarray(photo.convert("RGB").resize((56, 56), Image.Resampling.BOX), dtype=float)
    y, x = np.indices(rgb.shape[:2], dtype=float) - 27.5
    radius = np.hypot(x, y)
    disk = radius <= 23
    border = radius >= 25
    rgb -= np.median(rgb[border], axis=0)
    light = np.maximum(rgb.mean(axis=2), 0)
    levels = np.quantile(light[disk], [.5, .8, .95, .99])
    output = list(levels)
    for cutoff in [0, levels[1], levels[2]]:
        w = np.maximum(light - cutoff, 0) * disk
        total = max(w.sum(), 1e-10)
        mx, my = (w * x).sum() / total, (w * y).sum() / total
        dx, dy = x - mx, y - my
        cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()],
                        [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / total
        a, b = np.maximum(np.linalg.eigvalsh(cov), 0)
        output.extend([np.sqrt(a / max(b, 1e-10)), a + b, np.hypot(mx, my),
                       np.abs(w - w[::-1, ::-1]).sum() / (2 * total)])
        for aperture in (3, 6, 12, 18):
            output.append(w[radius <= aperture].sum() / total)
    for r1, r2 in ((0, 5), (5, 12), (12, 20)):
        ring = (radius >= r1) & (radius < r2)
        output.extend(rgb[ring].mean(axis=0))
        output.extend(rgb[ring].std(axis=0))
    return output


def examples(split, n=None, ids=None):
    rows = [json.loads(line) for line in (DATA / (split + ".jsonl")).read_text().splitlines()][:n]
    if ids is not None:
        rows = [r for r in rows if r["id"] in ids]
        if len(ids) != len(rows):
            raise ValueError("Missing training ID")
    return np.array([features(DATA / r["image"]) for r in rows]), [r["letter"] for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matched-extension-steps", type=int, choices=(0,32,64))
    args = p.parse_args()
    count = args.matched_extension_steps
    if count is None:
        train_x, train_y = examples("train", 1024)
    else:
        state = ROOT / "training/state"
        files = [(state / "consumed.json", 32)]
        if count:
            files.append((state / "extension/consumed.json", count))
        used = set()
        for f, limit in files:
            steps = json.loads(f.read_text())
            for i in range(1,limit+1):
                if len(steps[str(i)]) != 32:
                    raise ValueError("Incomplete optimizer step")
                used.update(steps[str(i)])
        train_x, train_y = examples("train", ids=used)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=20261202, n_jobs=3)
    model.fit(train_x, train_y)
    result = {"training_images": len(train_y), "features": train_x.shape[1], "method": "random forest, morphometric and color summaries"}
    for split, n in (("validation", 128), ("screen", 64)):
        x, y = examples(split, n)
        guesses = model.predict(x)
        result[split] = {"n": len(y), "correct": int((guesses == y).sum()),
                         "accuracy": accuracy_score(y, guesses), "balanced_accuracy": balanced_accuracy_score(y, guesses)}
    out = ROOT / ("image_baseline.json" if count is None else f"tree-matched-32plus{count}.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
