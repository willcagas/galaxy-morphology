"""Render the source cutouts of angular neighbors without overlaying their images."""
import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def extract(split, wanted):
    cache = ROOT / "data/cache"
    with (cache / (split + ".jsonl")).open() as source:
        assets = [Path(json.loads(line)["images"][0]).stem for line in source]
    images = {}
    offset = 0
    for batch in pq.ParquetFile(cache / (split + ".parquet")).iter_batches(columns=["image"], batch_size=256):
        for i, key in enumerate(assets[offset:offset+len(batch)]):
            if key in wanted:
                decoded = Image.open(io.BytesIO(batch["image"][i].as_py()["bytes"])).convert("RGB")
                if decoded.size != (224,224):
                    raise ValueError("Unexpected source image size")
                images[key] = decoded
        offset += len(batch)
        if len(images) == len(wanted):
            break
    if set(images) != wanted:
        raise ValueError("A source asset is unavailable")
    return images


def draw(rows, images, columns=1):
    w = 488
    h = 292
    canvas = Image.new("RGB", (columns*w, h*((len(rows)+columns-1)//columns)), "white")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, (label, train, test, distance) in enumerate(rows):
        x, y = (i%columns)*w,(i//columns)*h
        pen.text((x+6,y+4),f"{label} · {distance:.2f} arcsec",fill="black",font=font)
        for j, (split, asset) in enumerate([("Train",train),("Test",test)]):
            left = x + j*240 + 6
            canvas.paste(images[asset], (left,y+28))
            pen.text((left,y+258),f"{split} · GZ2 {asset}",fill="black",font=font)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review-dir", type=Path, help="Optionally save the candidate sheets here")
    args = ap.parse_args()
    audit = json.loads((HERE / "audit.json").read_bytes())
    nearest = []
    for name, label in [("trained_8000_vs_frozen_320","8,000 trained vs 320 tested"),
                        ("all_44352_vs_all_11088","Full published split")]:
        result = audit[name]
        pair = result["closest_pair"]
        nearest.append((label,pair["train"]["asset_id"],pair["test"]["asset_id"],result["closest_separation_arcsec"]))
    rows = [(f"Pair {i+1}", p["train_asset"],p["test_asset"],p["arcsec"])
            for i,p in enumerate(audit["trained_8000_vs_frozen_320"]["field_review_candidates_within_180_arcsec"])]
    all_rows = nearest + (rows if args.review_dir else [])
    images = extract("train",{r[1] for r in all_rows}) | extract("test",{r[2] for r in all_rows})
    draw(nearest, images).save(HERE / "closest-pairs.png")
    if args.review_dir:
        args.review_dir.mkdir(parents=True, exist_ok=True)
        for start in range(0,len(rows),8):
            draw(rows[start:start+8], images, columns=2).save(args.review_dir / f"pairs-{start+1:02d}.jpg",quality=94)


if __name__ == "__main__":
    main()
