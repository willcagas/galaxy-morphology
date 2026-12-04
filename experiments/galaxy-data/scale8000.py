"""Freeze distinct, previously unused training photos for a future data-scale experiment."""
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
from prepare import CACHE, EXPECTED, HF_REV, file_hash, joined_rows

SEED = "astrosight-independent-train-scale-8000-v1"


def pixel_hash(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if image.size != (224, 224) or image.mode != "RGB":
            raise ValueError("Unexpected image format")
        return hashlib.sha256(image.tobytes()).hexdigest()


def freeze():
    if any(file_hash(CACHE / name) != digest for name, digest in EXPECTED.items()):
        raise ValueError("Source release changed")
    audit = json.loads((HERE / "audit.json").read_text())
    unavailable = set()
    excluded_pixels = set()
    for split in ("train", "validation", "screen"):
        manifest = HERE / f"{split}.jsonl"
        if file_hash(manifest) != audit["manifests_sha256"][split]:
            raise ValueError(f"Existing {split} changed")
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            unavailable.add(row["source_asset_id"])
            excluded_pixels.add(pixel_hash((HERE / row["image"]).read_bytes()))
    existing = len(unavailable)
    with (CACHE / "test.jsonl").open() as stream:
        test_ids = {Path(json.loads(line)["images"][0]).stem for line in stream}
    unavailable.update(test_ids)
    for batch in pq.ParquetFile(CACHE / "test.parquet").iter_batches(columns=["image"], batch_size=128):
        excluded_pixels.update(pixel_hash(row["image"]["bytes"]) for row in batch.to_pylist())
    candidates = defaultdict(list)
    for index, (asset, letter, blob) in enumerate(joined_rows("train")):
        if asset in unavailable:
            continue
        rank = hashlib.sha256(f"{SEED}:{asset}".encode()).hexdigest()
        candidates[letter].append((rank, asset, index, pixel_hash(blob)))
    frozen = []
    for letter in "ABCDEFGH":
        selected = 0
        for _, asset, index, pixels in sorted(candidates[letter]):
            if pixels in excluded_pixels or asset in unavailable:
                continue
            unavailable.add(asset)
            excluded_pixels.add(pixels)
            frozen.append(dict(block=selected, letter=letter, train_row=index,
                               source_asset_id=asset, rgb_sha256=pixels))
            selected += 1
            if selected == 1000:
                break
        if selected != 1000:
            raise ValueError(f"Too few independent photos for class {letter}")
    frozen.sort(key=lambda r: (r["block"], r["letter"]))
    manifest = "".join(json.dumps(row, sort_keys=True) + "\n" for row in frozen)
    dest = HERE / "scale8000"
    dest.mkdir(exist_ok=True)
    report = dict(revision=HF_REV, split="train", seed=SEED, rows=len(frozen),
                  classes=dict(Counter(r["letter"] for r in frozen)), existing_ids_excluded=existing,
                  official_test_ids_excluded=len(test_ids), disjoint_by=["source_asset_id", "RGB pixels"],
                  manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest())
    for name, content in [("manifest.jsonl", manifest),
                          ("audit.json", json.dumps(report, indent=2) + "\n")]:
        path = dest / name
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Rebuild disagrees with frozen {name}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)
    print(json.dumps(report))


if __name__ == "__main__":
    freeze()
