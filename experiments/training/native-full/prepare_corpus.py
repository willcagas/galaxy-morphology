"""Index the published galaxy training images eligible for native decision training."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as parquet


OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "galaxy-data"
sys.path.insert(0, str(DATA))
from scale8000 import CACHE, EXPECTED, HF_REV, file_hash, joined_rows, pixel_hash


def prepare():
    if any(file_hash(CACHE / name) != digest for name, digest in EXPECTED.items()):
        raise ValueError("The authors' release differs from the pinned version")
    original = json.loads((DATA / "audit.json").read_bytes())
    excluded_assets, excluded_pixels = set(), set()
    for split in ("validation", "screen"):
        manifest = DATA / f"{split}.jsonl"
        if file_hash(manifest) != original["manifests_sha256"][split]:
            raise ValueError(f"The reserved {split} split changed")
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            image = (DATA / row["image"]).read_bytes()
            if hashlib.sha256(image).hexdigest() != row["sha256"]:
                raise ValueError("Reserved image bytes changed")
            excluded_assets.add(row["source_asset_id"])
            excluded_pixels.add(pixel_hash(image))
    reserved = len(excluded_assets)
    with (CACHE / "test.jsonl").open() as stream:
        test_assets = {Path(json.loads(line)["images"][0]).stem for line in stream}
    excluded_assets.update(test_assets)
    for batch in parquet.ParquetFile(CACHE / "test.parquet").iter_batches(columns=["image"], batch_size=128):
        excluded_pixels.update(pixel_hash(row["image"]["bytes"]) for row in batch.to_pylist())

    eligible_assets, eligible_pixels = set(), set()
    counts, rejected = Counter(), Counter()
    with TemporaryDirectory(dir=OUT) as temp:
        manifest = Path(temp) / "manifest.jsonl"
        with manifest.open("w") as dest:
            for index, (asset, letter, blob) in enumerate(joined_rows("train")):
                if asset in excluded_assets:
                    rejected["reserved_asset"] += 1
                    continue
                pixels = pixel_hash(blob)
                if pixels in excluded_pixels:
                    rejected["reserved_pixels"] += 1
                    continue
                if asset in eligible_assets or pixels in eligible_pixels:
                    rejected["duplicate_training_photo"] += 1
                    continue
                eligible_assets.add(asset)
                eligible_pixels.add(pixels)
                counts[letter] += 1
                dest.write(json.dumps(dict(train_row=index, letter=letter, source_asset_id=asset,
                                           sha256=hashlib.sha256(blob).hexdigest(), rgb_sha256=pixels),
                                      sort_keys=True) + "\n")
        audit = dict(release=HF_REV, authors_training_rows=sum(rejected.values()) + sum(counts.values()),
                     eligible_training_images=sum(counts.values()), counts_by_class=dict(sorted(counts.items())),
                     reserved_development_images=reserved, excluded_official_test_images=len(test_assets),
                     excluded_training_rows=dict(rejected), manifest_sha256=file_hash(manifest))
        if audit["authors_training_rows"] != 44352 or reserved != 320 or len(test_assets) != 11088:
            raise ValueError("Unexpected published or reserved split")
        path = OUT / manifest.name
        if path.exists() and file_hash(path) != audit["manifest_sha256"]:
            raise ValueError("The frozen full-corpus manifest would change")
        manifest.replace(path)
        audit_file = Path(temp) / "audit.json"
        audit_file.write_text(json.dumps(audit, indent=2) + "\n")
        audit_file.replace(OUT / audit_file.name)
    return audit


if __name__ == "__main__":
    print(json.dumps(prepare()))
