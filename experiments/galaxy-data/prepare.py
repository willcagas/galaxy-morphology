"""Freeze a balanced, source-disjoint development pool using the public AstroSight training release."""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as parquet
from PIL import Image

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "data"
sys.path.insert(0, str(SOURCE))
from prepare import CACHE, CLASSES, EXPECTED, file_hash, hash_text, joined_rows

SEED = "astrosight-qwen35-4b-galaxy-pilot-20261202-v1"
TRAIN_PER_CLASS = 512
VALIDATION_PER_CLASS = 32


def pixels(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if image.format != "JPEG" or image.size != (224, 224) or image.mode != "RGB":
            raise ValueError("Unexpected release image")
        if image.getexif() or "comment" in image.info:
            raise ValueError("Unexpected image metadata")
        return hashlib.sha256(image.tobytes()).hexdigest()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def prepare(directory):
    (directory / "images").mkdir()
    previous = json.loads((SOURCE / "audit.json").read_text())
    if previous["train_test_asset_id_overlap"] or previous["train_test_image_hash_overlap"]:
        raise ValueError("Prior source audit found an overlap")
    for name, expected in EXPECTED.items():
        if file_hash(CACHE / name) != expected:
            raise ValueError(f"Pinned release differs for {name}")
    manifest = SOURCE / "manifest.jsonl"
    if file_hash(manifest) != previous["manifest_sha256"]:
        raise ValueError("Screen manifest changed")
    screen = [json.loads(line) for line in manifest.read_text().splitlines()]
    screen_by_id = {r["source_asset_id"]: r for r in screen}
    seen_hashes, seen_pixels = set(), set()
    for item in screen:
        blob = (SOURCE / item["image"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != item["sha256"]:
            raise ValueError("Screen JPEG changed")
        seen_hashes.add(item["sha256"])
        seen_pixels.add(pixels(blob))
        (directory / item["image"]).write_bytes(blob)

    # Read the published test only for image identity. Never read its labels or run a model on it.
    test_pixel_hashes = set()
    test_file = parquet.ParquetFile(CACHE / "test.parquet")
    for batch in test_file.iter_batches(columns=["image"], batch_size=256):
        for item in batch.to_pylist():
            test_pixel_hashes.add(pixels(item["image"]["bytes"]))
    if test_pixel_hashes & seen_pixels:
        raise ValueError("Screen pixels appear in official test")

    groups = defaultdict(list)
    all_assets = set()
    found_screen = set()
    for asset, letter, blob in joined_rows("train"):
        if asset in all_assets:
            raise ValueError(f"Duplicate training asset {asset}")
        all_assets.add(asset)
        digest = hashlib.sha256(blob).hexdigest()
        if asset in screen_by_id:
            s = screen_by_id[asset]
            if s["letter"] != letter or s["sha256"] != digest:
                raise ValueError("Screen/source disagreement")
            found_screen.add(asset)
            continue
        groups[letter].append((hash_text(f"{SEED}:rank:{asset}"), asset, digest, blob))
    if found_screen != set(screen_by_id) or len(all_assets) != 44352:
        raise ValueError("Missing or incorrect source records")

    records = {"validation": [], "train": []}
    rejected = Counter()
    accepted_screen = {r["id"] for r in screen}
    for letter, group in sorted(groups.items()):
        count = 0
        for _, asset, digest, blob in sorted(group):
            if digest in seen_hashes:
                rejected["identical_jpeg"] += 1
                continue
            pixel_sha = pixels(blob)
            if pixel_sha in seen_pixels or pixel_sha in test_pixel_hashes:
                rejected["identical_pixels"] += 1
                continue
            seen_hashes.add(digest)
            seen_pixels.add(pixel_sha)
            role = "validation" if count < VALIDATION_PER_CLASS else "train"
            block = count + 1 if role == "validation" else count - VALIDATION_PER_CLASS + 1
            key = "g-" + hash_text(f"{SEED}:blind:{asset}")[:14]
            filename = f"images/{key}.jpg"
            if key in accepted_screen or (directory / filename).exists():
                raise ValueError("Opaque ID collision")
            (directory / filename).write_bytes(blob)
            records[role].append({"id": key, "image": filename, "letter": letter, "label": CLASSES[letter],
                                  "source_asset_id": asset, "sha256": digest, "block": block})
            count += 1
            if count == TRAIN_PER_CLASS + VALIDATION_PER_CLASS:
                break
        if count != TRAIN_PER_CLASS + VALIDATION_PER_CLASS:
            raise ValueError(f"Insufficient distinct galaxies in class {letter}")
    records["screen"] = screen
    for role, rows in records.items():
        rows.sort(key=lambda r: (r["block"], r["id"]))
        for start in range(0, len(rows), 8):
            if {r["letter"] for r in rows[start:start+8]} != set(CLASSES):
                raise ValueError(f"Unbalanced block in {role}")
        write_jsonl(directory / f"{role}.jsonl", rows)

    all_rows = [r for rows in records.values() for r in rows]
    for field in ["source_asset_id", "sha256", "id"]:
        if len({r[field] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Duplicate {field} across selected galaxies")
    return {
        "seed": SEED, "source_dataset_revision": previous["source_dataset_revision"],
        "source_id_revision": previous["source_ids_revision"], "source_files_sha256": EXPECTED,
        "source_images_used": "All 3 subsets drawn from the authors' training release. Original fixed 64 preserved.",
        "published_test_access": "Used for image identity only. No label or prediction used in selection or scoring.",
        "ordering": "SHA256 seeded per class; first 32 unique reserved for validation, next 512 for training. Each eight-row block spans all eight classes.",
        "source_train_unique_asset_ids": len(all_assets),
        "published_test_row_count": test_file.metadata.num_rows,
        "unique_test_pixel_hashes": len(test_pixel_hashes),
        "any_selected_pixel_sha256_also_in_published_test": bool(seen_pixels & test_pixel_hashes),
        "skipped_duplicate_candidates": dict(rejected),
        "previous_screen_manifest_sha256": previous["manifest_sha256"],
        "counts": {k: len(rows) for k, rows in records.items()},
        "per_class": {k: dict(sorted(Counter(r["letter"] for r in rows).items())) for k, rows in records.items()},
        "manifests_sha256": {k: file_hash(directory / f"{k}.jsonl") for k in records},
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        directory = Path(temporary)
        audit = prepare(directory)
        frozen = OUT / "audit.json"
        if frozen.exists():
            if json.loads(frozen.read_text()) != audit:
                raise ValueError("Rebuilt audit differs from frozen audit")
            for role, digest in audit["manifests_sha256"].items():
                if file_hash(OUT / f"{role}.jsonl") != digest:
                    raise ValueError(f"Frozen {role} manifest differs")
            for path in (directory / "images").iterdir():
                if file_hash(path) != file_hash(OUT / "images" / path.name):
                    raise ValueError("Frozen image changed")
        else:
            (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
            (OUT / "images").mkdir(exist_ok=True)
            shutil.copytree(directory / "images", OUT / "images", dirs_exist_ok=True)
            for filename in ["train.jsonl", "validation.jsonl", "screen.jsonl", "audit.json"]:
                os.replace(directory / filename, OUT / filename)
        print(json.dumps(audit["counts"]))
