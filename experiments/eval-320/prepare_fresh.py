"""Freeze an unseen sample for the fixed 8,000-photo checkpoint. No model calls."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OFFICIAL = PROJECT / "official-check"
sys.path.insert(0, str(OFFICIAL))
from freeze import digest, jsonl, pixel_digest, released_image_id, rows, write_once

CACHE = PROJECT / "data/cache"
TRAIN = PROJECT / "training/astrosight-full/frozen"
SALT = "astrosight-independent-after-8000-20261203-v1"
N = 320


def verified(path, checksum):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Source fingerprint changed: {path}")
    return path


def deny_inventory():
    full = json.loads((TRAIN / "audit.json").read_text())
    previous = json.loads((OFFICIAL / "freeze.json").read_text())
    prior_inputs = list(rows(verified(OFFICIAL / "inputs.jsonl", previous["public_manifest_sha256"])))
    prior_key = list(rows(verified(OFFICIAL / "sealed/answers.jsonl", previous["sealed_key_sha256"])))
    if len(prior_inputs) != 256 or {x["id"] for x in prior_inputs} != {x["id"] for x in prior_key}:
        raise ValueError("Prior monitor inventory incomplete")
    known = list(rows(verified(TRAIN / "train-source-map.jsonl", full["source_map_sha256"])))
    prior_assets = {x["source_asset_id"] for x in prior_key}
    denied_assets = prior_assets | {x["source_asset_id"] for x in known}
    denied_jpegs = {x["sha256"] for x in prior_inputs} | {x["sha256"] for x in known}
    denied_pixels = {x["pixels_sha256"] for x in prior_inputs} | {x["rgb_sha256"] for x in known}
    if any(len(s) != 44352 + 256 for s in (denied_assets, denied_jpegs, denied_pixels)):
        raise ValueError("Expected 44,352 training galaxies and 256 distinct monitor galaxies")
    # Every prior project evaluation bundle must be covered by the exclusion inventory.
    past_bundles = {}
    for folder in ("larger-qwen", "runner", "training", "official-check"):
        for path in sorted((PROJECT / folder).rglob("tasks.json")):
            blob = path.read_bytes()
            manifest = json.loads(blob)
            tasks = manifest.values() if isinstance(manifest, dict) else manifest
            if any(v["sha256"] not in denied_jpegs for v in tasks):
                raise ValueError(f"Unaccounted prior project image in {path}")
            past_bundles[path.relative_to(PROJECT).as_posix()] = {"rows": len(manifest), "sha256": digest(blob)}
    return previous, full, prior_assets, denied_assets, denied_jpegs, denied_pixels, past_bundles


def main():
    previous, full, exposed, denied_assets, denied_jpegs, denied_pixels, bundles = deny_inventory()
    files = {name: verified(CACHE / name, full["source_files_sha256"][name]) for name in ("test.jsonl", "test.parquet")}
    assets = [released_image_id(row) for row in rows(files["test.jsonl"])]
    if len(assets) != 11088 or len(set(assets)) != 11088 or set(assets) & denied_assets != exposed:
        raise ValueError("Official test asset inventory changed")
    # Select on released asset IDs alone. No answer, class, diagnostic or prediction enters the ranking.
    eligible = set(assets) - exposed
    ranked = sorted(eligible, key=lambda asset: (digest(f"{SALT}:rank:{asset}".encode()), asset))[:N]
    selected = set(ranked)
    photos = pq.ParquetFile(files["test.parquet"])
    if photos.metadata.num_rows != len(assets):
        raise ValueError("Official test data length mismatch")
    examples = (r for batch in photos.iter_batches(batch_size=256) for r in batch.to_pylist())
    public, gold = {}, {}
    for index, (row, example) in enumerate(zip(rows(files["test.jsonl"]), examples, strict=True)):
        asset = assets[index]
        if asset not in selected:
            continue
        if released_image_id(row) != asset or row["messages"] != example["messages"]:
            raise ValueError("Official answers disagree across releases")
        blob = example["image"]["bytes"]
        jpeg, rgb = digest(blob), pixel_digest(blob)
        if jpeg in denied_jpegs or rgb in denied_pixels:
            raise ValueError("Previously exposed or duplicate test image")
        denied_jpegs.add(jpeg)
        denied_pixels.add(rgb)
        key = "h-" + digest(f"{SALT}:blind:{asset}".encode())[:16]
        rel = f"images/{key}.jpg"
        write_once(HERE / rel, blob)
        public[asset] = {"id": key, "image": rel, "sha256": jpeg, "pixels_sha256": rgb}
        match = re.fullmatch(r"Answer: Based on the image information, option ([A-H]) is selected[.]",
                             row["messages"][1]["content"])
        if not match:
            raise ValueError("Unexpected answer key format")
        gold[asset] = {"id": key, "source_asset_id": asset, "source_test_index": index, "letter": match[1]}
    if len({r["id"] for r in public.values()}) != N:
        raise ValueError("Duplicate blinded ID or missing test image")
    inputs, answers = jsonl([public[a] for a in ranked]), jsonl([gold[a] for a in ranked])
    write_once(HERE / "inputs.jsonl", inputs)
    write_once(HERE / "sealed/answers.jsonl", answers)
    report = {
        "rank_seed": SALT, "screen_count": N, "source_test_count": len(assets),
        "previously_monitored_official_test_count": len(exposed), "fresh_eligible_before_draw": len(eligible),
        "selection": "First 320 by SHA256 of seed + ':rank:' + official asset ID, from unseen test IDs; class ignored",
        "model_predictions_read": 0, "training_source_assets_excluded": full["train_count"],
        "previous_model_bundles_verified_fully_covered_by_exclusions": bundles,
        "public_manifest_sha256": digest(inputs), "sealed_key_sha256": digest(answers),
        "source_files_sha256": {name: full["source_files_sha256"][name] for name in files},
        "previous_public_manifest_sha256": previous["public_manifest_sha256"],
        "training_source_map_sha256": full["source_map_sha256"],
        "published_dataset_commit": previous["published_dataset_commit"], "published_id_commit": previous["published_id_commit"],
        "source_id_overlap": 0, "jpeg_hash_overlap": 0, "decoded_rgb_pixel_hash_overlap": 0,
        "within_sample_pixel_duplicates": 0, "input_size_px": [224, 224],
        "method": "Frozen before model calls; selection uses only official IDs. Model inputs contain no labels or source IDs. Exact authored JPEGs; sealed local labels.",
    }
    write_once(HERE / "freeze.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(f"{len(public)} distinct images frozen from {len(eligible)} eligible; {len(bundles)} prior bundles checked; SHA256 {digest(inputs)}")


if __name__ == "__main__":
    main()
