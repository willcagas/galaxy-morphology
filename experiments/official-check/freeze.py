"""Prepare 256 blind image inputs and an offline answer key. No model calls."""
import hashlib
import io
import json
import os
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / "data"
DEV = ROOT.parent / "galaxy-data"
SALT = "astrosight-official-confirmation-20261202-v1"
N = 256


def digest(value):
    return hashlib.sha256(value).hexdigest()


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def pixel_digest(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if image.size != (224, 224) or image.mode != "RGB" or image.format != "JPEG":
            raise ValueError("Input does not match published image format")
        if image.getexif() or "comment" in image.info:
            raise ValueError("Unexpected embedded image metadata")
        return digest(image.tobytes())


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Freeze differs from existing artifact {path}")
        return
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as stream:
        stream.write(content)
    os.replace(temp, path)


def jsonl(items):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in items).encode()


def released_image_id(record):
    return Path(record["images"][0]).stem


def main():
    audit = json.loads((DEV / "audit.json").read_text())
    files = {name: PUBLIC / "cache" / name for name in ("test.jsonl", "test.parquet")}
    for name, path in files.items():
        if digest(path.read_bytes()) != audit["source_files_sha256"][name]:
            raise ValueError("Official release no longer matches the freeze")
    # This ranking pass deliberately looks only at the object identifier.
    assets = [released_image_id(record) for record in rows(files["test.jsonl"])]
    if len(assets) != len(set(assets)) or len(assets) != 11088:
        raise ValueError("Official test ID count mismatch")
    ranked = sorted(assets, key=lambda x: (digest(f"{SALT}:rank:{x}".encode()), x))
    chosen = set(ranked[:N])
    asset_deny, jpeg_deny, pixel_deny = set(), set(), set()
    for split in ("train", "validation", "screen"):
        path = DEV / f"{split}.jsonl"
        if digest(path.read_bytes()) != audit["manifests_sha256"][split]:
            raise ValueError(f"Development inventory changed: {split}")
        for record in rows(path):
            blob = (DEV / record["image"]).read_bytes()
            image_sha = digest(blob)
            if image_sha != record["sha256"]:
                raise ValueError("Development image changed")
            asset_deny.add(record["source_asset_id"])
            jpeg_deny.add(image_sha)
            pixel_deny.add(pixel_digest(blob))
    if len(asset_deny) != 4416 or len(jpeg_deny) != 4416 or len(pixel_deny) != 4416:
        raise ValueError("Development inventory is not distinct")

    photos = pq.ParquetFile(files["test.parquet"])
    if photos.metadata.num_rows != len(assets):
        raise ValueError("Split length mismatch")
    examples = (r for batch in photos.iter_batches(batch_size=256) for r in batch.to_pylist())
    inputs, labels = {}, {}
    selected_pixels = set()
    for row_id, (record, example) in enumerate(zip(rows(files["test.jsonl"]), examples, strict=True)):
        asset = released_image_id(record)
        if asset not in chosen:
            continue
        if record["messages"] != example["messages"] or assets[row_id] != asset:
            raise ValueError("Release records disagree")
        blob = example["image"]["bytes"]
        jpeg_sha, pixel_sha = digest(blob), pixel_digest(blob)
        if asset in asset_deny or jpeg_sha in jpeg_deny or pixel_sha in pixel_deny or pixel_sha in selected_pixels:
            raise ValueError("Selected image overlaps development data or another selected image; abort without replacements")
        selected_pixels.add(pixel_sha)
        key = "h-" + digest(f"{SALT}:blind:{asset}".encode())[:16]
        rel = "images/" + key + ".jpg"
        write_once(ROOT / rel, blob)
        inputs[asset] = {"id": key, "image": rel, "sha256": jpeg_sha, "pixels_sha256": pixel_sha}
        match = re.fullmatch(r"Answer: Based on the image information, option ([A-H]) is selected\.",
                             example["messages"][1]["content"])
        if not match:
            raise ValueError("Unknown published answer format")
        labels[asset] = {"id": key, "source_asset_id": asset, "source_test_index": row_id, "letter": match[1]}
    if len({r["id"] for r in inputs.values()}) != N or len(selected_pixels) != N:
        raise ValueError("Incomplete or duplicate official IDs")

    public = jsonl([inputs[a] for a in ranked[:N]])
    key = jsonl([labels[a] for a in ranked[:N]])
    write_once(ROOT / "inputs.jsonl", public)
    write_once(ROOT / "sealed" / "answers.jsonl", key)
    report = {
        "rank_seed": SALT, "selection": "First 256 by SHA256 of seed + ':rank:' + release ID, ignoring class",
        "source_test_count": len(assets), "screen_count": N, "model_predictions_read": 0,
        "public_manifest_sha256": digest(public), "sealed_key_sha256": digest(key),
        "published_dataset_commit": audit["source_dataset_revision"],
        "published_id_commit": audit["source_id_revision"],
        "source_files_sha256": {n: audit["source_files_sha256"][n] for n in files},
        "development_manifests_checked": audit["manifests_sha256"], "development_images_checked": len(asset_deny),
        "source_id_overlap": 0, "jpeg_hash_overlap": 0, "decoded_rgb_pixel_hash_overlap": 0,
        "within_sample_pixel_duplicates": 0, "input_size_px": [224, 224],
        "method": "Selection frozen before labels were attached. Public model inputs omit labels and source IDs. Label key is a separate local file.",
    }
    write_once(ROOT / "freeze.json", (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
