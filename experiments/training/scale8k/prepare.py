"""Build the native 8,000-image benchmark locally from pinned AstroSight releases."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "galaxy-data"
sys.path.insert(0, str(ROOT / "data"))
from prepare import CACHE, CLASSES, EXPECTED, file_hash, joined_rows


def digest(data):
    return hashlib.sha256(data).hexdigest()


TRAIN_SHA = "a738ec897d9db8959af5917b9cdc453419f4805e2ef1607e0c7dd9fe66dea883"
VAL_SHA = "c1fcb6cc2be9f129c0ac39c2d63728cf879ecfadaaab6dd3a589e83403696cdd"
RUNTIME = {
    "Dockerfile": "19ac7e7a186443b453feb51a25d732796263906916bde39e7ce2839b580dbf8d",
    "decision_harness.py": "f78a0f9054b61d06f8dbe579855db818c6f8e5200ec782c37125c32542161342",
    "harness.py": "40fe707c330645bd41098fffd101777abbf61ff2e2ce53b302b4afdb1627f432",
}


def load_lines(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Unexpected source file {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def build(directory):
    bundle = directory / "bundle"
    (bundle / "images").mkdir(parents=True)
    pilot = HERE.parent / "state" / "learn" / "bundle"
    for name, sha in RUNTIME.items():
        if file_hash(pilot / name) != sha:
            raise ValueError(f"Completed pilot runtime changed: {name}")
        shutil.copyfile(pilot / name, bundle / name)
    train = load_lines(DATA / "scale8000/manifest.jsonl", TRAIN_SHA)
    val = load_lines(DATA / "validation.jsonl", VAL_SHA)
    targets = {r["train_row"]: r for r in train}
    val_assets = {r["source_asset_id"]: r for r in val}
    if len(targets) != 8000 or len(val_assets) != 256:
        raise ValueError("Wrong sample sizes")
    for extension in ("parquet", "jsonl"):
        name = f"train.{extension}"
        if not (CACHE / name).is_file() or file_hash(CACHE / name) != EXPECTED[name]:
            raise ValueError(f"Missing pinned local training release {name}")

    tasks, splits = {}, {}
    assets, jpeg_hashes, rgb_hashes = set(), set(), set()
    for index, (asset, letter, blob) in enumerate(joined_rows("train")):
        selected = targets.get(index)
        if selected is None and asset not in val_assets:
            continue
        if selected is not None and asset in val_assets:
            raise ValueError("Training image overlaps validation")
        raw_sha = digest(blob)
        with Image.open(io.BytesIO(blob)) as im:
            if (im.format, im.size, im.mode) != ("JPEG", (224, 224), "RGB") or im.getexif() or "comment" in im.info:
                raise ValueError(f"Unexpected image or metadata at source row {index}")
            rgb = digest(im.tobytes())
        if selected is not None:
            if (selected["source_asset_id"], selected["letter"], selected["rgb_sha256"]) != (asset, letter, rgb):
                raise ValueError(f"Training source mismatch at {index}")
            key = "g-" + digest(f"scale8000-native-v1:{asset}".encode())[:20]
            split = "train"
        else:
            row = val_assets[asset]
            if (row["letter"], row["label"], row["sha256"]) != (letter, CLASSES[letter], raw_sha):
                raise ValueError(f"Validation source mismatch at {index}")
            key, split = row["id"], "test"
            if row["image"] != f"images/{key}.jpg" or file_hash(DATA / row["image"]) != raw_sha:
                raise ValueError(f"Saved validation image mismatch for {key}")
        if key in tasks or asset in assets or raw_sha in jpeg_hashes or rgb in rgb_hashes:
            raise ValueError(f"Repeated image or ID at source row {index}")
        assets.add(asset)
        jpeg_hashes.add(raw_sha)
        rgb_hashes.add(rgb)
        tasks[key] = {"id": key, "letter": letter, "sha256": raw_sha}
        splits[key] = split
        (bundle / "images" / f"{key}.jpg").write_bytes(blob)

    counts = {split: dict(sorted(Counter(t["letter"] for key, t in tasks.items() if splits[key] == split).items()))
              for split in ("train", "test")}
    if counts != {"train": dict.fromkeys(CLASSES, 1000), "test": dict.fromkeys(CLASSES, 32)}:
        raise ValueError("Missing images or unequal class counts")
    (bundle / "tasks.json").write_text(json.dumps(tasks, sort_keys=True))
    source_digest = {**RUNTIME, "tasks.json": file_hash(bundle / "tasks.json"),
                     **{f"images/{k}.jpg": t["sha256"] for k, t in tasks.items()}}
    actual_digest = {p.relative_to(bundle).as_posix(): file_hash(p) for p in bundle.rglob("*") if p.is_file()}
    if actual_digest != source_digest:
        raise ValueError("Frozen runtime payload differs from source")
    (directory / "splits.json").write_text(json.dumps(splits, sort_keys=True))
    record = {
        "bundle_digest": digest(json.dumps(source_digest, sort_keys=True).encode()),
        "bundle_files": len(source_digest), "counts_per_class": counts,
        "split_sha256": file_hash(directory / "splits.json"),
        "source_train_manifest": TRAIN_SHA, "source_validation_manifest": VAL_SHA,
        "runtime_sha256": RUNTIME, "unique_asset_ids": len(assets), "unique_jpegs": len(jpeg_hashes),
        "unique_rgb_images": len(rgb_hashes), "official_test_images_in_bundle": 0,
        "official_test_exclusion": "Both source manifests previously checked against all official test IDs and pixels.",
    }
    (directory / "audit.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


def main():
    frozen = HERE / "frozen"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp) / "frozen"
        record = build(stage)
        if frozen.exists():
            expected = {p.relative_to(stage): file_hash(p) for p in stage.rglob("*") if p.is_file()}
            actual = {p.relative_to(frozen): file_hash(p) for p in frozen.rglob("*") if p.is_file()}
            if expected != actual:
                raise ValueError("Rebuild differs from existing frozen bundle")
        else:
            stage.rename(frozen)
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
