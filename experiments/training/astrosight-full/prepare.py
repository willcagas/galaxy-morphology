"""Freeze the complete AstroSight classification training split and 256 known monitoring photos."""
from collections import Counter
import hashlib
import io
import json
from itertools import zip_longest
from pathlib import Path
import re
import shutil
import sys
import tempfile

from PIL import Image
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "data"))
from prepare import CACHE, CLASSES, EXPECTED, file_hash, joined_rows

OFFICIAL = ROOT / "official-check"
RUNTIME = {
    "Dockerfile": "19ac7e7a186443b453feb51a25d732796263906916bde39e7ce2839b580dbf8d",
    "decision_harness.py": "f78a0f9054b61d06f8dbe579855db818c6f8e5200ec782c37125c32542161342",
    "harness.py": "40fe707c330645bd41098fffd101777abbf61ff2e2ce53b302b4afdb1627f432",
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def identity(blob):
    with Image.open(io.BytesIO(blob)) as image:
        if (image.format, image.mode, image.size) != ("JPEG", "RGB", (224,224)) or image.getexif() or "comment" in image.info:
            raise ValueError("Unexpected image format/metadata")
        return digest(blob), digest(image.tobytes())


def frozen_jsonl(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Unexpected file {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def record(directory, key, letter, raw_hash, blob, split, tasks, splits):
    if key in tasks or letter not in CLASSES:
        raise ValueError("Duplicate key or unexpected class")
    tasks[key] = {"id": key, "letter": letter, "sha256": raw_hash}
    splits[key] = split
    (directory / "bundle/images" / f"{key}.jpg").write_bytes(blob)


def build(directory):
    for name, expected in EXPECTED.items():
        if not (CACHE / name).is_file() or file_hash(CACHE / name) != expected:
            raise ValueError(f"Missing or changed pinned release file {name}")
    baseline = json.loads((OFFICIAL / "freeze.json").read_text())
    inputs = frozen_jsonl(OFFICIAL / "inputs.jsonl", baseline["public_manifest_sha256"])
    inputs = {r["id"]: r for r in inputs}
    exposed = frozen_jsonl(OFFICIAL / "sealed/answers.jsonl", baseline["sealed_key_sha256"])
    exposed = {r["source_test_index"]: r for r in exposed}
    if len(inputs) != 256 or len(exposed) != 256 or set(inputs) != {r["id"] for r in exposed.values()}:
        raise ValueError("Expected exactly the previous 256 official photos")
    bundle = directory / "bundle"
    (bundle / "images").mkdir(parents=True)
    for name, checksum in RUNTIME.items():
        src = HERE.parent / "state/learn/bundle" / name
        if file_hash(src) != checksum:
            raise ValueError("Completed pilot runtime changed")
        shutil.copyfile(src, bundle / name)

    test_identity = [set(), set(), set()]
    train_identity = [set(), set(), set()]
    tasks, splits = {}, {}
    test_images = (r["image"]["bytes"] for batch in pq.ParquetFile(CACHE/"test.parquet").iter_batches(
        batch_size=256, columns=["image"]) for r in batch.to_pylist())
    with (CACHE/"test.jsonl").open() as lines:
        for index, (line, blob) in enumerate(zip_longest(lines, test_images)):
            if line is None or blob is None:
                raise ValueError("Official test identity manifests disagree")
            row = json.loads(line)
            asset = Path(row["images"][0]).stem
            raw_hash, rgb_hash = identity(blob)
            for value, seen in zip((asset, raw_hash, rgb_hash), test_identity, strict=True):
                if value in seen:
                    raise ValueError("Repeated official test identity")
                seen.add(value)
            if index not in exposed:
                continue
            answer = exposed[index]
            key = answer["id"]
            src = inputs[key]
            label = re.fullmatch(r"Answer: Based on the image information, option ([A-H]) is selected[.]", row["messages"][1]["content"])[1]
            if (asset, label, raw_hash, rgb_hash) != (answer["source_asset_id"], answer["letter"], src["sha256"], src["pixels_sha256"]):
                raise ValueError("Release test row differs from monitoring record")
            if src["image"] != f"images/{key}.jpg" or file_hash(OFFICIAL / src["image"]) != raw_hash:
                raise ValueError("Monitoring image changed")
            record(directory, key, label, raw_hash, blob, "test", tasks, splits)
    if any(len(s) != 11088 for s in test_identity):
        raise ValueError("Incomplete official test identity check")

    with (directory / "train-source-map.jsonl").open("w") as out:
        for index, (asset, letter, blob) in enumerate(joined_rows("train")):
            raw_hash, rgb_hash = identity(blob)
            for value, seen, heldout in zip((asset, raw_hash, rgb_hash), train_identity, test_identity, strict=True):
                if value in seen or value in heldout:
                    raise ValueError("Training image repeated or overlaps official test")
                seen.add(value)
            key = "g-" + digest(f"astrosight-full-v1:{asset}".encode())[:20]
            record(directory, key, letter, raw_hash, blob, "train", tasks, splits)
            out.write(json.dumps({"id":key,"source_asset_id":asset,"train_row":index,"letter":letter,
                                  "sha256":raw_hash,"rgb_sha256":rgb_hash},sort_keys=True)+"\n")
    known = json.loads((ROOT / "galaxy-data/audit.json").read_text())
    dev = [r for s in ("screen","validation") for r in frozen_jsonl(ROOT/"galaxy-data"/f"{s}.jsonl",
           known["manifests_sha256"][s])]
    if len(dev) != 320 or any(r["source_asset_id"] not in train_identity[0] or r["sha256"] not in train_identity[1] for r in dev):
        raise ValueError("Previously reserved development rows missing from full training set")
    counts = {s:dict(sorted(Counter(t["letter"] for k,t in tasks.items() if splits[k]==s).items())) for s in ("train","test")}
    if counts["train"] != dict(zip("ABCDEFGH",[6400,6400,5931,6400,6400,6400,4740,1681], strict=True)) or sum(counts["test"].values()) != 256:
        raise ValueError("Split count mismatch")
    (bundle/"tasks.json").write_text(json.dumps(tasks,sort_keys=True))
    (directory/"splits.json").write_text(json.dumps(splits,sort_keys=True))
    expected = {**RUNTIME, "tasks.json":file_hash(bundle/"tasks.json"),
                **{f"images/{k}.jpg":t["sha256"] for k,t in tasks.items()}}
    actual = {p.relative_to(bundle).as_posix():file_hash(p) for p in bundle.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Unexpected bundle files or changed bytes")
    audit = {"description":"All 44,352 AstroSight classification training galaxies. The test split contains 256 previously evaluated official test galaxies for checkpoint monitoring.",
             "bundle_digest":digest(json.dumps(actual,sort_keys=True).encode()),"bundle_files":len(actual),
             "split_sha256":file_hash(directory/"splits.json"),"source_map_sha256":file_hash(directory/"train-source-map.jsonl"),
             "runtime_sha256":RUNTIME,"source_files_sha256":EXPECTED,"counts_per_class":counts,
             "train_count":44352,"previous_development_rows_in_training":320,"official_test_total":11088,
             "official_test_count_for_monitoring":256,"official_test_count_reserved":10832,
             "train_official_test_overlap":{"source_asset_ids":0,"jpeg_bytes":0,"decoded_rgb":0},
             "train_duplicate_identities":0,"monitor_inputs_sha256":baseline["public_manifest_sha256"],
             "monitor_targets_sha256":baseline["sealed_key_sha256"]}
    (directory/"audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
    return audit


def main():
    frozen = HERE / "frozen"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp) / "frozen"
        audit = build(stage)
        if frozen.exists():
            before = {p.relative_to(frozen):file_hash(p) for p in frozen.rglob("*") if p.is_file()}
            after = {p.relative_to(stage):file_hash(p) for p in stage.rglob("*") if p.is_file()}
            if before != after:
                raise ValueError("Rebuild differs from frozen full release")
        else:
            stage.rename(frozen)
    print(json.dumps(audit,sort_keys=True))


if __name__ == "__main__":
    main()
