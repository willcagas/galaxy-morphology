"""Freeze the blind development screen from the two AstroSight releases.

Requires Python, pyarrow and Pillow. Reuses verified local sources in cache/.
The blind filenames and input images contain no class labels or object IDs.
"""
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from urllib.request import urlopen
import shutil

import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
HF_REV = "63c32b9ec566fc784ec389cd436ee593b86854ac"
GIT_REV = "a358413fccca3e6f4ce0ce2086a98a8a327598b2"
CACHE = HERE / "cache"
SEED = "astrosight-frontier-screen-20261202-v1"
CLASSES = dict(zip("ABCDEFGH", [
    "round elliptical", "in-between elliptical", "cigar-shaped elliptical", "edge-on",
    "barred spiral", "unbarred spiral", "irregular", "merger"
]))
EXPECTED = {
    "train.parquet": "84f0b41493a26bb3ac2889f6081581ec14295055f6d47a173fc4893a6c0f977d",
    "test.parquet": "b6af2f1fe6310765515f0b4140c445757d66567d71752f792079f7cee37e9faf",
    "train.jsonl": "499c7bcec55f5ca768504e7bf10a771f7861a1e01af4268d55e68581dc7bdb4c",
    "test.jsonl": "a017dbe7cac2a009a55a814ae817da5283442c7b11de339a895df11a44932aa0"
}


def hash_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(split, kind):
    name = f"{split}.{kind}"
    local = CACHE / name
    if kind == "parquet":
        url = f"https://huggingface.co/datasets/kk1999ddk/galaxy-morphology-classification/resolve/{HF_REV}/data/{split}-00000-of-00001.parquet"
    else:
        url = f"https://raw.githubusercontent.com/ACMISLab/AstroSight/{GIT_REV}/dataset/Galaxy_morphology/{name}"
    if not local.exists():
        tmp = local.with_suffix(".download")
        with urlopen(url, timeout=90) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if file_hash(tmp) != EXPECTED[name]:
            raise ValueError(f"Unexpected content at {url}")
        tmp.replace(local)
    if file_hash(local) != EXPECTED[name]:
        raise ValueError(f"Unexpected local content: {local}")
    return local


def joined_rows(split):
    table = pq.ParquetFile(acquire(split, "parquet"))
    images = (row for group in table.iter_batches(batch_size=256) for row in group.to_pylist())
    with acquire(split, "jsonl").open() as stream:
        for i, (line, example) in enumerate(zip_longest(stream, images)):
            if line is None or example is None:
                raise ValueError(f"Split sizes disagree in {split}")
            entry = json.loads(line)
            if entry["messages"] != example["messages"]:
                raise ValueError(f"Split order mismatch at {split}[{i}]")
            letter = re.fullmatch("Answer: Based on the image information, option ([A-H]) is selected[.]", entry["messages"][1]["content"]).group(1)
            yield Path(entry["images"][0]).stem, letter, example["image"]["bytes"]


def main():
    CACHE.mkdir(exist_ok=True)
    out = HERE / "images"
    out.mkdir(exist_ok=True)
    ids = {s: set() for s in ["train", "test"]}
    hashes = {s: set() for s in ids}
    groups = defaultdict(list)
    train_labels = Counter()
    for split in ["test", "train"]:
        for asset, letter, blob in joined_rows(split):
            digest = hashlib.sha256(blob).hexdigest()
            if asset in ids[split]:
                raise ValueError(f"Duplicate asset within {split}: {asset}")
            ids[split].add(asset)
            hashes[split].add(digest)
            if split == "train":
                train_labels[letter] += 1
                if asset in ids["test"] or digest in hashes["test"]:
                    continue
                rank = hash_text(f"{SEED}:select:{asset}")
                groups[letter].append((rank, asset, digest, blob))
                groups[letter].sort(key=lambda row: row[0])
                del groups[letter][8:]
    assert [len(ids[s]) for s in ["train", "test"]] == [44352, 11088]
    assert all(len(groups[letter]) == 8 for letter in CLASSES)

    records = []
    for letter, group in groups.items():
        for index, (_, asset, digest, blob) in enumerate(group):
            case = f"g-{hash_text(f'{SEED}:blind:{asset}')[:14]}"
            filename = f"images/{case}.jpg"
            with Image.open(io.BytesIO(blob)) as im:
                assert im.format == "JPEG" and im.size == (224, 224)
                assert not im.getexif() and "comment" not in im.info
                im.verify()
            (HERE / filename).write_bytes(blob)
            records.append(dict(id=case, image=filename, label=CLASSES[letter], letter=letter,
                                source_asset_id=asset, sha256=digest, block=index + 1))
    records.sort(key=lambda row: (row["block"],row["id"]))
    assert len({r["sha256"] for r in records}) == len(records)
    assert len({r["id"] for r in records}) == len(records)
    manifest = HERE / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    audit = dict(source_dataset_revision=HF_REV, source_ids_revision=GIT_REV,
                 source_files_sha256=EXPECTED, seed=SEED, inspected_split_counts={s:len(v) for s,v in ids.items()},
                 train_test_asset_id_overlap=len(ids["train"] & ids["test"]),
                 train_test_image_hash_overlap=len(hashes["train"] & hashes["test"]),
                 selection="8 smallest seeded SHA256 per class after excluding test IDs and image hashes; each 8-row block contains one per class",
                 source_train_class_counts=dict(sorted(train_labels.items())),
                 selected_class_counts=dict(Counter(row["label"] for row in records)),
                 manifest_sha256=file_hash(manifest))
    (HERE / "audit.json").write_text(json.dumps(audit,indent=2) + "\n")
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
