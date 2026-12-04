"""Compare released AstroSight classification predictions with the frozen 320 galaxy IDs."""
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "official-check"))
from compare_author import ARCHIVE_BLOB, parse
from compare_gpt5 import historical


def main():
    key_path = HERE / "sealed/answers.jsonl"
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    if hashlib.sha256(key_path.read_bytes()).hexdigest() != freeze["sealed_key_sha256"]:
        raise ValueError("The 320-image answer key changed")
    keys = [json.loads(line) for line in key_path.read_bytes().splitlines()]
    if len(keys) != len({r["source_asset_id"] for r in keys}) or len(keys) != 320:
        raise ValueError("Expected 320 unique galaxy IDs")
    results = {}
    archive_path = HERE.parent / "official-check/sealed/author-predictions.zip"
    raw = archive_path.read_bytes()
    if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != ARCHIVE_BLOB:
        raise ValueError("The authors' predictions archive changed")
    with ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            if "regression" in name or not name.endswith(".jsonl"):
                continue
            by_id = {}
            for line in archive.open(name):
                row = json.loads(line)
                asset = Path(row["images"][0]["path"]).stem
                if asset in by_id:
                    raise ValueError(f"Repeated galaxy in {name}")
                by_id[asset] = parse(row["labels"]), parse(row["response"])
            if len(by_id) != 11088:
                raise ValueError(f"Incomplete benchmark in {name}")
            correct = 0
            for row in keys:
                label, choice = by_id[row["source_asset_id"]]
                if label != row["letter"]:
                    raise ValueError(f"Label mismatch in {name}")
                correct += choice == label
            results[Path(name).stem] = dict(
                matched_n=len(keys), matched_correct=correct, release_n=len(by_id),
                release_correct=sum(a == b for a, b in by_id.values()),
            )
    published = historical()
    matches = [r for r in keys if r["source_asset_id"] in published]
    for row in matches:
        ref = published[row["source_asset_id"]]
        if ref["true_label"] != row["letter"] or ref["index"] != row["source_test_index"] + 1:
            raise ValueError("Historical GPT-5 release has different labels or source rows")
    results["GPT-5 (paper release)"] = dict(
        matched_n=len(matches), matched_correct=sum(
            published[r["source_asset_id"]]["predicted_label"] == r["letter"] for r in matches
        ), release_n=len(published), release_correct=sum(
            r["predicted_label"] == r["true_label"] for r in published.values()
        ),
    )
    out = HERE / "run-state/released-specialists.json"
    out.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    for name, r in results.items():
        print(name, f"{r['matched_correct']}/{r['matched_n']}", f"{r['release_correct']}/{r['release_n']}")


if __name__ == "__main__":
    main()
