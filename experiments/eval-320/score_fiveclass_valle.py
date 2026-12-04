"""Intersect saved Qwen probabilities with Valle Gómez et al. Zenodo release v1.0.0."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "training/astrosight-full"
CLASSES = ("completely_round", "in_between", "cigar", "edgeon", "spiral")
CSV_URL = "https://zenodo.org/api/records/23693139/files/galaxy_classification_unseen.csv/content"
CSV_MD5 = "bbe608629cdab6aab009ddf9460dc5c5"


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_ids():
    used = []
    for leg in ("initial", "plus32", "to8000"):
        audit = json.loads((TRAINING / "state" / leg / "consumed-audit.json").read_bytes())
        used.extend(case for step in audit["samples_by_step"].values() for _, case in step)
    assert len(used) == len(set(used)) == 8000
    mapping = {r["id"]: r["source_asset_id"] for r in read_rows(TRAINING / "frozen/train-source-map.jsonl")}
    assets = {mapping[k] for k in used}
    assert len(assets) == 8000
    return assets


def run(csv_path):
    assert hashlib.md5(csv_path.read_bytes()).hexdigest() == CSV_MD5
    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    catalog = {r["asset_id"]: r for r in rows}
    assert len(catalog) == len(rows) == 15173
    assert all(r["true_class"] in CLASSES and r["predicted_class"] in CLASSES for r in rows)
    trained = training_ids()
    probs_path = HERE / "run-state/candidate/results.json"
    receipt = json.loads((HERE / "run-state/candidate/receipt.json").read_bytes())
    assert receipt["sha256"] == sha256(probs_path)
    assert receipt["parent_checkpoint_id"] == "cpt_d14dc0c9-652a-4915-a336-71d53484c59e"
    predictions = {r["id"]: r for r in json.loads(probs_path.read_bytes())}
    release_path = HERE / "sealed/answers.jsonl"
    assert sha256(release_path) == json.loads((HERE/"freeze.json").read_bytes())["sealed_key_sha256"]
    keys = read_rows(release_path)
    assert len(keys) == len(predictions) == len({r["source_asset_id"] for r in keys}) == 320
    assert set(predictions) == {r["id"] for r in keys}
    assert trained.isdisjoint(r["source_asset_id"] for r in keys)
    matches = []
    for r in keys:
        asset = r["source_asset_id"]
        if asset not in catalog:
            continue
        scores = predictions[r["id"]]["probabilities"]
        assert set(scores) == set("ABCDEFGH") and abs(sum(scores.values())-1) < 1e-5
        five = [scores[c] for c in "ABCD"] + [scores["E"] + scores["F"]]
        winner = CLASSES[max(range(len(CLASSES)), key=five.__getitem__)]
        source = catalog[asset]
        matches.append({"id": r["id"], "source_asset_id": asset, "external_label": source["true_class"],
                        "qwen": winner, "external_cnn": source["predicted_class"]})
    return {
        "source": "https://doi.org/10.5281/zenodo.23693139", "csv": CSV_URL, "csv_md5": CSV_MD5,
        "predictions_sha256": receipt["sha256"], "asset_join_sha256": sha256(release_path),
        "checkpoint": receipt["parent_checkpoint_id"],
        "design": "Exploratory overlap of an existing 320-galaxy evaluation with the published five-class test population; labels and comparator are the authors' released values. The 320 predictions used the eight-class AstroSight image/prompt configuration.",
        "decoder": "Argmax of P(A), P(B), P(C), P(D), P(E)+P(F), breaking exact ties by this order. No ground-truth class or original G/H label filters.",
        "full_test_labeled": len(catalog), "training_id_overlap": len(trained & catalog.keys()),
        "remaining_by_asset_id": len(catalog.keys()-trained), "cached_predictions": len(keys), "matches": len(matches),
        "matches_overlapping_qwen_training": 0, "support": dict(Counter(r["external_label"] for r in matches)),
        "qwen_correct": sum(r["qwen"] == r["external_label"] for r in matches),
        "cnn_correct": sum(r["external_cnn"] == r["external_label"] for r in matches), "cases": matches,
    }


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    target = HERE / "run-state/five-class-valle-intersection.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print({k: result[k] for k in ("matches", "qwen_correct", "cnn_correct", "training_id_overlap")})
