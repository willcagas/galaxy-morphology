"""Summarize saved decisions on the same galaxies, with explicit coverage per model."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from score import ARCHIVE_BLOB, HERE, PRIOR, STATE, author_letter, check, digest, read, read_lines, rows_by_id, verified_predictions

sys.path.insert(0, str(HERE.parent / "runner"))
from harness import LABELS
from compare_gpt5 import historical
from stats import paired

LETTERS = "ABCDEFGH"
MODEL_NAMES = {"candidate": "Qwen 3.5 4B, trained", "opus": "Claude Opus 5.5", "astra": "GPT-6 Astra"}
MORPHOLOGY = dict(zip(("round_elliptical", "in_between_elliptical", "cigar_shaped_elliptical", "edge_on",
                       "barred_spirals", "unbarred_spirals", "irregular", "merger"), LETTERS, strict=True))


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def class_summary(ground, predictions, total, expected):
    check(len(predictions) == total and predictions.keys() <= ground.keys(), "Unmatched or missing galaxy")
    check(all(v in (*LETTERS, None) for v in predictions.values()), "Unrecognized prediction")
    matrix = {c: Counter() for c in LETTERS}
    for item, prediction in predictions.items():
        matrix[ground[item]][prediction or "invalid"] += 1
    correct = sum(matrix[c][c] for c in LETTERS)
    check(correct == expected, f"Saved total differs from the per-image results ({correct} vs {expected})")
    classes = {}
    for c in LETTERS:
        n = sum(matrix[c].values())
        called = sum(row[c] for row in matrix.values())
        hits = matrix[c][c]
        classes[c] = {"correct": hits, "actual": n, "predicted": called,
                      "recall": hits / n if n else None, "precision": hits / called if called else None}
    return {"correct": correct, "n": total, "accuracy": correct / total, "by_class": classes,
            "confusion_actual_by_predicted": matrix}


def public_csv(source, path):
    check(git_blob(path.read_bytes()) == source["git_blob_sha1"], f"Public release changed: {path.name}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def comparison_on_shared_60(cache, by_asset, ground):
    release = read(STATE / "additional-published-specialists.json")
    sources = release["sources"]
    catalog = public_csv(sources["test_catalog.csv"], cache / "astrosight-author-zoobot-test-catalog.csv")
    labels = {r["label"]: MORPHOLOGY[Path(r["file_loc"]).parent.name] for r in catalog}
    check(len(labels) == 8, "Paper baseline folder labels differ")
    all_models = {}
    for name, info in release["models"].items():
        src = info["source"]
        rows = public_csv(sources[src], cache / ("astrosight-author-" + src))
        matched = {}
        for row in rows:
            if "id_str" in row:
                reference = catalog[int(row["id_str"])]
                asset = Path(reference["file_loc"]).stem
                gold = labels[reference["label"]]
                best = max(range(8), key=lambda i: float(row[f"class_{i}_pred"]))
                prediction = labels[str(best)]
            elif "GalaxyID" in row:
                asset = row["GalaxyID"]
                gold, prediction = labels[row["class"]], labels[row["pred"]]
            else:
                asset = row.get("galaxy_id") or Path(row["image_path"]).stem
                gold, prediction = MORPHOLOGY[row["true_label"]], MORPHOLOGY[row["predicted_label"]]
            if asset in by_asset:
                key = by_asset[asset]
                check(ground[key] == gold and key not in matched, "Paper baseline ID or class mismatch")
                matched[key] = prediction
        all_models[name] = matched
    first = next(iter(all_models.values()))
    check(all(first.keys() == p.keys() for p in all_models.values()), "Unmatched paper specialist cohorts")
    return {name: class_summary(ground, p, 60, release["models"][name]["matched_correct"])
            for name, p in all_models.items()}


def build(cache, final):
    freeze = read(HERE / "freeze.json")
    check(digest(HERE / "sealed/answers.jsonl") == freeze["sealed_key_sha256"] and
          digest(HERE / "inputs.jsonl") == freeze["public_manifest_sha256"], "Frozen image list or answers changed")
    keys = rows_by_id(read_lines(HERE / "sealed/answers.jsonl"))
    tasks = rows_by_id(read_lines(HERE / "inputs.jsonl"))
    ground = {k: r["letter"] for k, r in keys.items()}
    by_asset = {r["source_asset_id"]: k for k, r in keys.items()}
    check(ground.keys() == tasks.keys() and len(by_asset) == 320, "Expected the original 320 galaxies")
    models = {}
    measured = {}
    primary = read(STATE / "paired-scores.json")["systems"]
    for role, name in MODEL_NAMES.items():
        measured[name] = verified_predictions(role, tasks)
        models[name] = class_summary(ground, measured[name], 320, primary[role]["correct"])
    local = HERE.parent / "vision-probe/spatial8000"
    check(digest(local / "confirmation-predictions.json") ==
          read(local / "confirmation-prediction-receipt.json")["predictions_sha256"], "Local predictions changed")
    local_rows = rows_by_id(read(local / "confirmation-predictions.json"))
    check(all(r["sha256"] == tasks[k]["sha256"] for k, r in local_rows.items()), "Local classifier images differ")
    for method in ("mean", "spatial"):
        predictions = {k: r[method] for k, r in local_rows.items()}
        models["Local Qwen / " + method] = class_summary(
            ground, predictions, 320, read(local / "confirmation-scores.json")[method]["correct"])
    forest = read(STATE / "local-forest-8000.json")
    models["Random forest"] = class_summary(ground, forest["prediction"], 320, forest["correct"])

    specialists = read(STATE / "released-specialists.json")
    archive_path = PRIOR / "sealed/author-predictions.zip"
    check(git_blob(archive_path.read_bytes()) == ARCHIVE_BLOB, "AstroSight predictions changed")
    with ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if "regression" in member or not member.endswith(".jsonl"):
                continue
            name = Path(member).stem
            matched = {}
            for line in archive.open(member):
                r = json.loads(line)
                asset = Path(r["images"][0]["path"]).stem
                if asset in by_asset:
                    k = by_asset[asset]
                    check(k not in matched and ground[k] == author_letter(r["labels"]), "Specialist ID or label mismatch")
                    matched[k] = author_letter(r["response"])
            models[name] = class_summary(ground, matched, 320, specialists[name]["matched_correct"])
            if name == "InternVL2.5_38B_lora":
                measured[name] = matched
    flash_path = cache / "galaxy-astrosight-published-gemini-flash.json"
    flash = read(STATE / "published-gemini-flash.json")
    check(digest(flash_path) == flash["published_results_sha256"], "Published Gemini file changed")
    older = {}
    for name, rows, expected, n in (
        ("Gemini 2.5 Flash (paper)", read(flash_path)["detailed_results"], flash["gemini_flash_correct"], 320),
        ("GPT-5 (paper)", historical().values(), specialists["GPT-5 (paper release)"]["matched_correct"], 319),
    ):
        matched = {}
        for r in rows:
            asset = Path(r["image_path"]).stem
            if asset in by_asset:
                k = by_asset[asset]
                check(k not in matched and ground[k] == r["true_label"], "Historical model label mismatch")
                matched[k] = r["predicted_label"] if r["predicted_label"] in tuple(LETTERS) else None
        older[name] = class_summary(ground, matched, n, expected)

    if final:
        carbon_dir = HERE / "gemini-carbon"
        audit = read(carbon_dir / "final-audit.json")
        check(audit["n"] == 320, "Awaiting independently audited Gemini collection")
        carb = {}
        for k in ground:
            r = read(carbon_dir / "replies" / (k + ".json"))
            check(r["id"] == k and r["complete"] and r["sha256"] == tasks[k]["sha256"], "Wrong Gemini input")
            carb[k] = r["letter"]
        models["Gemini 4 Carbon"] = class_summary(ground, carb, 320, audit["carbon_correct"])
        measured["Gemini 4 Carbon"] = carb
        base = HERE / "base-qwen-comparison/base"
        receipt = read(base / "receipt.json")
        check(digest(base / "results.json") == receipt["sha256"], "Base predictions changed")
        qrows = rows_by_id(read(base / "results.json"))
        check(all(r["sha256"] == tasks[k]["sha256"] for k, r in qrows.items()), "Wrong base image")
        bp = {k: r["prediction"] for k, r in qrows.items()}
        models["Qwen 3.5 4B, untrained"] = class_summary(ground, bp, 320, sum(bp[k] == ground[k] for k in ground))
        measured["Qwen 3.5 4B, untrained"] = bp
    excluded = by_asset["159294"]
    check(read(HERE / "sky-overlap/audit.json")["trained_8000_vs_frozen_320"]["closest_pair"]["test"]["asset_id"]
          == "159294", "Shared field does not match the coordinate audit")
    subset = [k for k in ground if k != excluded]
    sensitivity = {"excluded_image_id": excluded, "n": len(subset), "correct": {
        name: sum(guesses[k] == ground[k] for k in subset) for name, guesses in measured.items()}}
    neighbors = read(HERE / "sky-overlap/audit.json")["trained_8000_vs_frozen_320"]["field_review_candidates_within_180_arcsec"]
    near_ids = {by_asset[p["test_asset"]] for p in neighbors}
    check(len(near_ids) == 9 and excluded in near_ids, "Wider coordinate sensitivity cohort differs")
    far = [k for k in ground if k not in near_ids]
    sensitivity["outside_three_arcmin"] = {"n": len(far), "correct": {
        name: sum(guesses[k] == ground[k] for k in far) for name, guesses in measured.items()}}
    ids = sorted(ground)
    trained = [measured[MODEL_NAMES["candidate"]][k] == ground[k] for k in ids]
    paired_scores = {name: paired(trained, [guesses[k] == ground[k] for k in ids])
                     for name, guesses in measured.items() if name != MODEL_NAMES["candidate"]}
    return {"classes_A_to_H": LABELS, "matched_320": models, "historical_other_settings": older,
            "specialists_on_shared_60": comparison_on_shared_60(cache, by_asset, ground),
            "shared_field_sensitivity": sensitivity, "paired_against_trained_qwen": paired_scores}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-cache", type=Path, default=Path("/private/tmp"))
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    output = build(args.release_cache, args.final)
    if args.final:
        (STATE / "per-class-results.json").write_text(json.dumps(output, indent=2) + "\n")
    print({section: len(rows) for section, rows in output.items() if section != "classes_A_to_H"})
