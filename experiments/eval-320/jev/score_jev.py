"""Score a complete Jev run on the frozen 320; all operations are offline."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
sys.path.insert(0, str(PANEL))
import score as original

LETTERS = original.LETTERS
N = original.SAMPLE_SIZE
MODEL = "typesafe/jev-1.14"
CHECK = original.check
REFERENCES = {
    "base_qwen": ("base-qwen-comparison/base", None, 91),
    "trained_qwen": ("run-state/candidate", original.CHECKPOINT, 216),
}


def frozen_images():
    freeze = original.read(PANEL / "freeze.json")
    images = PANEL / "inputs.jsonl"
    CHECK(original.digest(images) == freeze["public_manifest_sha256"], "Manifest changed")
    tasks = original.rows_by_id(original.read_lines(images))
    CHECK(len({r["pixels_sha256"] for r in tasks.values()}) == N, "Duplicate galaxy pixels")
    for k, row in tasks.items():
        CHECK(row["image"] == f"images/{k}.jpg", "Unexpected source filename")
        path = PANEL / row["image"]
        CHECK(original.digest(path) == row["sha256"], f"Source JPEG changed: {k}")
        with Image.open(path) as im:
            CHECK(im.size == (224, 224) and hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                  == row["pixels_sha256"], f"Source pixels changed: {k}")
    return tasks, freeze


def truth_and_qwen(tasks, freeze):
    answer_path = PANEL / "sealed/answers.jsonl"
    CHECK(original.digest(answer_path) == freeze["sealed_key_sha256"], "Changed labels")
    keys = original.rows_by_id(original.read_lines(answer_path))
    CHECK(keys.keys() == tasks.keys() and len({r["source_asset_id"] for r in keys.values()}) == N,
          "Wrong galaxies in answer key")
    truth = {k: row["letter"] for k, row in keys.items()}
    CHECK(set(truth.values()) == set(LETTERS), "Invalid target labels")
    rows = {}
    hashes = {}
    for name, (dirname, checkpoint, expected_correct) in REFERENCES.items():
        folder = PANEL / dirname
        receipt = original.read(folder / "receipt.json")
        launch = original.read(folder / "launch.json")
        result = folder / "results.json"
        hashes[name] = original.digest(result)
        CHECK(receipt["count"] == N and receipt["sha256"] == hashes[name]
              and receipt["run_id"] == launch["run_id"]
              and receipt["model"] == launch["request"]["base_model_slug"] == original.MODELS["candidate"]
              and receipt["parent_checkpoint_id"] == launch["request"].get("parent_checkpoint_id") == checkpoint,
              f"Invalid reference receipt: {name}")
        decisions = original.rows_by_id(original.read(result))
        CHECK(decisions.keys() == tasks.keys() and len({d["trajectory_id"] for d in decisions.values()}) == N,
              f"Invalid reference panel: {name}")
        for k, d in decisions.items():
            CHECK(d["model"] == receipt["model"] and d["mode"] == "decision"
                  and d["prediction"] == d["choice"] and d["sha256"] == tasks[k]["sha256"]
                  and d["pixels_sha256"] == tasks[k]["pixels_sha256"], f"{name} input differs: {k}")
        CHECK(sum(d["prediction"] == truth[k] for k, d in decisions.items()) == expected_correct,
              f"{name} does not reproduce its original score")
        rows[name] = decisions
    return truth, rows, hashes


def metrics(records, truth):
    CHECK(set(records) == set(truth), "Mismatched decisions and labels")
    correct, losses = [], []
    for k in sorted(truth):
        decision, target = records[k], truth[k]
        p, choice = decision["probabilities"], decision["prediction"]
        CHECK(set(p) == set(LETTERS) and choice in p and
              all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in p.values())
              and abs(sum(p.values()) - 1) < 1e-4 and max(p.values()) - p[choice] < 1e-6,
              f"Invalid model probability distribution: {k}")
        correct.append(choice == target)
        losses.append(sum((p[c] - int(c == target)) ** 2 for c in LETTERS))
    brier = np.array(losses)
    by_class = {c: {"n": 0, "correct": 0} for c in LETTERS}
    for k, hit in zip(sorted(truth), correct):
        counts = by_class[truth[k]]
        counts["n"] += 1
        counts["correct"] += int(hit)
    return correct, brier, {"correct": sum(correct), "accuracy": sum(correct) / len(correct),
                            "mean_brier": float(brier.mean()), "by_class": by_class}


def compare(jev, reference):
    # Reuse the original accuracy analysis; relabel the keys for the Jev comparison.
    p = original.paired(jev[0], reference[0])
    diff = jev[1] - reference[1]
    bootstrap = np.random.default_rng(20261203).choice(diff, size=(20000, len(diff))).mean(axis=1)
    return {"only_jev_correct": p["only_qwen"], "only_reference_correct": p["only_opponent"],
            "both_correct": p["both_correct"], "both_wrong": p["both_wrong"],
            "accuracy_difference_pp": p["qwen_minus_opponent_pp"],
            "accuracy_difference_paired_95_pp": p["paired_bootstrap_95_pp"],
            "exact_paired_two_sided_p": p["exact_two_sided_p"],
            "mean_brier_difference": float(diff.mean()),
            "mean_brier_difference_paired_95": np.quantile(bootstrap, [.025, .975]).tolist()}


def read_jev(tasks):
    receipt = original.read(HERE / "trajectory/receipt.json")
    CHECK(receipt["count"] == N, "Incomplete Jev evaluation receipt")
    manifest = HERE / "padded-manifest.jsonl"
    CHECK(original.digest(manifest) == "acf506c34bbc61ee147d224512f0d83aef7c7baed1ce79b06e47a41377aaa696",
          "Frozen padded image manifest changed")
    transport = original.rows_by_id(original.read_lines(manifest))
    CHECK(tasks.keys() == transport.keys(), "Padded and original IDs differ")
    rows = {}
    checksum = hashlib.sha256()
    for k in sorted(tasks):
        source = tasks[k]
        data = (HERE / "results" / f"{k}.json").read_bytes()
        checksum.update(data)
        row = json.loads(data)
        CHECK(row["id"] == k and row["model"] == MODEL and row["sha256"] == source["sha256"]
              and row["pixels_sha256"] == source["pixels_sha256"], f"Wrong Jev model or original image: {k}")
        with Image.open(PANEL / source["image"]) as im:
            padded = Image.new("RGB", (280, 280))
            padded.paste(im.convert("RGB"), (28, 28))
        sent = transport[k]
        CHECK(sent["source_sha256"] == source["sha256"] and sent["source_pixels_sha256"] == source["pixels_sha256"]
              and hashlib.sha256(padded.tobytes()).hexdigest() == row["padded_pixels_sha256"] == sent["pixels_sha256"]
              and row["padded_sha256"] == sent["sha256"],
              f"Padded transport differs: {k}")
        CHECK(isinstance(row["trajectory_id"], str) and row["trajectory_id"]
              and row["eval_run_id"], "Missing Jev trajectory or evaluation identity")
        rows[k] = row
    CHECK(len({d["trajectory_id"] for d in rows.values()}) == N
          and {d["eval_run_id"] for d in rows.values()} == set(receipt["eval_run_ids"])
          and checksum.hexdigest() == receipt["results_digest_sha256"], "Jev receipt differs")
    return rows, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-references", action="store_true",
                        help="Verify existing published references only; do not read Jev decisions")
    args = parser.parse_args()
    tasks, freeze = frozen_images()
    if not args.verify_references:
        files = {f.stem for f in (HERE / "results").glob("*.json")}
        CHECK(not files - tasks.keys(), "Unexpected Jev result IDs")
        if files != tasks.keys() or not (HERE / "trajectory/receipt.json").is_file():
            print(f"Jev responses saved: {len(files)}/{N}; scoring awaits the complete run receipt.")
            return
        jev, receipt = read_jev(tasks)
    truth, refs, hashes = truth_and_qwen(tasks, freeze)
    summaries = {name: metrics(records, truth) for name, records in refs.items()}
    if args.verify_references:
        print(json.dumps({k: v[2] for k, v in summaries.items()}, indent=2))
        return
    test = metrics(jev, truth)
    scores = {"model": MODEL, "n": N, "qwen_checkpoint": original.CHECKPOINT,
              "input_manifest_sha256": freeze["public_manifest_sha256"], "answer_key_sha256": freeze["sealed_key_sha256"],
              "qwen_result_sha256": hashes, "jev_results_digest_sha256": receipt["results_digest_sha256"],
              "jev_eval_run_ids": receipt["eval_run_ids"],
              "scope": "One additional zero-shot comparator on the previously scored 320 Galaxy Zoo 2 images.",
              "preprocessing": "224x224 RGB source centered in a 280x280 black canvas for Jev.",
              "brier": "Per-galaxy sum of eight squared probability errors, averaged across galaxies. Lower is better.",
              "paired_intervals": "20,000 matched-galaxy bootstrap resamples. Differences are Jev minus reference.",
              "models": {"jev": test[2], **{k: v[2] for k, v in summaries.items()}},
              "paired": {k: compare(test, v) for k, v in summaries.items()}}
    from pad_images import store
    picks = {"model": MODEL, "qwen_checkpoint": original.CHECKPOINT,
             "input_manifest_sha256": freeze["public_manifest_sha256"],
             "galaxies": [{"id": k, "label": truth[k], "jev": jev[k]["prediction"],
                           "jev_probabilities": jev[k]["probabilities"],
                           "qwen_base": refs["base_qwen"][k]["prediction"],
                           "qwen_trained": refs["trained_qwen"][k]["prediction"]}
                          for k in sorted(truth)]}
    store(HERE / "predictions-320.json", (json.dumps(picks, sort_keys=True, separators=(",", ":")) + "\n").encode())
    store(HERE / "scores.json", (json.dumps(scores, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
