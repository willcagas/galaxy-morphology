"""Compare the native checkpoint and local readout at exactly matched training exposures."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VISION = ROOT / "vision-probe"
sys.path.insert(0, str(VISION / "scale8000"))
from score import fit_prefix
from probe import accuracy, load_features, paired, read_json, require, sha, verify_inputs, write_json


def summarize(truth, predictions, comparators):
    labels = np.array(truth)
    guesses = np.array(predictions)
    return {"matched_exposure_local": accuracy(labels, guesses),
            "comparators": {name: {"accuracy": accuracy(labels, values),
                                   "matched_local_minus_reference": paired(labels, guesses, np.array(values))}
                            for name, values in comparators.items()}}


def main():
    cases, _, audit = verify_inputs()
    matrices = load_features(cases, audit)
    consumed = ROOT / "training/state/consumed.json"
    steps = read_json(consumed)
    require(set(steps) == {str(n) for n in range(1, 33)}, "Unexpected step set")
    require(all(len(ids) == 32 for ids in steps.values()), "Wrong batch size")
    ids = [task for n in range(1, 33) for task in steps[str(n)]]
    require(len(set(ids)) == 774, "Wrong consumed sample")
    lookup = {row["id"]: i for i, row in enumerate(cases["train"])}
    indices = [lookup[task] for task in ids]
    rows = [cases["train"][i] for i in indices]
    model, _ = fit_prefix(rows, matrices["train"][indices], cases, matrices)

    dest = VISION / "scale8000/retrospective256"
    features = dest / "features.npz"
    matched = read_json(dest / "paired-predictions.json")
    require(len(matched) == 256 and len({r["id"] for r in matched}) == 256, "Bad comparison IDs")
    extraction = read_json(dest / "extraction.json")
    require(sha(features) in extraction.values(), "Feature file changed")
    with np.load(features, allow_pickle=False) as z:
        index = dict(zip(z["ids"].tolist(), z["features"].astype(np.float64), strict=True))
        require(set(index) == {r["id"] for r in matched}, "Official ID set mismatch")
        estimates = model.predict(np.array([index[row["id"]] for row in matched])).tolist()
    results = {"retrospective_official_256": summarize(
        [r["letter"] for r in matched], estimates, {"native_step32": [r["comparators"]["native_step32"] for r in matched],
                                                   "local_8000": [r["probe"] for r in matched]})}
    row_predictions = {"retrospective_official_256": dict(zip([row["id"] for row in matched], estimates, strict=True))}

    prior = read_json(VISION / "scale8000/predictions.json")["8000"]["validation"]
    val_rows = cases["validation"]
    require([r["id"] for r in prior] == [r["id"] for r in val_rows], "Validation IDs differ")
    require([r["target"] for r in prior] == [r["letter"] for r in val_rows], "Validation labels differ")
    pred = model.predict(matrices["validation"]).tolist()
    results["validation_256"] = summarize([r["letter"] for r in val_rows], pred,
                                         {"local_8000": [r["prediction"] for r in prior]})
    native = {r["id"]: r for r in read_json(ROOT / "training/state/after-results.json") if r["group"] == "validation"}
    keep = [i for i, row in enumerate(val_rows) if row["id"] in native]
    require(len(keep) == 128 and len(native) == 128, "Expected exactly 128 matched native validation images")
    for i in keep:
        row = val_rows[i]
        captured = native[row["id"]]
        require(captured["image_sha256"] == row["sha256"] and captured["letter"] == row["letter"]
                and captured["verified_pixels"], "Native comparison pixels or labels changed")
    results["validation_native_overlap_128"] = summarize(
        [val_rows[i]["letter"] for i in keep], [pred[i] for i in keep],
        {"native_step32": [native[val_rows[i]["id"]]["prediction"] for i in keep],
         "local_8000": [prior[i]["prediction"] for i in keep]})
    row_predictions["validation_256"] = dict(zip([r["id"] for r in val_rows], pred, strict=True))
    write_json(HERE / "predictions.json", row_predictions)
    results["method"] = {"unique_galaxies": len(set(ids)), "slots": len(ids),
                         "times_used_histogram": dict(Counter(Counter(ids).values())),
                         "class_counts_with_repeats": dict(Counter(r["letter"] for r in rows)),
                         "consumed_ids_sha256": sha(consumed), "protocol_sha256": sha(HERE / "protocol.txt"),
                         "predictions_sha256": sha(HERE / "predictions.json"), "script_sha256": sha(Path(__file__))}
    write_json(HERE / "scores.json", results)
    for name, row in results.items():
        if name != "method":
            print(name, row["matched_exposure_local"]["correct"], {k: (v["accuracy"]["correct"],v["matched_local_minus_reference"]["stratified_bootstrap_95"]) for k,v in row["comparators"].items()})


if __name__ == "__main__":
    main()
