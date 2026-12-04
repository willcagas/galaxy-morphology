"""Recount the published 320-image comparison using only files in this repository."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = "qwen3.5-4b_trained"
BASE = "qwen3.5-4b_base"
JEV = "jev-1.14"
NAMES = {
    TRAINED: "Qwen 3.5 4B, trained",
    BASE: "Qwen 3.5 4B, untrained",
    "gpt-6-astra": "GPT-6 Astra",
    "claude-opus-5.5": "Claude Opus 5.5",
    "gemini-4-carbon": "Gemini 4 Carbon",
    JEV: "Jev 1.14",
    "astrosight-internvl2.5-38b-lora": "InternVL2.5_38B_lora",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((HERE / path).read_bytes())


def keyed(rows):
    records = {row["id"]: row for row in rows}
    require(len(records) == len(rows) == 320, "Expected exactly 320 distinct galaxies")
    return records


def frozen_rows(path, expected_hash):
    blob = (HERE / path).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == expected_hash, f"{path} differs from its frozen digest")
    return keyed([json.loads(line) for line in blob.splitlines()])


def main():
    atlas = read("predictions-320.json")
    freeze = read("freeze.json")
    summary = read("run-state/per-class-results.json")
    jev_summary = read("jev/scores.json")
    catalog = keyed(atlas["galaxies"])
    jev = keyed(read("jev/predictions-320.json")["galaxies"])
    truth = frozen_rows("sealed/answers.jsonl", freeze["sealed_key_sha256"])
    inputs = frozen_rows("inputs.jsonl", freeze["public_manifest_sha256"])
    require(catalog.keys() == truth.keys() == inputs.keys() == jev.keys(), "Galaxy IDs differ between files")
    require(set(NAMES) == set(atlas["accuracy"]), "Published models differ from the results table")
    choices = set("ABCDEFGH")
    for key, row in catalog.items():
        require(row["label"] == truth[key]["letter"] and row["label"] in choices
                and row["gz2_asset_id"] == truth[key]["source_asset_id"], f"Label or source ID differs on {key}")
        require(all(row[m] is None or row[m] in choices for m in NAMES), f"Invalid choice on {key}")
        require((row["label"], row[JEV], row[BASE], row[TRAINED]) ==
                (jev[key]["label"], jev[key]["jev"], jev[key]["qwen_base"], jev[key]["qwen_trained"]),
                f"Jev follow-up and original export disagree on {key}")
    print("Model                              Correct    Accuracy     Paired p vs trained Qwen")
    for model, name in NAMES.items():
        flags = [r[model] == r["label"] for r in catalog.values()]
        correct = sum(flags)
        require(atlas["accuracy"][model] == f"{correct}/320", f"{name} published accuracy differs")
        if model == JEV:
            counts = jev_summary["models"]["jev"]
        else:
            counts = summary["matched_320"][name]
        require(correct == counts["correct"], f"{name} result differs from its saved score")
        for letter in sorted(choices):
            hits = sum(r[model] == letter == r["label"] for r in catalog.values())
            require(hits == counts["by_class"][letter]["correct"], f"{name} class {letter} count differs")
        p_text = "—"
        if model != TRAINED:
            paired = [(r[TRAINED] == r["label"], f) for r, f in zip(catalog.values(), flags)]
            wins = sum(a and not b for a, b in paired)
            losses = sum(b and not a for a, b in paired)
            disagreements = wins + losses
            p = min(1.0, 2 * sum(math.comb(disagreements, i) for i in range(min(wins, losses) + 1)) / 2**disagreements)
            if model == JEV:
                comp = jev_summary["paired"]["trained_qwen"]
                saved = comp["only_reference_correct"], comp["only_jev_correct"], comp["exact_paired_two_sided_p"]
            else:
                comp = summary["paired_against_trained_qwen"][name]
                saved = comp["only_qwen"], comp["only_opponent"], comp["exact_two_sided_p"]
            require((wins, losses) == saved[:2] and math.isclose(p, saved[2]), f"{name} paired result differs")
            p_text = f"{p:.3g}"
        print(f"{name:<34} {correct:>3}/320  {correct/320:>8.2%}     {p_text}")


if __name__ == "__main__":
    main()
