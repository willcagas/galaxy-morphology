"""Run fixed reference models for the blind 256-galaxy comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / "run-state"
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text())


def write_once(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Existing result differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def blind_forest():
    from image_baseline import examples, features
    from sklearn.ensemble import RandomForestClassifier

    source = ROOT / "training/state"
    extension = source / "extension"
    selected = read(extension / "selected.json")
    files = [(source / "consumed.json", 32)]
    if selected["selected"] == "extension32":
        files.append((extension / "consumed.json", 32))
    elif selected["selected"] == "extension64":
        files.extend([(extension / "consumed.json", 49), (extension / "resume/consumed.json", 15)])
    elif selected["selected"] != "step32":
        raise ValueError("Unrecognized training selection")
    used = set()
    for path, steps in files:
        batches = read(path)
        for step in range(1, steps + 1):
            batch = batches[str(step)]
            if len(batch) != 32:
                raise ValueError("Incomplete training batch")
            used.update(batch)
    x, y = examples("train", ids=used)
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=20261202, n_jobs=3)
    forest.fit(x, y)
    manifest = (HERE / "inputs.jsonl").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != read(HERE / "freeze.json")["public_manifest_sha256"]:
        raise ValueError("Blind manifest changed")
    guesses = {}
    for row in map(json.loads, manifest.splitlines()):
        photo = HERE / row["image"]
        if hashlib.sha256(photo.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Expected frozen JPEG")
        guesses[row["id"]] = str(forest.predict([features(photo)])[0])
    if len(guesses) != 256:
        raise ValueError("Incomplete blind predictions")
    write_once(STATE / "tree-blind.json", {"checkpoint":selected["id"], "training_ids":sorted(used), "predictions":guesses})
    print(f"Saved 256 blind tree predictions from {len(used)} unique training galaxies")


def score_references():
    from compare_author import score
    from compare_gpt5 import compare
    from stats import paired
    import numpy as np

    primary = read(STATE / "paired-scores.json")
    guesses = {m:{row["id"]:row["prediction"] for row in read(STATE / m / "results.json")} for m in primary["systems"]}
    result = {"author_38b":score(guesses["candidate"]), "author_gpt5":compare(guesses)}
    forest = read(STATE / "tree-blind.json")
    if forest["checkpoint"] != primary["checkpoint"] or set(forest["predictions"]) != set(guesses["candidate"]):
        raise ValueError("Reference covers a different training or test set")
    key = sorted((json.loads(line) for line in (HERE / "sealed/answers.jsonl").read_text().splitlines()),key=lambda r:r["id"])
    result["forest_training_images"] = len(forest["training_ids"])
    result["versus_forest"] = paired([guesses["candidate"][r["id"]] == r["letter"] for r in key],
                                      [forest["predictions"][r["id"]] == r["letter"] for r in key])
    losses = {}
    for system in ("base", "candidate"):
        probabilities = {row["id"]:row["probabilities"] for row in read(STATE / system / "results.json")}
        losses[system] = np.array([sum((p - int(letter == row["letter"])) ** 2
                                      for letter,p in probabilities[row["id"]].items()) for row in key])
    change = losses["candidate"] - losses["base"]
    rng = np.random.default_rng(20261202)
    interval = np.quantile(rng.choice(change, (20000, len(key))).mean(axis=1), [.025,.975])
    result["qwen_eight_class_brier"] = {
        "base":float(losses["base"].mean()), "trained":float(losses["candidate"].mean()),
        "trained_minus_base":float(change.mean()), "paired_95_interval":interval.tolist(),
        "definition":"Mean sum of eight squared probability errors per image. Lower is better."
    }
    write_once(STATE / "reference-scores.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict-tree","score"])
    if parser.parse_args().action == "predict-tree":
        blind_forest()
    else:
        score_references()
