"""Apply the existing fixed random forest recipe to the same 320 confirmation images."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "vision-probe/scale8000"
sys.path.insert(0, str(ROOT))
from image_baseline import features


def verified(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Changed input at {path}")
    return blob


def main():
    ref = json.loads((OLD / "forest-descriptors.json").read_bytes())
    hashes = ref["manifest_and_code_sha256"]
    verified(ROOT / "image_baseline.py", hashes["feature_code"])
    train = [json.loads(s) for s in verified(ROOT / "galaxy-data/scale8000/manifest.jsonl", hashes["train"]).splitlines()]
    with np.load(io.BytesIO(verified(OLD / "forest-descriptors.npz", ref["cache_sha256"])), allow_pickle=False) as cache:
        if len(train) != 8000 or cache["train_asset_ids"].tolist() != [r["source_asset_id"] for r in train]:
            raise ValueError("Training galaxies in the cache and labels must match exactly")
        forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=20261202, n_jobs=3)
        forest.fit(cache["train"], [r["letter"] for r in train])
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    cases = [json.loads(s) for s in verified(HERE / "inputs.jsonl", freeze["public_manifest_sha256"]).splitlines()]
    guesses = forest.predict([features(io.BytesIO(verified(HERE / r["image"], r["sha256"]))) for r in cases])
    lookup = dict(zip((r["id"] for r in cases), guesses.tolist(), strict=True))
    keys = [json.loads(s) for s in verified(HERE / "sealed/answers.jsonl", freeze["sealed_key_sha256"]).splitlines()]
    if len(lookup) != len(keys) or len(keys) != 320 or {r["id"] for r in keys} != lookup.keys():
        raise ValueError("The predictions must cover the complete confirmation sample")
    if {r["source_asset_id"] for r in keys} & {r["source_asset_id"] for r in train}:
        raise ValueError("Training and confirmation overlap")
    correct = sum(lookup[r["id"]] == r["letter"] for r in keys)
    report = {"model":"46-feature random forest, frozen 8,000-image recipe", "n":len(keys),
              "correct":correct, "prediction":lookup}
    (HERE / "run-state/local-forest-8000.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Random forest {correct}/{len(keys)}")


if __name__ == "__main__":
    main()
