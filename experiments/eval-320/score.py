"""Score the frozen 8,000-photo checkpoint once all three collection attempts finish."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "official-check"
STATE = HERE / "run-state"
sys.path.insert(0, str(PRIOR))
from stats import paired
from compare_author import ARCHIVE_BLOB, parse as author_letter

MODELS = {"candidate": "Qwen/Qwen3.5-4B", "astra": "openai/gpt-6-astra",
          "opus": "anthropic/claude-opus-5.5"}
LETTERS = "ABCDEFGH"
CHECKPOINT = "cpt_d14dc0c9-652a-4915-a336-71d53484c59e"
SAMPLE_SIZE = 320
STATS_HASH = "f2a7bb0b8a81020cfa4fb7fdcd3f74a570027b026f69ae16a8d29670f48d3be5"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_by_id(rows, key="id"):
    lookup = {r[key]: r for r in rows}
    check(len(rows) == len(lookup) == SAMPLE_SIZE, "Expected 320 unique records")
    return lookup


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verified_predictions(name, tasks):
    folder = STATE / name
    result = folder / "results.json"
    receipt = read(folder / "receipt.json")
    launch = read(folder / "launch.json")
    expected_checkpoint = CHECKPOINT if name == "candidate" else None
    check(receipt["run_id"] == launch["run_id"]
          and receipt["count"] == SAMPLE_SIZE and receipt["model"] == MODELS[name]
          and receipt["parent_checkpoint_id"] == expected_checkpoint
          and launch["request"].get("parent_checkpoint_id") == expected_checkpoint
          and receipt["sha256"] == digest(result), f"{name} receipt differs")
    rows = rows_by_id(read(result))
    check(rows.keys() == tasks.keys(), f"{name} galaxies differ")
    check(len({r["trajectory_id"] for r in rows.values()}) == SAMPLE_SIZE, f"{name} duplicated a trajectory")
    for key, row in rows.items():
        check(row["model"] == MODELS[name] and row["sha256"] == tasks[key]["sha256"]
              and row["pixels_sha256"] == tasks[key]["pixels_sha256"], f"{name} input differs")
        check(row["prediction"] in (*LETTERS, None), f"{name} invalid stored prediction")
    return {key: row["prediction"] for key, row in rows.items()}


def analyze(answers, predictions):
    ids = sorted(answers)
    flags = {name: [p[k] == answers[k] for k in ids] for name, p in predictions.items()}
    output = {"n": len(ids), "checkpoint": CHECKPOINT, "class_counts": dict(Counter(answers.values())),
              "systems": {}, "comparisons": {}}
    for name, values in flags.items():
        by_class = Counter(answers[k] for k, correct in zip(ids, values) if correct)
        output["systems"][name] = {"correct": sum(values), "accuracy": sum(values) / len(ids),
                                   "correct_by_class": {k: by_class[k] for k in LETTERS},
                                   "invalid_answers": sum(p is None for p in predictions[name].values())}
    eligible = True
    for name in ("astra", "opus"):
        if "candidate" not in flags or name not in flags:
            eligible = False
            continue
        result = paired(flags["candidate"], flags[name])
        result["confirmatory_eligible"] = eligible
        eligible = eligible and result["qwen_minus_opponent_pp"] > 0 and result["exact_two_sided_p"] < .05
        result["confirmed_superiority"] = eligible
        output["comparisons"][name] = result
    return output


def specialist_references(keys):
    archive_path = PRIOR / "sealed/author-predictions.zip"
    data = archive_path.read_bytes()
    blob_hash = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    check(blob_hash == ARCHIVE_BLOB, "Published prediction archive changed")
    references = {}
    with ZipFile(archive_path) as archive:
        for size in ("8B", "38B"):
            releases = {}
            with archive.open(f"InternVL2.5_{size}_lora.jsonl") as stream:
                for line in stream:
                    obj = json.loads(line)
                    asset = Path(obj["images"][0]["path"]).stem
                    check(asset not in releases, "Duplicate author prediction")
                    releases[asset] = author_letter(obj["labels"]), author_letter(obj["response"])
            check(len(releases) == 11088, "Incomplete author release")
            correct = 0
            for row in keys.values():
                label, answer = releases[str(row["source_asset_id"])]
                check(label == row["letter"], "Official label mismatch")
                correct += answer == label
            references[size] = {"correct": correct, "n": len(keys), "accuracy": correct / len(keys)}
    return references


def score():
    selection = read(STATE / "selected.json")
    coverage = read(STATE / "coverage.json")
    frozen = read(HERE / "freeze.json")
    check(coverage.keys() == MODELS.keys() and all(type(x) is bool for x in coverage.values()),
          "Collection has not finished")
    check(selection["checkpoint"] == CHECKPOINT and selection["scorer_sha256"] == digest(Path(__file__))
          and selection["protocol_sha256"] == digest(HERE/"protocol.md")
          and digest(PRIOR/"stats.py") == STATS_HASH, "Frozen method changed")
    manifest = HERE / "inputs.jsonl"
    check(digest(manifest) == frozen["public_manifest_sha256"] == selection["input_sha256"], "Manifest differs")
    tasks = rows_by_id(read_lines(manifest))
    predictions = {name: verified_predictions(name, tasks) for name, complete in coverage.items() if complete}
    key = HERE / "sealed/answers.jsonl"
    check(digest(key) == frozen["sealed_key_sha256"], "Answer key changed")
    keys = rows_by_id(read_lines(key))
    check(keys.keys() == tasks.keys() and all(r["letter"] in tuple(LETTERS) for r in keys.values()),
          "Answer key differs from frozen sample")
    output = analyze({k:r["letter"] for k,r in keys.items()}, predictions)
    output["coverage"] = coverage
    try:
        output["descriptive_specialists"] = specialist_references(keys)
    except (FileNotFoundError, KeyError, ValueError) as error:
        output["unavailable_specialist_comparison"] = str(error)
    output_path = STATE / "paired-scores.json"
    if output_path.exists():
        check(read(output_path) == output, "Existing scores differ")
    else:
        output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return output


if __name__ == "__main__":
    print(json.dumps(score(), indent=2))
