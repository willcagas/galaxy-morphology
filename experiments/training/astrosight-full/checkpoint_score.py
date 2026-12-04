"""Read existing validation trajectories for the native 44k runs. No job submissions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from monitor import groups
from experiment import MODEL, client, dump, read, save

OFFICIAL = HERE.parent.parent / "official-check"
STATE = HERE / "state"
OUT = STATE / "initial"
LETTERS = "ABCDEFGH"
CHILD_REQUIRED_CORRECT = 156


def inputs():
    splits = read(HERE / "frozen/splits.json")
    tasks = read(HERE / "frozen/bundle/tasks.json")
    monitor = {k: tasks[k] for k, group in splits.items() if group == "test"}
    expected = [json.loads(s) for s in (OFFICIAL / "inputs.jsonl").read_text().splitlines()]
    labels = [json.loads(s) for s in (OFFICIAL / "sealed/answers.jsonl").read_text().splitlines()]
    if not len(monitor) == len(expected) == len(labels) == 256:
        raise ValueError("Monitoring sample must contain exactly 256 galaxies")
    if ({k: v["sha256"] for k, v in monitor.items()} != {r["id"]: r["sha256"] for r in expected}
            or {k: v["letter"] for k, v in monitor.items()} != {r["id"]: r["letter"] for r in labels}):
        raise ValueError("Official monitoring images or labels differ")
    return monitor


def references(monitor):
    answer = {}
    for name in ("base", "candidate", "astra", "opus"):
        rows = read(OFFICIAL / "run-state" / name / "results.json")
        if len(rows) != 256 or {r["id"] for r in rows} != set(monitor):
            raise ValueError(f"Incomplete saved reference {name}")
        for r in rows:
            if r["sha256"] != monitor[r["id"]]["sha256"]:
                raise ValueError("Reference image differs from the frozen monitor image")
        answer[name] = {r["id"]: r["prediction"] for r in rows}
    return answer


def author_references(monitor):
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    from compare_author import ARCHIVE_BLOB, parse
    archive = OFFICIAL / "sealed/author-predictions.zip"
    blob = archive.read_bytes()
    blob_id = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
    if blob_id != ARCHIVE_BLOB:
        raise ValueError("Authors' release differs from the frozen archive")
    labels = [json.loads(s) for s in (OFFICIAL / "sealed/answers.jsonl").read_text().splitlines()]
    sources = {r["source_asset_id"]:r["id"] for r in labels}
    refs = {}
    with ZipFile(archive) as handle:
        for size, total_correct in (("8B",8970),("38B",9196)):
            predictions = {}
            seen = set()
            correct = 0
            with handle.open(f"InternVL2.5_{size}_lora.jsonl") as stream:
                for line in stream:
                    example = json.loads(line)
                    source = Path(example["images"][0]["path"]).stem
                    if source in seen:
                        raise ValueError("Duplicate asset in the authors' predictions")
                    seen.add(source)
                    target, prediction = parse(example["labels"]), parse(example["response"])
                    correct += target == prediction
                    if source in sources:
                        k = sources[source]
                        if monitor[k]["letter"] != target:
                            raise ValueError("Released model's image or label differs")
                        predictions[k] = prediction
            if len(seen) != 11088 or correct != total_correct or set(predictions) != set(monitor):
                raise ValueError("Authors' prediction coverage or released accuracy differs")
            refs[f"astrosight_{size.lower()}_lora"] = predictions
    return refs


def report(records, refs):
    n = len(records)
    flags = {key: r["prediction"] == r["letter"] for key, r in records.items()}
    result = {"n": n, "expected": 256, "complete": n == 256, "correct": sum(flags.values()),
              "half_brier": sum(r["brier"] for r in records.values()) / (2*n) if n else None}
    if n == 256:
        result["comparisons"] = {}
        for name, preds in refs.items():
            if not set(records).issubset(preds):
                continue  # The detailed summary compares all such references on matched photos.
            others = {k: preds[k] == r["letter"] for k, r in records.items()}
            wins = sum(flags[k] and not others[k] for k in flags)
            losses = sum(others[k] and not flags[k] for k in flags)
            discordant = wins + losses
            p = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses)+1)) / 2**discordant)
            result["comparisons"][name] = dict(reference_correct=sum(others.values()), only_checkpoint=wins,
                                                only_reference=losses, paired_two_sided_p=p)
    return result


def compare_available(monitor, candidate, references):
    """Retain all 256 galaxies in conservative bounds when a trajectory timed out."""
    complete = set(monitor)
    truth = {k: v["letter"] for k,v in monitor.items()}
    scored = {key: row["prediction"] for key, row in candidate.items()}
    output = {}
    for name, refs in references.items():
        common = sorted(scored.keys() & refs.keys())
        fixed = sum(scored[k] == truth[k] and refs[k] != truth[k] for k in common)
        broken = sum(scored[k] != truth[k] and refs[k] == truth[k] for k in common)
        changed = fixed + broken
        exact_p = min(1., 2*sum(math.comb(changed,i) for i in range(min(fixed,broken)+1))/2**changed)
        candidate_correct = sum(v == truth[k] for k,v in scored.items())
        reference_correct = sum(v == truth[k] for k,v in refs.items())
        low = candidate_correct - (reference_correct + len(complete - refs.keys()))
        high = candidate_correct + len(complete - scored.keys()) - reference_correct
        output[name] = {
            "common_n": len(common), "candidate_correct_on_common": sum(scored[k]==truth[k] for k in common),
            "reference_correct_on_common": sum(refs[k]==truth[k] for k in common), "fixed": fixed, "broken": broken,
            "common_delta_pp": 100*(fixed-broken)/len(common) if common else None,
            "conditional_exact_p": exact_p if common else None,
            "full_256_delta_bounds_pp": [100*low/256,100*high/256]}
    return output


def summarize(steps, monitor, refs, *, out=OUT, parent_records=None):
    prior = {}
    for step in steps:
        path = out / f"checkpoint-score-{step}.json"
        if not path.exists():
            print(json.dumps({"step": step, "status": "awaiting validation"}))
            continue
        data = read(path)
        candidate = data["records"]
        pairings = compare_available(monitor, candidate, refs | prior)
        summary = {"step":step, "metrics":data["metrics"], "comparisons_on_available":pairings}
        if parent_records is not None:
            if str(OFFICIAL) not in sys.path:
                sys.path.insert(0, str(OFFICIAL))
            from stats import paired
            for name, predictions in (refs | prior).items():
                common = sorted(candidate.keys() & predictions.keys())
                if common:
                    interval = paired([candidate[k]["prediction"] == monitor[k]["letter"] for k in common],
                                      [predictions[k] == monitor[k]["letter"] for k in common])
                    pairings[name]["paired_bootstrap_95_pp"] = interval["paired_bootstrap_95_pp"]
            common = sorted(candidate.keys() & parent_records.keys())
            if common:
                base_loss = sum(parent_records[k]["brier"] for k in common) / (2*len(common))
                new_loss = sum(candidate[k]["brier"] for k in common) / (2*len(common))
                summary["same_photos_probability_check"] = {
                    "n": len(common), "parent_half_brier": base_loss, "current_half_brier": new_loss,
                    "delta_current_minus_parent": new_loss-base_loss,
                    "identical_predictions": sum(candidate[k]["prediction"]==parent_records[k]["prediction"] for k in common),
                    "identical_probability_vectors": sum(candidate[k]["probs"]==parent_records[k]["probs"] for k in common)}
                if step == 32 and out.name == "plus32":
                    endings = data["metrics"]["termination_counts"]
                    settled = sum(endings.values()) == 256 and not ({"NONE","None"} & set(endings))
                    passed = data["metrics"]["correct"] >= CHILD_REQUIRED_CORRECT and new_loss <= base_loss
                    summary["original_descriptive_threshold"] = {
                        "minimum_verified_correct_of_256": CHILD_REQUIRED_CORRECT,
                        "verified_correct": data["metrics"]["correct"], "missing": 256-len(common),
                        "half_brier_no_worse_than_parent_on_common": new_loss <= base_loss,
                        "threshold": ("met" if passed else "missed") if settled else "pending",
                        "determines_spending": False}
        save(out / f"paired-score-{step}.json",summary)
        print(json.dumps(summary))
        prior[f"same_run_step_{step}"] = {k:r["prediction"] for k,r in candidate.items()}


def scored(record, task, tid):
    components = record["reward_components"]
    by_name = {w["name"]: w for w in components}
    if len(by_name) != len(components):
        raise ValueError(f"Duplicate reward components on {tid}")
    log = json.loads(by_name["accuracy"]["explanation"])
    if (log["valid"], log["id"], log["letter"], log["image_sha256"], log["model"]) != (
            True, task["id"], task["letter"], task["sha256"], MODEL):
        raise ValueError(f"Validation trajectory {tid} failed the identity check")
    probs, pred, truth = log["probabilities"], log["prediction"], task["letter"]
    if (set(probs) != set(LETTERS) or pred not in probs
            or not all(0 <= v <= 1 for v in probs.values()) or abs(sum(probs.values())-1) > 1e-5
            or probs[pred] < max(probs.values())-1e-6):
        raise ValueError(f"Invalid decision in {tid}")
    brier = sum((probs[k] - (k == truth))**2 for k in LETTERS)
    if (any(by_name[f"decision.outcome.{i}"]["value"] != (k == truth) for i,k in enumerate(LETTERS))
            or by_name["accuracy"]["value"] != (pred == truth)
            or not all(math.isclose(v, brier, abs_tol=1e-6) for v in (log["brier"], by_name["brier"]["value"]))):
        raise ValueError(f"Inconsistent grading in {tid}")
    return {"letter": truth, "prediction": pred, "probs": probs, "brier": brier, "trajectory_id": tid}


def collect(c, rid, step, mapping, monitor, refs, *, all_rows=None, out=OUT):
    path = out / f"checkpoint-score-{step}.json"
    refs = dict(refs)
    for other_path in out.glob("checkpoint-score-*.json"):
        other_step = int(other_path.stem.split("-")[-1])
        if other_step < step:
            other = read(other_path)
            if other["run_id"] == rid and other["metrics"]["complete"] and set(other["records"]) == set(monitor):
                refs[f"same_run_step_{other_step}"] = {k: r["prediction"] for k, r in other["records"].items()}
    existing = read(path) if path.exists() else {}
    if existing and (existing["run_id"], existing["step"]) != (rid, step):
        raise ValueError("Existing validation cache has a different run identity")
    complete_refs = {name for name, preds in refs.items() if set(monitor).issubset(preds)}
    if existing.get("metrics", {}).get("complete") and set(existing["metrics"]["comparisons"]) == complete_refs:
        return existing["metrics"]
    previous = existing.get("records", {})
    if all_rows is None:
        all_rows = groups(c, rid, step, "eval")
    rows = {}
    for g in all_rows:
        key = mapping[g["task_id"]]
        if key not in monitor or key in rows:
            raise ValueError(f"Unexpected or duplicate validation case {key}")
        rows[key] = g
    def retrieve(key):
        tid = rows[key]["trajectory_id"]
        if key in previous and previous[key]["trajectory_id"] == tid:
            return key, previous[key]
        row = dump(c.trajectories.retrieve(tid, include_reward_components=True))
        return key, scored(row, monitor[key], tid)
    done = [key for key, g in rows.items() if g["termination_reason"] == "ENV_DONE"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = dict(pool.map(retrieve, done))
    metrics = report(records, refs)
    metrics["termination_counts"] = dict(Counter(str(r["termination_reason"]) for r in all_rows))
    if all_rows:
        save(path, {"run_id": rid, "step": step, "metrics": metrics, "records": records})
    return metrics


def follow(c, rid, steps, mapping, monitor, refs, *, out=OUT):
    pending = set(steps)
    terminal_since = None
    while pending:
        progress = c.rl.runs.progress(rid)
        terminal = progress.status in {"succeeded", "completed", "cancelled", "failed", "error"}
        if terminal and terminal_since is None:
            terminal_since = time.monotonic()
        terminal_settled = terminal and time.monotonic() - terminal_since >= 120
        for step in sorted(pending):
            if step > progress.completed_steps and not terminal_settled:
                continue
            rows = groups(c, rid, step, "eval")
            if len(rows) > 256:
                raise ValueError(f"Validation {step} has more than 256 groups")
            fully_observed = len(rows) == 256 and all(
                r["termination_reason"] not in (None, "NONE") for r in rows)
            if not fully_observed and not terminal_settled:
                continue
            metrics = collect(c, rid, step, mapping, monitor, refs, all_rows=rows, out=out)
            print(json.dumps({"step": step, **metrics}), flush=True)
            pending.remove(step)
        if pending:
            time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("initial","plus32","to8000"), default="initial")
    parser.add_argument("--step", type=int, action="append")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--follow", action="store_true", help="Wait for existing validation rounds")
    parser.add_argument("--summarize", action="store_true", help="Compare locally saved predictions including missing-result bounds")
    args = parser.parse_args()
    monitor = inputs()
    refs = references(monitor)
    child = args.stage != "initial"
    rounds = (0,32) if child else (0,48,96)
    out = STATE / args.stage
    if args.stage == "to8000":
        receipt = read(out / "train-launch.json")
        n = receipt["additional_updates"]
        rounds = tuple(receipt["validation_local_steps"])
        if n != receipt["request"]["options"]["num_steps"] or rounds != (0,(n+1)//2,n):
            raise ValueError("Continuation validation schedule differs from its request")
    steps = tuple(dict.fromkeys(args.step or rounds))
    if not set(steps).issubset(rounds):
        parser.error(f"Allowed validation steps for stage {args.stage}: {rounds}")
    parent_id, parent_records = None, None
    parent_specs = [(OUT,96,"parent_step_96")] if child else []
    if args.stage == "to8000":
        parent_specs.append((STATE/"plus32",32,"parent_step_128"))
    for folder, end, name in parent_specs:
        parent = read(folder / f"checkpoint-{end}.json")
        scored_parent = read(folder / f"checkpoint-score-{end}.json")
        parent_records = scored_parent["records"]
        if (not parent_records or parent["step_index"] != end or scored_parent["step"] != end
                or parent["training_run_id"] != scored_parent["run_id"] or parent["base_model_slug"] != MODEL
                or not set(parent_records).issubset(monitor)
                or any(r["letter"] != monitor[k]["letter"] for k,r in parent_records.items())):
            raise ValueError("Saved parent predictions do not match their checkpoint")
        if folder == OUT and set(parent_records) != set(monitor):
            raise ValueError("Parent step-96 predictions are incomplete")
        refs[name] = {k:r["prediction"] for k,r in parent_records.items()}
        parent_id = parent["checkpoint_id"]
    if args.preflight:
        print(json.dumps({k: sum(pred == monitor[i]["letter"] for i, pred in v.items()) for k,v in refs.items()}))
        return
    if args.summarize:
        if args.stage == "to8000":
            refs.update(author_references(monitor))
        summarize(steps, monitor, refs, out=out, parent_records=parent_records)
        return
    receipt = read(out / "train-launch.json")
    if receipt["request"].get("parent_checkpoint_id") != parent_id:
        raise ValueError("Training receipt identifies a different parent checkpoint")
    if child and (receipt["source_run"],receipt["source_local_step"]) != (parent["training_run_id"],parent["step_index"]):
        raise ValueError("Training receipt source differs from previous run")
    upload = read(STATE / "upload.json")
    mapping = read(STATE / "remote.json")
    if receipt["request"]["bench_id"] != upload["bench_id"] or len(mapping) != 44608:
        raise ValueError("Run receipt differs from uploaded full-pool benchmark")
    c = client()
    rid = receipt["run_id"]
    run = c.rl.runs.retrieve(rid)
    if (run.training_run_id, run.bench_id, run.base_model_slug, run.parent_checkpoint_id) != (
            rid, upload["bench_id"], MODEL, parent_id):
        raise ValueError("Remote run identity differs")
    if args.follow:
        follow(c, rid, steps, mapping, monitor, refs, out=out)
        return
    for step in steps:
        print(json.dumps({"step": step, **collect(c, rid, step, mapping, monitor, refs, out=out)}), flush=True)


if __name__ == "__main__":
    main()
