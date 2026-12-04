"""Read progress and posted charges for the full-pool, 96-update trial."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import MODEL, client, dump, read, save
from monitor import groups

ACTIVE = {"pending", "queued", "starting", "running", "cancel_signaled", "cancelling", "canceling"}


def billing_row(c, run_id):
    offset = 0
    while True:
        page = c.billing.list_run_costs(limit=50, offset=offset, sort="launch_at", order="desc")
        for row in page.items:
            if row.run_id == run_id:
                return dump(row)
        if len(page.items) < 50:
            return None
        offset += len(page.items)


def snapshot(c, receipt_path):
    receipt = read(receipt_path)
    rid = receipt["run_id"]
    request = receipt["request"]
    upload = read(HERE / "state" / "upload.json")
    if request["bench_id"] != upload["bench_id"] or upload["bundle_digest"] != read(HERE / "frozen/audit.json")["bundle_digest"]:
        raise ValueError("Receipt differs from the frozen full-pool upload")
    run = c.rl.runs.retrieve(rid)
    progress = c.rl.runs.progress(rid)
    if (run.training_run_id != rid or progress.training_run_id != rid or run.bench_id != request["bench_id"]
            or run.base_model_slug != MODEL or run.parent_checkpoint_id is not None
            or run.display_name != request["display_name"]):
        raise ValueError("Run identity differs from the requested base-model trial")
    opts = dump(run.options)
    expected = dict(num_steps=96, algorithm="rlcd", batch_size=32, group_size=1,
                    learning_rate=0.00006, val_num_tasks=256, val_interval_steps=48)
    for key, value in expected.items():
        if opts.get(key) != value or request["options"].get(key) != value:
            raise ValueError(f"Unexpected requested or resolved {key}")

    measured = [dump(m) for m in c.rl.runs.list_step_metrics(rid)]
    metrics = sorted((m for m in measured if m.get("brier_loss") is not None), key=lambda m: m["step"])
    latest = metrics[-1] if metrics else {}
    cost = billing_row(c, rid)
    posted = None if cost is None else cost["cents"] / 100
    historical = read(HERE.parent / "scale8k/cost-and-coverage.json")["usd_per_step"]
    remaining = max(0, 96 - progress.completed_steps)
    state = dict(as_of_utc=datetime.now(timezone.utc).isoformat(), run_id=rid,
                 progress=dump(progress), latest_brier_step=latest.get("step"),
                 latest_training_brier=latest.get("brier_loss"), latest_learning_rate=latest.get("learning_rate"),
                 posted_run_usd=posted, billing_entry=cost, historical_remaining_steps_usd=historical * remaining)
    # A delayed charge can increase the final bill. Never treat a missing entry as a $0 bill.
    state["historical_total_or_posted_plus_remaining_usd"] = max(
        96 * historical, (posted or 0) + historical * remaining)
    monitor_costs = read(HERE.parent.parent / "official-check/run-state/galaxy-costs.json")["items"].values()
    reference = [r["cents"] / 100 / 192 for r in monitor_costs if r["name"] in
                 ("galaxy-Qwen4B-RLCD-base", "galaxy-Qwen4B-RLCD-after")]
    if len(reference) != 2:
        raise ValueError("Expected the two earlier evaluation billing references")
    # Keep the full validation allowance while active even if one round has already posted.
    allowance = 768 * max(reference) if progress.status in ACTIVE else 0
    projection = state["historical_total_or_posted_plus_remaining_usd"] + allowance
    state["forecast_with_extra_validation_allowance_usd"] = projection
    state["exceeds_monitored_6_usd"] = projection > 6 or (posted is not None and posted > 6)
    if progress.failure:
        state["failure"] = dump(progress.failure)
    save(receipt_path.parent / "spend-and-progress.json", state)
    return {k: v for k, v in state.items() if k != "billing_entry"}


def consumed_photos(c, receipt_path, state, *, live=False, parent_audit=None, ancestors=()):
    active = state["progress"]["status"] in ACTIVE
    if active and not live:
        raise ValueError("A final photo count needs a terminal run")
    run_id = state["run_id"]
    upload = read(HERE / "state/upload.json")
    mapping = read(HERE / "state/remote.json")
    digest = sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != upload["remote_mapping_sha256"]:
        raise ValueError("Remote task mapping differs from its upload receipt")
    splits = read(HERE / "frozen/splits.json")
    tasks = read(HERE / "frozen/bundle/tasks.json")
    if set(mapping.values()) != set(splits) or len(mapping) != len(splits):
        raise ValueError("Remote task mapping differs from splits")

    def samples(step):
        used = [g for g in groups(c, run_id, step, "training") if g["in_training_batch"]]
        rows = [(r["trajectory_id"], mapping[r["task_id"]]) for r in used]
        if any(r.get("termination_reason") != "ENV_DONE" for r in used):
            raise ValueError(f"Unsuccessful trajectory marked for training at step {step}")
        if any(splits[k] != "train" for _, k in rows) or len(set(t for t, _ in rows)) != len(rows):
            raise ValueError(f"Duplicate trajectory or holdout image in step {step}")
        return step, rows

    expected = state["progress"]["completed_steps"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        observed = dict(pool.map(samples, range(1, expected+1)))
    all_rows = [r for rows in observed.values() for r in rows]
    image_ids = [k for _, k in all_rows]
    unique = set(image_ids)
    incomplete = [step for step, rows in observed.items() if len(rows) != 32]
    result = dict(run_id=run_id, steps=expected, optimizer_slots_observed=len(image_ids),
                  unique_images_observed=len(unique), repeat_draws_observed=len(image_ids)-len(unique),
                  steps_with_unexpected_slot_count=incomplete, all_steps_have_32_observed_slots=not incomplete,
                  by_class_slots=dict(sorted(Counter(tasks[k]["letter"] for k in image_ids).items())),
                  by_class_unique=dict(sorted(Counter(tasks[k]["letter"] for k in unique).items())))
    if parent_audit is not None:
        ancestors = [(parent_audit, read(parent_audit.parent / "checkpoint-96.json"))]
    if ancestors:
        earlier_images = set()
        ids = []
        previous_checkpoint = None
        for path, checkpoint in ancestors:
            audit = read(path)
            request = read(path.parent / "train-launch.json")
            if (audit["run_id"] != checkpoint["training_run_id"] or audit["run_id"] != request["run_id"]
                    or audit["run_id"] in ids or not audit["all_steps_have_32_observed_slots"]
                    or audit["steps"] != checkpoint["step_index"] or audit["steps"] != request["request"]["options"]["num_steps"]
                    or request["request"].get("parent_checkpoint_id") != previous_checkpoint
                    or request["request"]["bench_id"] != upload["bench_id"]):
                raise ValueError("Previous coverage does not describe this sequence of checkpoints")
            parent_images = {k for rows in audit["samples_by_step"].values() for _, k in rows}
            if (len(parent_images) != audit["unique_images_observed"]
                    or set(audit["samples_by_step"]) != {str(i) for i in range(1, audit["steps"]+1)}
                    or any(len(r)!=32 for r in audit["samples_by_step"].values()) or any(splits[k]!="train" for k in parent_images)):
                raise ValueError("Previous training samples differ from saved coverage counts")
            ids.append(audit["run_id"])
            previous_checkpoint = checkpoint["checkpoint_id"]
            earlier_images.update(parent_images)
        if read(receipt_path)["request"]["parent_checkpoint_id"] != previous_checkpoint:
            raise ValueError("Incoming checkpoint differs from final ancestor checkpoint")
        result.update(parent_run_id=ids[-1], parent_unique=len(parent_images),
                      overlap_with_parent=len(unique & parent_images), new_to_parent=len(unique - parent_images),
                      ancestor_run_ids=ids, earlier_union_unique=len(earlier_images),
                      overlap_with_prior_runs=len(unique & earlier_images), new_to_prior_runs=len(unique - earlier_images),
                      combined_unique=len(unique | earlier_images))
    name = "consumed-live.json" if active else "consumed-audit.json"
    save(receipt_path.parent / name, {**result, "samples_by_step": observed})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--watch", action="store_true", help="Poll until this run is terminal")
    ap.add_argument("--coverage", action="store_true", help="Audit the optimizer's training photos after the run stops")
    args = ap.parse_args()
    c = client()
    failures = 0
    while True:
        try:
            state = snapshot(c, args.receipt)
        except Exception as exc:
            # Repeat transient connection/server failures only. Identity errors stay fatal.
            if not args.watch or isinstance(exc, (ValueError, KeyError)) or failures >= 4:
                raise
            failures += 1
            print(f"Monitoring read failed ({type(exc).__name__}); retrying in 20 seconds.", flush=True)
            time.sleep(20)
            continue
        failures = 0
        print(json.dumps(state, separators=(",", ":")), flush=True)
        if not args.watch or state["progress"]["status"] not in ACTIVE:
            if args.coverage:
                print(json.dumps(consumed_photos(c, args.receipt, state)), flush=True)
            return
        time.sleep(45)


if __name__ == "__main__":
    main()
