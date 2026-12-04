"""Read-only progress, incremental cost, and photo coverage for the continuations."""
import argparse
from datetime import datetime, timezone
import json
from math import ceil
import time

from watch_run import ACTIVE, HERE, MODEL, billing_row, client, consumed_photos, dump, read, save

PARENT = HERE / "state/initial"
FIRST = HERE / "state/plus32"
EXPECTED = dict(algorithm="rlcd", batch_size=32, group_size=1,
                load_weights_only=True, load_optimizer=True, load_dataset=True, load_scheduler=False,
                learning_rate=0.00006, lr_warmup_steps=3, lr_min_ratio=.3,
                val_num_tasks=256, val_trajectories_per_task=1)


def lineage(c, leg):
    ancestors = [(PARENT/"consumed-audit.json", read(PARENT/"checkpoint-96.json"))]
    if leg == "to8000":
        path = FIRST/"checkpoint-32.json"
        if path.exists():
            checkpoint = read(path)
        else:
            rid = read(FIRST/"train-launch.json")["run_id"]
            checkpoint = dump(c.rl.checkpoints.retrieve(rid,32))
        ancestors.append((FIRST/"consumed-audit.json",checkpoint))
    return ancestors


def collect(c, leg, ancestors):
    folder = HERE/"state"/leg
    receipt = read(folder/"train-launch.json")
    checkpoint = ancestors[-1][1]
    parent = read(ancestors[-1][0].parent / "train-launch.json")
    preceding = read(ancestors[-1][0])
    upload = read(HERE / "state/upload.json")
    req = receipt["request"]
    rid = receipt["run_id"]
    run = c.rl.runs.retrieve(rid)
    p = c.rl.runs.progress(rid)
    if (checkpoint["training_run_id"] != parent["run_id"] or checkpoint["step_index"] != preceding["steps"]
            or run.training_run_id != rid or p.training_run_id != rid or rid == parent["run_id"]
            or run.parent_checkpoint_id != checkpoint["checkpoint_id"] or req.get("parent_checkpoint_id") != run.parent_checkpoint_id
            or run.bench_id != req["bench_id"] or run.bench_id != upload["bench_id"] or run.bench_id != parent["request"]["bench_id"]
            or run.base_model_slug != MODEL or run.display_name != req["display_name"]):
        raise ValueError("Continuation identity, benchmark or source checkpoint does not match the receipt")
    actual = dump(run.options)
    target = 32 if leg=="plus32" else ceil((8000-preceding["combined_unique"])/32)
    interval = target if leg=="plus32" else ceil(target/2)
    hold = 22 if leg=="plus32" else max(0,round(.75*target)-3)
    settings = dict(EXPECTED,num_steps=target,val_interval_steps=interval,lr_hold_steps=hold)
    for key, value in settings.items():
        if req["options"].get(key) != value or actual.get(key) != value:
            raise ValueError(f"Unexpected requested or resolved continuation setting {key}")
    rows = sorted((dump(m) for m in c.rl.runs.list_step_metrics(rid)), key=lambda m: m["step"])
    latest = rows[-1] if rows else {}
    cost = billing_row(c, rid)
    root_id = ancestors[0][1]["training_run_id"]
    root_cost = billing_row(c, root_id)
    if root_cost is None:
        raise RuntimeError("No cost entry for the completed parent")
    root_usd = root_cost["cents"]/100
    first_bill = billing_row(c, parent["run_id"]) if leg=="to8000" else None
    if leg=="to8000" and first_bill is None:
        raise RuntimeError("Posted charges unavailable for the prior continuation")
    first_usd = first_bill["cents"]/100 if first_bill is not None else 0
    posted = cost["cents"]/100 if cost is not None else None
    rate = root_usd/96
    remaining = max(0, target-p.completed_steps)
    # Parent costs include three rounds. A second validation allowance is conservative.
    references = read(HERE.parent.parent / "official-check/run-state/galaxy-costs.json")["items"].values()
    eval_units = [row["cents"]/100/192 for row in references
                  if row["name"] in {"galaxy-Qwen4B-RLCD-base","galaxy-Qwen4B-RLCD-after"}]
    if len(eval_units) != 2:
        raise ValueError("Expected both earlier paired decision-evaluation rates")
    rounds = 2 if leg=="plus32" else 3
    projection = max(rate*target, (posted or 0) + rate*remaining) + max(eval_units)*256*rounds
    state = dict(as_of_utc=datetime.now(timezone.utc).isoformat(), leg=leg, run_id=rid, parent_run_id=parent["run_id"],
                 progress=dump(p), latest_training_brier=latest.get("brier_loss"),
                 latest_learning_rate=latest.get("learning_rate"), latest_logged_step=latest.get("step"),
                 posted_run_usd=posted, original_96_posted_usd=root_usd, billing_entry=cost,
                 prior_extensions_posted_usd=first_usd, posted_after_step96_usd=first_usd+(posted or 0),
                 current_cost_entry_present=cost is not None,
                 parent_rate_plus_validation_projection_usd=round(projection,3),
                 combined_extension_projection_usd=round(first_usd+projection,3))
    if p.status not in ACTIVE:
        state["parent_rate_plus_validation_projection_usd"] = None
        state["combined_extension_projection_usd"] = None
    dest = folder/"spend-and-progress.json"
    before = read(dest) if dest.exists() else {}
    if before and before.get("run_id") != rid:
        raise ValueError("Local cost history belongs to another continuation")
    if (not before or before.get("posted_run_usd") != posted or before.get("original_96_posted_usd") != root_usd
            or before.get("prior_extensions_posted_usd") != first_usd):
        with (folder/"posted-cost-changes.jsonl").open("a") as f:
            f.write(json.dumps(state, separators=(",", ":"))+"\n")
    save(dest,state)
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg",choices=("plus32","to8000"),default="plus32")
    ap.add_argument("--watch", action="store_true", help="Keep reading until the child run is terminal")
    ap.add_argument("--coverage", action="store_true", help="Verify training photos against the parent")
    ap.add_argument("--await-receipt", action="store_true", help="Wait locally for an already-authorized run's receipt")
    args = ap.parse_args()
    receipt = HERE/"state"/args.leg/"train-launch.json"
    if args.await_receipt:
        while not (receipt.exists() and read(receipt).get("run_id")):
            queue = receipt.parent/"queue.json"
            if queue.exists() and read(queue).get("state") in {"paused", "review_cost"}:
                print("Launch paused; ending read-only monitoring.", flush=True)
                return
            if args.leg=="to8000":
                prior = read(FIRST/"spend-and-progress.json")
                if prior["progress"]["status"] in {"cancelled", "error", "failed"}:
                    print("Previous run stopped; ending read-only monitoring.", flush=True)
                    return
            time.sleep(30)
    c = client()
    ancestors = lineage(c,args.leg)
    last_coverage = -1
    failures = 0
    while True:
        try:
            state = collect(c,args.leg,ancestors)
            print(json.dumps({k:v for k,v in state.items() if k!="billing_entry"},separators=(",",":")), flush=True)
            status = state["progress"]["status"]
            steps = state["progress"]["completed_steps"]
            bucket = steps//8
            if args.coverage and ((steps>0 and bucket!=last_coverage) or status not in ACTIVE):
                coverage = consumed_photos(c, receipt, state, live=True, ancestors=ancestors)
                print(json.dumps(coverage,separators=(",",":")),flush=True)
                if coverage["all_steps_have_32_observed_slots"]:
                    last_coverage = bucket
            if not args.watch or status not in ACTIVE:
                return
            failures = 0
        except Exception as exc:
            if not args.watch or isinstance(exc,(ValueError,KeyError)) or failures>=4:
                raise
            failures += 1
            print(f"Read failed ({type(exc).__name__}); retrying.",flush=True)
        time.sleep(40)


if __name__ == "__main__":
    main()
