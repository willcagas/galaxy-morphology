"""Plan by default. Upload or start a native Qwen run only with an explicit action."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from native_spec import build_spec, transport_fingerprint
from trajectory.lib import get_operation, start_push
from trajectory.types.run_options import RunOptions

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import MODEL, PID, TRAIN, client, lock, read, save

STATE = HERE / "state"
BUNDLE = "81ae6ab69f71b119bdf3da14bd868811a3e0e13d82f847ac0347fc8f7e3e37b3"
SPLITS = "176bff9c048f0e314e148a75aa05e645988599006a14c6f999e82bde9ad62c83"
STAGES = {"initial": (96, 70, 48), "nominal-pass": (1386, 1040, 99)}


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_plan(stage):
    audit = read(HERE / "frozen/audit.json")
    if audit["bundle_digest"] != BUNDLE or audit["split_sha256"] != SPLITS:
        raise ValueError("Unexpected frozen full dataset")
    n, hold, interval = STAGES[stage]
    opts = dict(TRAIN, num_steps=n, lr_hold_steps=hold, val_interval_steps=interval, val_num_tasks=256)
    if stage == "initial":
        opts["learning_rate"] = 6e-5
    if set(opts) - set(RunOptions.model_fields):
        raise ValueError("Training options do not match the installed SDK")
    RunOptions(**opts)
    slots = n * opts["batch_size"]
    rounds = 1 + n // interval
    monitor_calls = 256 * rounds
    # Posted totals include earlier validation. Adding a separate full allowance conservatively budgets for it twice.
    history = read(HERE.parent/"scale8k/cost-and-coverage.json")["runs"]
    per_step = sum(r["posted_usd"] for r in history) / sum(r["steps"] for r in history)
    costs = read(HERE.parent.parent/"official-check/run-state/galaxy-costs.json")["items"]
    comparisons = [r["cents"]/100/192 for r in costs.values() if r["name"] in ("galaxy-Qwen4B-RLCD-base","galaxy-Qwen4B-RLCD-after")]
    if len(comparisons) != 2:
        raise ValueError("Missing paired decision-evaluation cost references")
    return {"model": MODEL, "starting_weights": "base Qwen3.5-4B", "project": PID, "bundle_digest": BUNDLE,
            "splits_sha256": SPLITS, "published_training_pool": 44352, "monitoring_galaxies": 256,
            "additional_validation_steps": list(range(interval, n+1, interval)), "baseline_validation_step": 0,
            "options": opts, "optimizer_slots": slots, "max_distinct_training_photos": min(44352,slots),
            "coverage": f"Up to {slots:,} distinct training photos from the full pool. Repeat draws and skipped updates can reduce actual coverage.",
            "hard_step_limit": n, "automatically_continue": False,
            "monitor_rounds_including_step_zero":rounds,"monitor_decisions":monitor_calls,
            "historical_train_run_rate_projection_usd":round(n*per_step,2),
            "separate_monitor_allowance_usd":[round(monitor_calls*v,2) for v in sorted(comparisons)],
            "rate_projection_plus_monitor_allowance_usd":[round(n*per_step+monitor_calls*v,2) for v in sorted(comparisons)],
            "cost_assumptions":"Past posted per-step cost includes earlier validation; the separate allowance uses 192-photo Qwen standalone eval billing. Actual charges may differ; these are estimates, not limits."}


def verify_remote(c, spec, bid):
    remote = c.specs.retrieve(bid)
    if (remote.bench_id, remote.name, remote.agent_id, remote.benchmark_type, remote.visibility) != (
            bid, spec.name, PID, "decision", "private"):
        raise ValueError("Remote spec identity differs from local decision benchmark")
    if not c.specs.retrieve_readiness(bid).ready:
        raise RuntimeError("Remote spec is not ready yet; retry to inspect the same operation")
    expected = {t.name: t.split for t in spec.tasks}
    reader = c.with_options(timeout=60, max_retries=2)
    if reader.specs.tasks.count(bid).task_count != len(expected):
        raise ValueError("Remote task count differs from the frozen spec")
    mapping, labels = {}, set()
    cursor = None
    page_num = 0
    while True:
        cache = STATE / "verification-pages" / bid / f"{page_num:04d}.json"
        if cache.exists():
            page = read(cache)
            if page["cursor"] != cursor:
                raise ValueError("Saved verification page belongs to a different cursor")
        else:
            response = reader.specs.tasks.list(bid, limit=200, cursor=cursor)
            if response.has_more and (not response.items or not response.next_cursor or response.next_cursor == cursor):
                raise ValueError("Remote task pagination did not advance")
            page = {"cursor": cursor, "next": response.next_cursor if response.has_more else None,
                    "items": [[t.task_id, t.label, t.split] for t in response.items]}
            save(cache, page)
        for task_id, label, split in page["items"]:
            if label in labels or task_id in mapping or expected.get(label) != split:
                raise ValueError("Unexpected task identity or split on Trajectory")
            labels.add(label)
            mapping[task_id] = label
        if page["next"] is None:
            break
        cursor = page["next"]
        page_num += 1
    if labels != expected.keys():
        raise ValueError("Remote task labels or split membership differ")
    return mapping


def ensure_spec(c, spec, root):
    path = STATE / "upload.json"
    source_details = {"bundle_digest": BUNDLE, "split_sha256": SPLITS, "name": spec.name, "project": PID}
    details = {**source_details, "transport_sha256": transport_fingerprint(root)}
    key = "galaxy-full-upload-" + fingerprint(details)
    with lock(STATE):
        row = read(path) if path.exists() else {**details, "idempotency_key": key}
        # The unpacked runtime failed SDK validation before it could submit an operation.
        previous = {**source_details, "idempotency_key": "galaxy-full-upload-" + fingerprint(source_details)}
        if row == previous:
            save(STATE / "unpacked-preflight.json", row)
            row = {**details, "idempotency_key": key}
        if any(row.get(k) != v for k,v in {**details,"idempotency_key":key}.items()):
            raise ValueError("Recorded upload does not match the frozen inputs")
        if "bench_id" not in row:
            save(path,row)
            if "operation_id" in row:
                operation = get_operation(c,row["operation_id"])
            else:
                operation = start_push(c,spec,agent_id=PID,root=root,build_images=True,idempotency_key=key)
                row["operation_id"] = operation.id
                save(path,row)
            bid = operation.result(timeout=3600).status.bench_id
            if not bid:
                raise RuntimeError("Upload returned no benchmark ID")
            row["bench_id"] = bid
            save(path,row)
        mapping = verify_remote(c,spec,row["bench_id"])
        save(STATE/"remote.json",mapping)
        row["remote_mapping_sha256"] = fingerprint(mapping)
        save(path,row)
    return row["bench_id"]


def check_options(c, bid, opts):
    catalog = c.rl.list_options(bench_id=bid,base_model_slug=MODEL)
    matches = [m.options for m in catalog.models if m.base_model_slug == MODEL]
    if len(matches) != 1 or catalog.bench_id not in ("", bid):
        raise ValueError("Decision training option catalog does not identify the requested model/spec")
    for name,v in opts.items():
        meta = matches[0].get(name)
        if meta is None and name == "shuffle_tasks":
            continue  # SDK schema and completed native pilot support shuffle_tasks.
        if meta is None:
            raise ValueError(f"Missing decision-training option {name}")
        if meta.choices and v not in meta.choices:
            raise ValueError(f"Unsupported choice for {name}: {v}")
        if type(v) not in (int,float):
            continue
        if name == "group_size" and v == 1:
            continue  # Effective on prior native decision jobs despite generic group lower bound.
        if (meta.min is not None and v < meta.min) or (meta.max is not None and v > meta.max):
            raise ValueError(f"Option outside the supported range: {name}={v}")


def ensure_run(c, bid, stage, plan):
    opts = plan["options"]
    rate = format(opts["learning_rate"], ".0e")
    req = {"bench_id":bid, "base_model_slug":MODEL, "display_name":f"galaxy-full-base-RLCD-{stage}-lr{rate}-{BUNDLE[:8]}",
           "options":opts}
    request_hash = fingerprint(req)
    key = "galaxy-full-base-" + request_hash
    folder = STATE/stage
    with lock(folder):
        path = folder/"train-launch.json"
        row = read(path) if path.exists() else {"request":req,"request_sha256":request_hash,"idempotency_key":key}
        if (row.get("request"),row.get("request_sha256"),row.get("idempotency_key")) != (req,request_hash,key):
            raise ValueError("Recorded request differs; refusing to reuse its training receipt")
        if "run_id" not in row:
            check_options(c,bid,opts)
            save(path,row)
            # Reusing this persisted key also covers a lost response to a successfully accepted request.
            job = c.rl.train(**req,idempotency_key=key)
            row["run_id"] = job.training_run_id
            save(path,row)
        remote = c.rl.runs.retrieve(row["run_id"])
        if (remote.training_run_id,remote.bench_id,remote.base_model_slug,remote.parent_checkpoint_id,
            remote.display_name) != (row["run_id"],bid,MODEL,None,req["display_name"]):
            raise ValueError("Saved run identity or base-model initialization differs from request")
        actual = remote.options.model_dump(exclude_none=True)
        for name in ("algorithm","learning_rate","lr_warmup_steps","lr_hold_steps","lr_min_ratio",
                     "batch_size","group_size","num_steps","val_num_tasks","val_interval_steps"):
            if actual.get(name) != opts[name]:
                raise ValueError(f"Live run {row['run_id']} reports {name}={actual.get(name)}; monitor this existing run")
        row["resolved_options"] = actual
        save(path,row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=STAGES,default="initial")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--plan",action="store_true",help="Validate and print the plan locally (default)")
    action.add_argument("--upload",action="store_true",help="Publish or reconnect to the frozen benchmark only")
    action.add_argument("--go",action="store_true",help="Publish or reconnect, then launch the chosen paid base-model stage")
    args = p.parse_args()
    spec, root = build_spec()
    proposal = make_plan(args.stage)
    if not (args.upload or args.go):
        print(json.dumps({"action":"local plan only","stage":args.stage,"spec":spec.name,**proposal},indent=2))
        return
    c = client()
    bid = ensure_spec(c,spec,root)
    if args.upload:
        print(json.dumps({"bench_id":bid,"local_receipt":str(STATE/"upload.json")}))
        return
    row = ensure_run(c,bid,args.stage,proposal)
    print(json.dumps({"run_id":row["run_id"],"bench_id":bid,"local_receipt":str(STATE/args.stage/"train-launch.json")}))


if __name__ == "__main__":
    main()
