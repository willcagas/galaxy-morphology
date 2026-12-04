"""Resume the 32-step fork once, for the minimum slots needed to reach 8,000 distinct photos."""
import argparse
from datetime import datetime, timezone
import json
from math import ceil
import time

from trajectory.types.run_options import RunOptions

from launch import BUNDLE, HERE, MODEL, SPLITS, STATE, client, fingerprint, lock, read, save
from plus32 import BENCH, CHECKPOINT, PARENT, STATE_OPTIONS

SOURCE = "trn_90f51ed4f4fd49eaab683e48bf42e653"
INITIAL = STATE / "initial"
PLUS32 = STATE / "plus32"
OUT = STATE / "to8000"
TARGET = 8000
GROUPS = 32


def audited_images(folder, rid, steps):
    report = read(folder / "consumed-audit.json")
    if (report["run_id"] != rid or report["steps"] != steps
            or set(report["samples_by_step"]) != {str(i) for i in range(1, steps+1)}
            or not report["all_steps_have_32_observed_slots"]):
        raise ValueError(f"Incomplete optimizer coverage record for {rid}")
    rows = report["samples_by_step"].values()
    if any(len(batch) != GROUPS for batch in rows):
        raise ValueError("Missing consumed optimizer slot")
    trajectory_ids = [t for batch in rows for t, _ in batch]
    images = {name for batch in rows for _, name in batch}
    if (len(set(trajectory_ids)) != steps*GROUPS or report["optimizer_slots_observed"] != steps*GROUPS
            or len(images) != report["unique_images_observed"]):
        raise ValueError("The optimizer-use record disagrees with its totals")
    return images


def receipt_inputs():
    src = read(PLUS32 / "train-launch.json")
    upload = read(STATE / "upload.json")
    if ((src["run_id"], src["source_run"], src["request"]["parent_checkpoint_id"],
         src["request"]["bench_id"], src["request"]["base_model_slug"]) != (SOURCE,PARENT,CHECKPOINT,BENCH,MODEL)
            or (upload["bench_id"],upload["bundle_digest"],upload["split_sha256"]) != (BENCH,BUNDLE,SPLITS)):
        raise ValueError("The fork or its published split differs from the 44,352-image experiment")
    return src


def parameters(src, unique):
    remaining = TARGET - unique
    if remaining <= 0:
        raise ValueError("Coverage already meets the target; no further run is needed")
    steps = ceil(remaining / GROUPS)
    interval = ceil(steps/2)
    opts = dict(src["resolved_options"])
    if ((opts["num_steps"], opts["batch_size"], opts["group_size"], opts["val_num_tasks"],
         opts["load_dataset"], opts["load_optimizer"], opts["shuffle_tasks"]) != (32,32,1,256,True,True,True)):
        raise ValueError("Unexpected source options")
    opts.update(num_steps=steps, learning_rate=6e-5, lr_warmup_steps=min(3,steps),
                lr_hold_steps=max(0, round(.75*steps) - 3), lr_min_ratio=.3, val_interval_steps=interval,
                load_weights_only=True, load_optimizer=True, load_dataset=True, load_scheduler=False)
    RunOptions(**opts)
    return opts


def make_plan(src, unique, cp):
    opts = parameters(src, unique)
    n = opts["num_steps"]
    middle = opts["val_interval_steps"]
    request = dict(bench_id=BENCH, base_model_slug=MODEL, parent_checkpoint_id=cp,
                   display_name=f"galaxy-full-RLCD-to8000-from128-{n}updates", options=opts)
    key = fingerprint(request)
    return {"source_run":SOURCE, "source_local_step":32, "source_cumulative_step":128, "additional_updates":n,
            "audited_unique_at_start":unique, "target_unique":TARGET, "max_additional_training_images":n*GROUPS,
            "validation_local_steps":sorted({0,middle,n}), "request":request,
            "request_sha256":key, "idempotency_key":"galaxy-8000-"+key,
            "coverage_note":"Ceiling of missing distinct photos divided by 32. Verify the union of optimizer-consumed IDs over all three runs; repeats may leave a shortfall."}


def source_records(require=False):
    src = receipt_inputs()
    status = read(PLUS32 / "spend-and-progress.json")
    if status["run_id"] != SOURCE or status["progress"]["training_run_id"] != SOURCE:
        raise ValueError("Unrelated progress record")
    first = audited_images(INITIAL, PARENT, 96)
    terminal = status["progress"]["status"] == "succeeded" and status["progress"]["completed_steps"] == 32
    if not terminal or not (PLUS32 / "consumed-audit.json").exists():
        if require:
            raise ValueError("Wait for terminal plus32 and its per-photo audit")
        return src, len(first) + GROUPS*32, False
    second = audited_images(PLUS32, SOURCE, 32)
    combined = first | second
    training = {name for name, split in read(HERE/"frozen/splits.json").items() if split=="train"}
    if not combined <= training or len(training) != 44352:
        raise ValueError("Coverage contains unknown or validation photos")
    report = read(PLUS32 / "consumed-audit.json")
    if (report["parent_run_id"],report["combined_unique"]) != (PARENT,len(combined)):
        raise ValueError("Parent-child overlap audit disagrees with computed photo union")
    return src,len(combined),True


def submit(c):
    with lock(OUT):
        path = OUT / "train-launch.json"
        src, unique, _ = source_records(require=True)
        parent = c.rl.runs.retrieve(SOURCE)
        progress = c.rl.runs.progress(SOURCE)
        cp = c.rl.checkpoints.retrieve(SOURCE,32)
        if ((parent.training_run_id,parent.parent_checkpoint_id,parent.bench_id,parent.base_model_slug,parent.status) !=
                (SOURCE,CHECKPOINT,BENCH,MODEL,"succeeded") or
                (progress.training_run_id,progress.status,progress.completed_steps,progress.total_steps) != (SOURCE,"succeeded",32,32) or
                (cp.training_run_id,cp.step_index,cp.base_model_slug) != (SOURCE,32,MODEL) or
                not cp.checkpoint_id.startswith("cpt_") or parent.options.model_dump(exclude_none=True)!=src["resolved_options"]):
            raise ValueError("Live plus32 checkpoint, step count or effective training options differ")
        save(PLUS32 / "checkpoint-32.json", cp.model_dump(mode="json"))
        plan = make_plan(src, unique, cp.checkpoint_id)
        req = plan["request"]
        row = read(path) if path.exists() else plan
        for key in ("request","request_sha256","idempotency_key","source_run","source_local_step","audited_unique_at_start"):
            if row.get(key) != plan[key]:
                raise ValueError("The saved 8,000-target receipt belongs to another request")
        if not row.get("run_id"):
            save(path,row)
            job = c.rl.train(**req,idempotency_key=row["idempotency_key"])
            row["run_id"]=job.training_run_id
            save(path,row)
        child = c.rl.runs.retrieve(row["run_id"])
        if (child.training_run_id,child.bench_id,child.base_model_slug,child.parent_checkpoint_id,child.display_name) != (
               row["run_id"],BENCH,MODEL,cp.checkpoint_id,req["display_name"]):
            raise ValueError("Live 8,000-target run differs from receipt")
        effective = child.options.model_dump(exclude_none=True)
        for key in (*STATE_OPTIONS,"learning_rate","lr_warmup_steps","lr_hold_steps","lr_min_ratio",
                    "algorithm","num_steps","group_size","batch_size","shuffle_tasks","val_interval_steps","val_num_tasks"):
            if effective.get(key) != req["options"][key]:
                raise ValueError(f"Live child {child.training_run_id} reports a different {key}")
        row["resolved_options"] = effective
        save(path,row)
        return {"run_id":row["run_id"],"additional_updates":row["additional_updates"],"receipt":str(path)}


def wait_and_submit():
    target = read(OUT / "target.json")
    if (target["target_distinct_training_photos_across_runs"] != TARGET
            or target["current_extension_id"] != SOURCE or not target["continue_after_current_extension"]):
        raise ValueError("Saved target does not authorize this handoff")
    queue = OUT / "queue.json"
    queued = {"queued_at": datetime.now(timezone.utc).isoformat(), "state": "waiting",
              "source_run": SOURCE, "target_distinct": TARGET}
    save(queue, queued)
    print(json.dumps(queued), flush=True)
    while not (OUT / "hold").exists():
        status = read(PLUS32 / "spend-and-progress.json")
        if status["run_id"] != SOURCE:
            raise ValueError("Progress record belongs to a different source run")
        lifecycle = status["progress"]["status"]
        if lifecycle in {"cancelled", "failed", "error"}:
            raise RuntimeError(f"Source run ended with {lifecycle}")
        if lifecycle == "succeeded" and (PLUS32 / "consumed-audit.json").exists():
            src, count, _ = source_records(require=True)
            updates = parameters(src, count)["num_steps"]
            # The original run's per-step price includes runtime and validation.
            # Use the last price from billing in case the original charges posted late.
            original_rate = status["parent_posted_usd"] / 96
            first_leg = max(status.get("posted_run_usd") or 0, 32 * original_rate)
            # A short run contains proportionally more validation. If its gross rate
            # puts the plan above the estimate, review the individual charges first.
            rate = max(original_rate, first_leg / 32)
            projection = first_leg + updates * rate
            if projection > max(target["estimated_incremental_usd_from_baseline"]):
                save(queue, {**queued, "state": "review_cost", "projected_incremental_usd": projection})
                raise RuntimeError(f"Review cost before launching: ${projection:.2f} projected")
            result = submit(client())
            save(queue, {**queued, **result, "state": "submitted", "verified_distinct_before": count})
            return result
        time.sleep(20)
    save(queue, {**queued, "state": "paused"})
    return {"state": "paused"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--plan",action="store_true",help="Offline plan (default)")
    action.add_argument("--go",action="store_true",help="Launch this one fork or reconnect to the same request")
    action.add_argument("--wait-and-go",action="store_true",help="Wait for the current run and its coverage audit, then submit this single continuation")
    args=p.parse_args()
    if args.wait_and_go:
        result=wait_and_submit()
    elif args.go:
        result=submit(client())
    else:
        src, count, confirmed = source_records()
        opts = parameters(src,count)
        result = {"mode":"offline plan","parent_terminal_audit_complete":confirmed,
                  "start_unique_verified_or_projected":count, "target":TARGET, "additional_steps":opts["num_steps"],
                  "validation_steps":sorted({0,opts["val_interval_steps"],opts["num_steps"]}),"options":opts}
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
