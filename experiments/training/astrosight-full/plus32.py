"""Plan or launch the single 32-update fork of the step-96 galaxy checkpoint."""
import argparse
import json

from trajectory.types.run_options import RunOptions

from launch import BUNDLE, HERE, MODEL, SPLITS, STATE, client, fingerprint, lock, read, save

PARENT = "trn_cb3b8de9c94b4aea8de89e8baccfa45d"
BENCH = "bm_b60c03744ff8405ca68275c019e5b3ae"
CHECKPOINT = "cpt_dc4bf310-1af1-4937-994b-d7695ec1b392"
END = 96
MORE = 32
INITIAL = STATE / "initial"
OUT = STATE / "plus32"
PATH = OUT / "train-launch.json"
DISPLAY = "galaxy-full-RLCD-plus32-from96-cursor-lr6e-05"
STATE_OPTIONS = ("load_weights_only", "load_optimizer", "load_dataset", "load_scheduler")


def prepare():
    upload = read(STATE / "upload.json")
    source = read(INITIAL / "train-launch.json")
    cp = read(INITIAL / "checkpoint-96.json")
    used = read(INITIAL / "consumed-audit.json")
    last = read(INITIAL / "spend-and-progress.json")
    opts = dict(source["resolved_options"])
    if (source["run_id"] != PARENT or source["request"]["bench_id"] != BENCH or upload["bench_id"] != BENCH
            or upload["bundle_digest"] != BUNDLE or upload["split_sha256"] != SPLITS
            or (cp["checkpoint_id"], cp["training_run_id"], cp["step_index"], cp["base_model_slug"])
                 != (CHECKPOINT, PARENT, END, MODEL)
            or (last["run_id"], last["progress"]["completed_steps"], last["progress"]["status"]) != (PARENT, END, "succeeded")
            or used["run_id"] != PARENT or used["unique_images_observed"] != 3072
            or used["optimizer_slots_observed"] != 3072 or not used["all_steps_have_32_observed_slots"]
            or (opts["batch_size"], opts["group_size"], opts["algorithm"], opts["shuffle_tasks"]) != (32, 1, "rlcd", True)):
        raise ValueError("Existing run, trained photos, checkpoint, model, or frozen split differs")
    opts.update(num_steps=MORE, lr_warmup_steps=3, lr_hold_steps=22, learning_rate=6e-5, lr_min_ratio=.3,
                load_weights_only=True, load_optimizer=True, load_dataset=True, load_scheduler=False,
                val_interval_steps=MORE)
    if opts["val_num_tasks"] != 256 or opts["val_enabled"] is not True:
        raise ValueError("The existing validation set must be enabled")
    RunOptions(**opts)
    req = dict(bench_id=BENCH, base_model_slug=MODEL, parent_checkpoint_id=CHECKPOINT,
               display_name=DISPLAY, options=opts)
    key = fingerprint(req)
    return {"request": req, "request_sha256": key, "idempotency_key": "galaxy-plus32-" + key,
            "source_run":PARENT, "source_local_step":END, "additional_updates":MORE,
            "max_additional_training_images": MORE * opts["batch_size"], "validation_local_steps":[0,MORE],
            "resume_semantics":"Reuse optimizer state and dataset cursor; renew the short LR schedule at 0.00006; child local step 32 corresponds to cumulative step 128.",
            "source_billing_at_saved_snapshot_usd":last["posted_run_usd"],
            "training_cost_extrapolated_from_parent_usd": round(last["posted_run_usd"] * MORE / END, 2),
            "training_docs":"https://docs.trajectory.ai/guides/training#4-resume-from-a-checkpoint"}


def verify_parent(c):
    run = c.rl.runs.retrieve(PARENT)
    state = c.rl.runs.progress(PARENT)
    cp = c.rl.checkpoints.retrieve(PARENT, END)
    if ((run.training_run_id,run.bench_id,run.base_model_slug,run.status,run.parent_checkpoint_id) !=
            (PARENT,BENCH,MODEL,"succeeded",None) or
            (state.training_run_id,state.completed_steps,state.total_steps,state.status) != (PARENT,END,END,"succeeded") or
            (cp.checkpoint_id,cp.training_run_id,cp.step_index,cp.base_model_slug) != (CHECKPOINT,PARENT,END,MODEL)):
        raise ValueError("Live source is not the expected successful run and committed terminal checkpoint")
    actual = run.options.model_dump(exclude_none=True)
    if actual != read(INITIAL / "train-launch.json")["resolved_options"]:
        raise ValueError("Live source settings differ from the recorded source settings")


def launch(c, plan):
    with lock(OUT):
        row = read(PATH) if PATH.exists() else plan
        if any(row.get(k) != plan[k] for k in ("request", "request_sha256", "idempotency_key", "source_run", "source_local_step", "additional_updates")):
            raise ValueError("Unexpected saved request in the 32-step child receipt")
        req = row["request"]
        if not row.get("run_id"):
            verify_parent(c)
            save(PATH, row)
            job = c.rl.train(**req, idempotency_key=row["idempotency_key"])
            row["run_id"] = job.training_run_id
            save(PATH, row)
        child = c.rl.runs.retrieve(row["run_id"])
        if ((child.training_run_id,child.bench_id,child.base_model_slug,child.parent_checkpoint_id,child.display_name) !=
                (row["run_id"],BENCH,MODEL,CHECKPOINT,DISPLAY)):
            raise ValueError("Live child identity differs from recorded request")
        actual = child.options.model_dump(exclude_none=True)
        keys = (*STATE_OPTIONS, "num_steps", "batch_size", "group_size", "shuffle_tasks", "algorithm",
                "learning_rate", "lr_warmup_steps", "lr_hold_steps", "lr_min_ratio",
                "val_num_tasks", "val_interval_steps")
        for k in keys:
            if actual.get(k) != req["options"][k]:
                raise ValueError(f"Live child {row['run_id']} reports unexpected {k}: {actual.get(k)}")
        row["resolved_options"] = actual
        save(PATH, row)
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="Print local plan (default)")
    action.add_argument("--go", action="store_true", help="Launch or reconnect to this child only")
    args = p.parse_args()
    plan = prepare()
    if args.go:
        row = launch(client(), plan)
        result = {"run_id":row["run_id"], "receipt":str(PATH), "additional_updates":MORE}
    else:
        result = {"mode":"local plan; no cloud activity", **plan}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
