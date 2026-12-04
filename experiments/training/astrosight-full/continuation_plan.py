"""Offline continuation planner. Reads saved receipts and cannot submit a run."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from trajectory.types.run_options import RunOptions

HERE = Path(__file__).resolve().parent
STATE = HERE / "state"
INITIAL = STATE / "initial"
TERMINAL = {"succeeded", "cancelled", "failed"}


def read(path):
    return json.loads(path.read_text())


def build_plan(checkpoint_path=None):
    receipt = read(INITIAL / "train-launch.json")
    upload = read(STATE / "upload.json")
    snapshot = read(INITIAL / "spend-and-progress.json")
    audit = read(HERE / "frozen/audit.json")
    split_path = HERE / "frozen/splits.json"
    req = receipt["request"]
    progress = snapshot["progress"]
    parent_run = receipt["run_id"]
    if (sha256(split_path.read_bytes()).hexdigest() != audit["split_sha256"]
            or upload["split_sha256"] != audit["split_sha256"] or upload["bundle_digest"] != audit["bundle_digest"]
            or req["bench_id"] != upload["bench_id"] or snapshot["run_id"] != parent_run
            or progress["training_run_id"] != parent_run):
        raise ValueError("Training receipt, frozen split, uploaded benchmark or progress identity differs")
    pool = {name for name, split in read(split_path).items() if split == "train"}
    opts = dict(req["options"])
    batch = opts["batch_size"]
    if (len(pool), batch, opts["group_size"], opts["algorithm"]) != (44352, 32, 1, "rlcd"):
        raise ValueError("Unexpected training pool or native decision settings")
    terminal = progress["status"] in TERMINAL
    assumed_steps = progress["completed_steps"] if terminal else opts["num_steps"]
    remaining_photos = max(0, len(pool) - assumed_steps * batch)
    evidence = "Assumes each slot up to the planned parent endpoint is a different training photo."
    coverage_path = INITIAL / "consumed-audit.json"
    if terminal and coverage_path.exists():
        coverage = read(coverage_path)
        if (coverage["run_id"] != parent_run or coverage["steps"] != assumed_steps
                or not coverage["all_steps_have_32_observed_slots"]):
            raise ValueError("Parent coverage is incomplete or belongs to a different run")
        samples = coverage["samples_by_step"]
        if set(samples) != {str(i) for i in range(1, assumed_steps + 1)} or any(len(batch_rows) != batch for batch_rows in samples.values()):
            raise ValueError("Incomplete step batches in parent audit")
        rows = [item for batch_rows in samples.values() for item in batch_rows]
        used = Counter(name for _, name in rows)
        if (not set(used) <= pool or len({key for key, _ in rows}) != len(rows)
                or coverage["unique_images_observed"] != len(used)):
            raise ValueError("Consumed image or trajectory identity mismatch")
        remaining_photos = len(pool - set(used))
        evidence = f"Parent audit records {len(used):,} distinct optimizer-consumed photos in {len(rows):,} slots."
    steps = ceil(remaining_photos / batch)
    checkpoint_id = None
    if checkpoint_path:
        cp = read(checkpoint_path)
        if (not terminal or cp["training_run_id"] != parent_run or cp["step_index"] != assumed_steps
                or cp["base_model_slug"] != req["base_model_slug"] or not cp["checkpoint_id"].startswith("cpt_")):
            raise ValueError("Checkpoint must be the committed terminal checkpoint for this parent")
        checkpoint_id = cp["checkpoint_id"]
    # Preserve the exact parent manifest and task settings. Restore optimizer + dataset cursor;
    # deliberately renew the 96-step LR schedule for a longer continuation.
    opts.update(num_steps=steps, load_weights_only=True, load_optimizer=True, load_dataset=True,
                load_scheduler=False, lr_warmup_steps=min(3, steps), lr_hold_steps=max(0, int(.75 * steps) - 3),
                val_interval_steps=96)
    if steps:
        RunOptions(**opts)
    historical = read(HERE.parent / "scale8k/cost-and-coverage.json")
    per_step = historical["usd_per_step"]
    monitor_reference = read(HERE.parent.parent / "official-check/run-state/galaxy-costs.json")["items"]
    eval_per_photo = [r["cents"] / 100 / 192 for r in monitor_reference.values()
                      if r["name"] in {"galaxy-Qwen4B-RLCD-base", "galaxy-Qwen4B-RLCD-after"}]
    if len(eval_per_photo) != 2:
        raise ValueError("Missing per-photo monitoring references")
    rounds = 1 + ceil(steps / opts["val_interval_steps"]) if steps else 0
    price = steps * per_step
    return {"mode":"offline estimate only", "parent":parent_run, "parent_status":progress["status"],
            "parent_endpoint_used_for_estimate":assumed_steps, "verified_terminal_checkpoint":checkpoint_id,
            "published_training_images":len(pool), "coverage_evidence":evidence,
            "remaining_distinct_photos":remaining_photos, "minimum_additional_steps":steps,
            "historical_continuation_cost_usd":round(price,2),
            "with_separate_validation_allowance_usd":[round(price + rounds * opts["val_num_tasks"] * unit, 2) for unit in sorted(eval_per_photo)],
            "cost_basis":"Historical per-step charge already includes earlier validation. Extra allowance uses standalone Qwen validation costs. Reprice against this parent's final bill.",
            "proposed_options":opts, "same_benchmark_id":req["bench_id"],
            "same_split_sha256":audit["split_sha256"], "same_base_model":req["base_model_slug"],
            "schedule":"Continue the optimizer and dataset position. A new schedule returns to the parent's 0.00006 peak, then decays; the 96-step schedule was designed to finish at 30% of peak.",
            "verification":"After each leg, union only successfully completed training groups marked in_training_batch across committed optimizer updates, excluding validation. Map task IDs to the frozen split, count repeats and list missing photos. If any remain, estimate and authorize targeted training on only those photos. A different spec requires load_dataset=False. A repeated-photo count of zero is separately testable only after the run.",
            "reference":"https://docs.trajectory.ai/guides/training#4-resume-from-a-checkpoint"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-record", type=Path, help="Optional saved SDK record for the parent's terminal checkpoint")
    args = parser.parse_args()
    print(json.dumps(build_plan(args.checkpoint_record), indent=2))
