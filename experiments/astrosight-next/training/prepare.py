"""Offline continuation audit. No credentials, network clients, or submission code."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FULL = ROOT / "training/astrosight-full"
STATE = FULL / "state"
FROZEN = FULL / "frozen"
LEGS = (("initial", 96), ("plus32", 32), ("to8000", 122))
CHECKPOINT = "cpt_d14dc0c9-652a-4915-a336-71d53484c59e"
SPEC = "bm_b60c03744ff8405ca68275c019e5b3ae"
BATCH = 32
DEV_SIZE = 512


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources():
    audit = read(FROZEN / "audit.json")
    upload = read(STATE / "upload.json")
    require(upload["bench_id"] == SPEC and upload["bundle_digest"] == audit["bundle_digest"]
            and upload["split_sha256"] == audit["split_sha256"] == sha(FROZEN / "splits.json"),
            "Published spec or splits changed")
    require(sha(FROZEN / "train-source-map.jsonl") == audit["source_map_sha256"], "Source map changed")
    require(audit["train_duplicate_identities"] == 0 and not any(audit["train_official_test_overlap"].values()),
            "Original pixel/asset overlap audit failed")
    train = rows(FROZEN / "train-source-map.jsonl")
    for key in ("id", "source_asset_id", "sha256", "rgb_sha256", "train_row"):
        require(len({r[key] for r in train}) == len(train) == 44352, f"Duplicate or missing {key}")
    splits = read(FROZEN / "splits.json")
    train_ids = {r["id"] for r in train}
    require({k for k, v in splits.items() if v == "train"} == train_ids, "Training split mismatch")
    cache = ROOT / "data/cache"
    for fname in ("train.jsonl", "test.jsonl"):
        require(sha(cache / fname) == audit["source_files_sha256"][fname], f"Release file changed: {fname}")
    def assets(split):
        return [Path(row["images"][0]).stem for row in rows(cache / f"{split}.jsonl")]
    training_assets, test_assets = assets("train"), assets("test")
    require([r["source_asset_id"] for r in train] == training_assets and
            [r["train_row"] for r in train] == list(range(len(train))), "Release training rows mismatch")
    require(len(set(test_assets)) == 11088 and set(training_assets).isdisjoint(test_assets), "Release split overlap")
    monitor_path = ROOT / "official-check/sealed/answers.jsonl"
    require(sha(monitor_path) == audit["monitor_targets_sha256"], "Monitoring source changed")
    monitor = rows(monitor_path)
    require({x["id"] for x in monitor} == {k for k, v in splits.items() if v == "test"}
            and len(monitor) == 256 and all(test_assets[x["source_test_index"]] == x["source_asset_id"]
            for x in monitor), "Old validation identities differ from the published test")
    return train


def read_consumed(path, expected_steps):
    audit = read(path)
    steps = audit["samples_by_step"]
    require(set(steps) == {str(i) for i in range(1, expected_steps + 1)} and audit["steps"] == expected_steps,
            f"Incomplete optimizer steps: {path}")
    require(all(len(batch) == BATCH for batch in steps.values()), f"Incomplete optimizer batch: {path}")
    slots = [slot for batch in steps.values() for slot in batch]
    tids, ids = zip(*slots)
    require(len(set(tids)) == len(set(ids)) == len(slots) == audit["optimizer_slots_observed"]
            == audit["unique_images_observed"], f"Repeat or inconsistent coverage: {path}")
    return audit["run_id"], set(ids)


def history(train_ids):
    seen, checkpoint = set(), None
    for leg, steps in LEGS:
        run = read(STATE / leg / "train-launch.json")
        request = run["request"]
        rid, ids = read_consumed(STATE / leg / "consumed-audit.json", steps)
        saved = read(STATE / leg / f"checkpoint-{steps}.json")
        require(rid == run["run_id"] == saved["training_run_id"] and saved["step_index"] == steps
                and saved["is_deployable"] and request.get("parent_checkpoint_id") == checkpoint
                and request["bench_id"] == SPEC and request["base_model_slug"] == "Qwen/Qwen3.5-4B",
                f"Run lineage mismatch: {leg}")
        require(ids <= train_ids and seen.isdisjoint(ids), f"Off-split or repeated training image in {leg}")
        seen |= ids
        checkpoint = saved["checkpoint_id"]
    require(len(seen) == 8000 and checkpoint == CHECKPOINT, "Unexpected coverage or checkpoint")
    return seen


def reserve(rows_remaining):
    # Avoid previously selected development/alternative pilot images when choosing new development targets.
    data = ROOT / "galaxy-data"
    previous = set()
    for name in ("screen.jsonl", "validation.jsonl", "train.jsonl", "scale8000/manifest.jsonl"):
        previous.update(x["source_asset_id"] for x in rows(data / name))
    counts = Counter(r["letter"] for r in rows_remaining)
    n = len(rows_remaining)
    quotas = {a: count * DEV_SIZE // n for a, count in counts.items()}
    for a in sorted(counts, key=lambda a: (-(counts[a] * DEV_SIZE % n), a))[:DEV_SIZE - sum(quotas.values())]:
        quotas[a] += 1
    chosen = set()
    for letter, size in sorted(quotas.items()):
        group = [r for r in rows_remaining if r["letter"] == letter and r["source_asset_id"] not in previous]
        group.sort(key=lambda r: hashlib.sha256(("astrosight-next-dev-v1:" + r["id"]).encode()).digest())
        require(len(group) >= size, "Too few previously unselected development photos")
        chosen.update(r["id"] for r in group[:size])
    require(len(chosen) == DEV_SIZE, "Incomplete optional development reserve")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-trained", type=int, default=20000,
                        help="Fixed cumulative photo count for a continuation dry run (default 20000)")
    parser.add_argument("--write", action="store_true", help="Write manifests and the dry-run request locally")
    parser.add_argument("--verify-consumed", type=Path, help="Optional future optimizer-slot audit for this exact leg")
    args = parser.parse_args()
    train = verify_sources()
    seen = history({r["id"] for r in train})
    remaining = [r for r in train if r["id"] not in seen]
    require(len(remaining) == 36352 and len(seen) < args.total_trained <= len(train) and
            (args.total_trained - len(seen)) % BATCH == 0, "Target must be >8000, <=44352, and divisible by 32")
    updates = (args.total_trained - len(seen)) // BATCH
    reserve_ids = reserve(remaining)
    launch = read(STATE / "to8000/train-launch.json")
    options = dict(launch["resolved_options"])
    require((options["batch_size"], options["group_size"], options["algorithm"], options["load_weights_only"],
             options["load_optimizer"], options["load_dataset"], options["load_scheduler"], options["shuffle_tasks"])
            == (32, 1, "rlcd", True, True, True, False, True), "Unexpected continuation settings")
    warmup = min(updates, options["lr_warmup_steps"])
    options.update(num_steps=updates, lr_warmup_steps=warmup, lr_hold_steps=max(0, round(.75*updates) - warmup),
                   val_enabled=False, val_interval_steps=0)
    request = dict(bench_id=SPEC, parent_checkpoint_id=CHECKPOINT, base_model_slug="Qwen/Qwen3.5-4B",
                   display_name=f"galaxy-fixed-from8000-to{args.total_trained}", options=options)
    final_bill = read(STATE / "to8000/spend-and-progress.json")
    leg_costs = [final_bill[k] for k in ("original_96_posted_usd","prior_extensions_posted_usd","posted_run_usd")]
    billing_time = final_bill["as_of_utc"]
    posted_path = ROOT / "eval-320/cost-audit/posted-rows.json"
    if posted_path.exists():
        ledger = read(posted_path)
        if ledger["as_of_utc"] >= billing_time:
            leg_costs = []
            for leg, _ in LEGS:
                rid = read(STATE / leg / "train-launch.json")["run_id"]
                row = ledger["rows"][rid]
                require(row["run_id"] == rid and row["type"] == "training" and row["status"] == "succeeded"
                        and row["cents"] > 0 and not row["waived"], f"Unexpected billing record for {leg}")
                leg_costs.append(row["cents"]/100)
            billing_time = ledger["as_of_utc"]
    receipts = [cost / steps for cost, (_, steps) in zip(leg_costs, LEGS)]
    report = dict(source_checkpoint=CHECKPOINT, observed_unique_train=len(seen), remaining_unique_train=len(remaining),
                  total_author_train=len(train), old_monitor_from_author_test=256, optimizer_batch=BATCH,
                  additional_updates=updates, target_distinct_images=args.total_trained,
                  reference_spend_snapshot_utc=billing_time, reference_leg_costs_usd=leg_costs,
                  indicative_leg_usd=round(updates*sum(leg_costs)/250, 2),
                  linear_low_high_by_historical_leg_usd=[round(updates*v,2) for v in (min(receipts),max(receipts))],
                  optional_dev_photos=len(reserve_ids), optional_dev_excluded_remaining_fit=len(remaining)-len(reserve_ids),
                  optional_dev_excluded_fit_updates=(len(remaining)-len(reserve_ids))//BATCH)
    if args.verify_consumed:
        rid, ids = read_consumed(args.verify_consumed, updates)
        actual = read(args.verify_consumed.parent / "train-launch.json")
        end = read(args.verify_consumed.parent / f"checkpoint-{updates}.json")
        require(actual["run_id"] == rid == end["training_run_id"] and end["step_index"] == updates
                and end["is_deployable"] and actual["request"] == request,
                "The receipt is not the planned continuation or the endpoint checkpoint is missing")
        known_runs = {read(STATE / leg / "train-launch.json")["run_id"] for leg, _ in LEGS}
        require(rid not in known_runs and ids <= {r["id"] for r in remaining}, "Continuation repeated or used off-split photos")
        report["verified_additional_unique_photos"] = len(ids)
        report["verified_cumulative_distinct"] = len(seen | ids)
    if args.write:
        for name, records in (("remaining-train", remaining),
                              ("optional-dev", [r for r in remaining if r["id"] in reserve_ids])):
            content = "".join(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in records).encode()
            path = HERE / f"{name}.jsonl"
            if path.exists():
                require(path.read_bytes() == content, f"Refusing to overwrite changed manifest: {path}")
            else:
                path.write_bytes(content)
            report[f"{name}_sha256"] = hashlib.sha256(content).hexdigest()
        name = f"fixed-{args.total_trained}"
        (HERE / f"{name}-request.json").write_text(json.dumps(request, indent=2, sort_keys=True)+"\n")
        (HERE / f"{name}-audit.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
