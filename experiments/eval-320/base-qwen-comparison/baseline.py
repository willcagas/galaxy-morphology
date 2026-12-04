"""Collect an untrained Qwen baseline on the existing, label-blind frozen 320."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
sys.path.insert(0, str(PANEL))
import run as campaign
from screen import client, dump, lock, read, save, sha

transport = campaign.transport
require = transport.require
previous = PANEL / "run-state"
budget = 1.0


def plan():
    tasks = campaign.inputs()
    original = read(previous / "selected.json")
    files, digest = campaign.bundle(tasks)
    trained = read(previous / "candidate/launch.json")["request"]
    request = {key: value for key, value in trained.items() if key != "parent_checkpoint_id"}
    request["display_name"] = "AstroSight fresh320 untrained Qwen " + digest[:8]
    require(sha((PANEL / "run.py").read_bytes()) == original["runner_sha256"]
            and sha((campaign.PREVIOUS / "final_run.py").read_bytes()) == original["transport_sha256"],
            "Frozen inference harness changed")
    require(sha(files["harness.py"]) == original["parser_sha256"] and digest == original["digest"]
            and request["options"] == transport.QWEN_OPTIONS == original["settings"]["candidate"]
            and request["base_model_slug"] == transport.QWEN, "Frozen Qwen comparison differs")
    return tasks, request, {"digest": digest, "checkpoint": None, "budget_usd": budget,
                            "settings": {"base": request["options"]}, "input_sha256": original["input_sha256"]}


def collect():
    tasks, request, selection = plan()
    c = client()
    bench = request["bench_id"]
    spec = dump(c.specs.retrieve(bench))
    require(spec["agent_id"] == transport.PID and spec["benchmark_type"] == "decision", "Unexpected benchmark")
    mapping = transport.remote_tasks(c, bench, tasks)
    require(mapping == read(previous / "decision/mapping.json"), "Published task IDs changed")
    campaign.STATE = transport.STATE = HERE
    transport.MODELS = {"base": transport.QWEN}
    with lock(HERE / "monitor-lock"):
        save(HERE / "decision/mapping.json", mapping)
        save(HERE / "selection.json", selection)
        path = HERE / "base/launch.json"
        slug = request["base_model_slug"]
        existing = [dump(c.evals.runs.retrieve(r.eval_run_id)) for r in c.evals.runs.list(bench, base_model_slug=slug)]
        matches = [r for r in existing if r.get("parent_checkpoint_id") is None]
        require(len(matches) <= 1, "Multiple previous untrained runs: inspect before launching anything")
        key = "fresh320-untrained-qwen-" + selection["digest"]
        prior = read(path) if path.exists() else {"request": request, "idempotency_key": key}
        require(prior["request"] == request and prior["idempotency_key"] == key, "Previous launch settings differ")
        if matches:
            run = matches[0]
            transport.validate_run(run, request, len(tasks))
            rid = run["eval_run_id"]
            require(prior.get("run_id", rid) == rid, "Saved run ID differs")
        else:
            require(not prior.get("run_id"), "Recorded run absent from platform listing")
            save(path, prior)
            rid = c.evals.create(**request, idempotency_key=key).eval_run_id
        save(path, {**prior, "run_id": rid})
        print("Untrained Qwen run", rid, flush=True)
        campaign.collect_phase(c, selection, {"base": tasks})
        require(transport.publish_results("base", tasks, selection), "Coverage incomplete; inspect missing rows only")
        costs = dump(c.billing.list_run_costs(limit=50, offset=0, sort="launch_at", order="desc"))["items"]
        item = next((r for r in costs if r["run_id"] == rid), None)
        save(HERE / "billing.json", {"snapshot_utc": datetime.now(timezone.utc).isoformat(), "run_id": rid,
                                      "posted_usd": item["cents"]/100 if item else None, "billing": item})
        print("Verified 320 independent decisions. Receipt saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--go", action="store_true")
    if parser.parse_args().go:
        collect()
    else:
        tasks, req, selection = plan()
        print("Verified",len(tasks),"frozen galaxies and the original Qwen settings.",req["bench_id"])
