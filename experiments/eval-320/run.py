"""Run one frozen, 320-image, three-model confirmation on AstroSight's test split."""
import argparse
import io
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / "official-check"
sys.path.insert(0, str(PREVIOUS))
import final_run as transport

from screen import client, dump, lock, read, save, sha

SIZE = 320
STATE = HERE / "run-state"
MODELS = {name: transport.MODELS[name] for name in ("candidate", "astra", "opus")}
CHECKPOINT = "cpt_d14dc0c9-652a-4915-a336-71d53484c59e"
TRAIN_RUN = "trn_68b2796112ac45e78c8b5f8b4f5dcadb"
STEP = 122
require = transport.require


def settings():
    prior = read(PREVIOUS / "run-state/selected.json")["settings"]
    actual = {name: dict(transport.QWEN_OPTIONS if name == "candidate" else transport.FRONTIER_OPTIONS)
              for name in MODELS}
    require(all(actual[name] == prior[name] for name in MODELS), "Prior model settings changed")
    return actual


def inputs():
    path = HERE / "inputs.jsonl"
    audit = read(HERE / "freeze.json")
    require(sha(path.read_bytes()) == audit["public_manifest_sha256"], "Input manifest changed")
    rows = transport.stream_jsonl(path)
    require(len(rows) == SIZE, "Wrong confirmation size")
    expected = {"id", "image", "sha256", "pixels_sha256"}
    require(all(set(r) == expected and re.fullmatch(r"h-[0-9a-f]{16}", r["id"])
                and r["image"] == f'images/{r["id"]}.jpg' for r in rows), "Input manifest is not blind")
    for key in ("id", "sha256", "pixels_sha256"):
        require(len({r[key] for r in rows}) == SIZE, f"Duplicate {key}")
    old = transport.stream_jsonl(PREVIOUS / "inputs.jsonl")
    for key in ("id", "sha256", "pixels_sha256"):
        require({r[key] for r in rows}.isdisjoint(r[key] for r in old), "Overlaps previous monitored sample")
    return {r["id"]: r for r in rows}


def bundle(tasks):
    files = {"Dockerfile": transport.DOCKER, "harness.py": (ROOT/"runner/harness.py").read_bytes(),
             "blind.py": (PREVIOUS/"blind.py").read_bytes(), "tasks.json": json.dumps(tasks, sort_keys=True).encode()}
    old_sources = PREVIOUS / "run-state/upload-files"
    for name in ("Dockerfile", "blind.py", "harness.py"):
        require(files[name] == (old_sources/name).read_bytes(), f"Original inference code changed: {name}")
    for r in tasks.values():
        blob = (HERE/r["image"]).read_bytes()
        require(sha(blob) == r["sha256"], "JPEG differs from freeze")
        with Image.open(io.BytesIO(blob)) as image:
            require(image.format == "JPEG" and image.size == (224,224)
                    and sha(image.convert("RGB").tobytes()) == r["pixels_sha256"], "Decoded photo differs from freeze")
        files[r["image"]] = blob
    digest = sha(json.dumps({name: sha(blob) for name,blob in files.items()}, sort_keys=True).encode())
    return files, digest


def selection(tasks, allowance):
    require(math.isfinite(allowance) and allowance > 0, "Positive monitored allowance required")
    files, digest = bundle(tasks)
    model = read(ROOT/"training/astrosight-full/state/to8000/checkpoint-122.json")
    require(model["training_run_id"] == TRAIN_RUN and model["checkpoint_id"] == CHECKPOINT
            and model["base_model_slug"] == MODELS["candidate"] and model["step_index"] == STEP
            and model["is_deployable"], "Local final checkpoint receipt differs")
    selected = {
        "checkpoint": CHECKPOINT, "train_run": TRAIN_RUN, "local_step": STEP, "budget_usd": allowance,
        "n": SIZE, "digest": digest, "settings": settings(),
        "input_sha256": read(HERE/"freeze.json")["public_manifest_sha256"],
        "freeze_sha256": sha((HERE/"freeze.json").read_bytes()),
        "protocol_sha256": sha((HERE/"protocol.md").read_bytes()), "scorer_sha256": sha((HERE/"score.py").read_bytes()),
        "runner_sha256": sha(Path(__file__).read_bytes()), "transport_sha256": sha((PREVIOUS/"final_run.py").read_bytes()),
        "parser_sha256": sha(files["harness.py"]), "collector_sha256": sha(files["blind.py"]),
    }
    return selected, files


def commit(c, tasks, allowance):
    selected, files = selection(tasks, allowance)
    checkpoint = dump(c.rl.checkpoints.retrieve(TRAIN_RUN, STEP))
    require(checkpoint["checkpoint_id"] == CHECKPOINT and checkpoint["training_run_id"] == TRAIN_RUN
            and checkpoint["is_deployable"] and checkpoint["base_model_slug"] == MODELS["candidate"]
            and checkpoint["step_index"] == STEP, "Online checkpoint differs")
    train = dump(c.rl.runs.retrieve(TRAIN_RUN))
    require(train["agent_id"] == transport.PID and train["base_model_slug"] == MODELS["candidate"],
            "Wrong training project or model")
    directory = STATE/"upload-files"
    path = STATE/"selected.json"
    with lock(STATE):
        if path.exists():
            require(read(path) == selected, "A different evaluation is already frozen")
        else:
            save(path, selected)
        for name, blob in files.items():
            dest = directory/name
            if dest.exists():
                require(dest.read_bytes() == blob, "Frozen upload changed")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)
        require({str(f.relative_to(directory)) for f in directory.rglob("*") if f.is_file()} == set(files),
                "Unexpected files in upload directory")
    return selected


def launch(c, model, bench, selected, repair_count=0):
    require(model in MODELS and selected["checkpoint"] == CHECKPOINT, "Unexpected checkpoint or system")
    tag = f"repair-{model}" if repair_count else model
    scope = STATE/tag
    req_settings = dict(selected["settings"][model])
    require(req_settings == settings()[model], "Frozen settings changed")
    if repair_count:
        require(1 <= repair_count <= SIZE, "Invalid recovery size")
        req_settings.update(val_max_concurrent_trajectories=2, trajectory_timeout_seconds=900)
    request = {"bench_id": bench, "base_model_slug": MODELS[model], "task_split": "test", "options": req_settings,
               "display_name": f"AstroSight fresh320 {tag} {selected['digest'][:8]}"}
    if model == "candidate":
        request["parent_checkpoint_id"] = CHECKPOINT
    path = scope/"launch.json"
    dedup = f"fresh320-{tag}-{selected['digest']}-{CHECKPOINT}"
    with lock(scope):
        if path.exists():
            prior = read(path)
            require(prior["request"] == request and prior["idempotency_key"] == dedup,
                    "Different prior request for this system")
            if prior.get("run_id"):
                return prior["run_id"]
            matches = [dump(r) for r in c.evals.runs.list(bench, base_model_slug=MODELS[model])
                       if r.display_name == request["display_name"]]
            require(len(matches) <= 1, "Ambiguous previous creation")
            if matches:
                transport.validate_run(matches[0], request, repair_count or SIZE)
                save(path, {**prior, "run_id": matches[0]["eval_run_id"]})
                return matches[0]["eval_run_id"]
        available = c.evals.list_options(bench_id=bench, base_model_slug=MODELS[model])
        options = next(m.options for m in available.models if m.base_model_slug == MODELS[model])
        for key, value in req_settings.items():
            option = options[key]
            require(not option.choices or value in option.choices, f"Unsupported {key}={value}")
            if isinstance(value, (float, int)):
                require((option.min is None or option.min <= value) and (option.max is None or value <= option.max),
                        f"Unsupported {key}={value}")
        receipt = {"request": request, "idempotency_key": dedup}
        save(path, receipt)
        created = c.evals.create(**request, idempotency_key=dedup)
        save(path, {**receipt, "run_id": created.eval_run_id})
        return created.eval_run_id


def read_progress(c, tasks_by_model, repair):
    with ThreadPoolExecutor(max_workers=len(tasks_by_model)) as pool:
        futures = {k: pool.submit(transport.snapshot, c, k, tasks, repair)
                   for k, tasks in tasks_by_model.items()}
        progress = {k: job.result() for k, job in futures.items()}
    billed = dump(c.billing.list_run_costs(limit=50, offset=0, sort="launch_at", order="desc"))["items"]
    return progress, billed


def collect_phase(c, selected, tasks_by_model, repair=False):
    if not tasks_by_model:
        return
    previous = read(STATE/"primary-spend.json") if repair else {}
    failures = 0
    while True:
        try:
            progress, visible = read_progress(c, tasks_by_model, repair)
        except ValueError:  # Model, image, task, or answer verification failed.
            transport.stop_existing(c)
            raise
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status in (400, 401, 403, 422):
                raise
            failures += 1
            print(f"Status read interrupted ({type(error).__name__}); retry {failures}.", flush=True)
            time.sleep(min(30, failures*3))
            continue
        failures = 0
        amounts = {s["run_id"]: s["token_cost"] for s in progress.values()}
        amounts.update(previous)
        billed = {r["run_id"]: r["cents"]/100 for r in visible if r["run_id"] in amounts}
        current = {rid: max(v, billed.get(rid, 0)) for rid, v in amounts.items()}
        floor = sum(current.values())
        pending = sum(min(s["requested"]-s["verified"]-s["technical"], s["concurrency"]) *
                      (selected["settings"][k]["max_output_tokens_per_turn"]*transport.RATES[k][1]
                       + 1000*transport.RATES[k][0])/1e6
                      for k, s in progress.items() if s["status"] not in transport.TERMINAL)
        prefix = "recovery-" if repair else ""
        receipt = {"phase": "recovery" if repair else "original", "models": progress,
                   "posted_usd_by_run": billed, "observed_usd_floor": floor,
                   "pending_token_reserve_usd": pending, "allowance_usd": selected["budget_usd"],
                   "runtime_reserve_usd": .5}
        save(STATE/(prefix+"monitor.json"), receipt)
        print(json.dumps(receipt), flush=True)
        if all(s["status"] in transport.TERMINAL for s in progress.values()):
            save(STATE/("recovery-spend.json" if repair else "primary-spend.json"), current)
            return
        if floor+pending+.5 >= selected["budget_usd"]:
            transport.stop_existing(c)
            raise RuntimeError("Reached the monitored spending allowance.")
        time.sleep(20)


# Keep the previous (already frozen) campaign's code on disk untouched. Its collection
# functions use module-level paths and call launch() for verified zero-call recoveries.
transport.HERE = HERE
transport.STATE = STATE
transport.MODELS = MODELS
transport.launch = launch
transport.collect_phase = collect_phase


def estimate():
    source = read(PREVIOUS/"run-state/monitor.json")["models"]
    return {k: SIZE*source[k]["token_cost"]/source[k]["verified"] for k in MODELS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "prepare", "run", "watch"))
    p.add_argument("--budget-usd", type=float)
    p.add_argument("--go", action="store_true")
    args = p.parse_args()
    tasks = inputs()
    if args.action == "plan":
        _, digest = bundle(tasks)
        return {"size": SIZE, "systems": MODELS, "checkpoint": CHECKPOINT, "bundle_digest": digest,
                "estimated_token_cost_usd": estimate(), "settings": settings()}
    require(args.go, "Online work needs --go")
    c = client()
    if args.action in ("prepare", "run"):
        require(args.budget_usd is not None, "Set monitored spending allowance")
        selected = commit(c, tasks, args.budget_usd)
        benches = {kind: transport.register(c, kind, selected, tasks) for kind in ("decision","generative")}
        if args.action == "prepare":
            return {"benches": benches, "new_paid_evaluations": 0}
        for model in MODELS:
            print(model, launch(c, model, benches[transport.kind(model)], selected), flush=True)
    else:
        selected = read(STATE/"selected.json")
        expected, _ = selection(tasks, selected["budget_usd"])
        require(expected == selected, "Frozen evaluation changed")
    with lock(STATE/"monitor-lock"):
        transport.watch(c, selected, tasks)
    return {"coverage": read(STATE/"coverage.json")}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
