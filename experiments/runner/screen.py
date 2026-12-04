"""Paired zero-shot image screen. Plan is offline. Every launch is explicit."""
import argparse
import contextlib
import fcntl
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from harness import LABELS, PROMPT, prediction

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
STATE = HERE / "state"
MODELS = {"astra": "openai/gpt-6-astra", "opus": "anthropic/claude-opus-5.5"}
STAGES = {"probe": (0, 1), "expand": (1, 4), "confirm": (4, 8)}
OPTIONS = {"reasoning_effort": "medium", "max_output_tokens_per_turn": 8192, "temperature": 0.0,
           "val_max_concurrent_trajectories": 2, "val_trajectories_per_task": 1,
           "image_max_pixels": 224 * 224, "trajectory_timeout_seconds": 600}
PROJECT = "Galaxy morphology"
DOCKER = b"FROM python:3.12-slim\nWORKDIR /app\nRUN pip install --no-cache-dir trajectory-sdk==0.11.5\nCOPY tasks.json harness.py /app/\nCOPY images/ /app/images/\n"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def dump(value):
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def packet(stage):
    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text().splitlines() if line]
    if Counter(r["label"] for r in rows) != {label: 8 for label in LABELS}:
        raise ValueError("Expected eight original images in each of eight classes")
    ordered = sorted(rows, key=lambda row: row["id"])
    if len({r["id"] for r in ordered}) != len(rows):
        raise ValueError("Duplicate case ID")
    start, end = STAGES[stage]
    for block in range(1, 9):
        if Counter(r["label"] for r in rows if r["block"] == block) != {label: 1 for label in LABELS}:
            raise ValueError("Each frozen wave must contain one galaxy per class")
    selected = {r["id"] for r in rows if start < r["block"] <= end}
    files = {"harness.py": (HERE / "harness.py").read_bytes(), "Dockerfile": DOCKER}
    tasks, all_images = [], set()
    for row in ordered:
        key = row["id"]
        if not key or not key.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Case ID must be an opaque filename token")
        image = (DATA / row["image"]).resolve()
        if not image.is_relative_to(DATA.resolve()):
            raise ValueError("Image outside manifest directory")
        raw = image.read_bytes()
        digest = sha(raw)
        if not raw.startswith(b"\xff\xd8\xff") or not raw.endswith(b"\xff\xd9") or digest in all_images:
            raise ValueError("Duplicate or non-JPEG image")
        if row["sha256"] != digest:
            raise ValueError("Image differs from manifest")
        all_images.add(digest)
        if key in selected:
            tasks.append({"id": key, "label": row["label"], "sha256": digest})
            files["images/" + key + ".jpg"] = raw
    files["tasks.json"] = json.dumps(tasks, sort_keys=True).encode()
    digest = sha(json.dumps({k: sha(v) for k, v in files.items()}, sort_keys=True).encode())
    return files, tasks, digest


def client():
    from trajectory import Client
    c = Client(timeout=50, max_retries=0)
    if c.organizations.retrieve_current().get("organization_key") != "will-s-org":
        raise ValueError("Unexpected organization")
    return c


@contextlib.contextmanager
def lock(state):
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def upload(c, stage, files, tasks, digest):
    from trajectory import BenchmarkSpec, TaskSpec
    from trajectory.lib import DockerfileBuild, get_operation, start_push
    directory = STATE / stage
    path = directory / "upload.json"
    state = read(path) if path.exists() else {"digest": digest}
    if state["digest"] != digest:
        raise ValueError("Different input freeze already occupies this stage")
    if state.get("bench_id"):
        return state
    frozen = directory / "frozen"
    for name, data in files.items():
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Existing upload snapshot differs")
        target.write_bytes(data)
    with lock(STATE):
        projects = [p for p in c.projects.list(search=PROJECT) if p.name == PROJECT]
        if len(projects) > 1:
            raise ValueError("Project identity ambiguous")
        project = projects[0] if projects else c.projects.create(name=PROJECT, description="Galaxy Zoo 2 image morphology, paired vision-model evaluations.")
    project_id = project.agent_id
    if state.get("project_id", project_id) != project_id:
        raise ValueError("Project identity changed")
    state["project_id"] = project_id
    spec = BenchmarkSpec(name=f"astrosight-galaxy-{stage}-{digest[:10]}", benchmark_type="generative",
                         description="Zero-shot Galaxy Zoo image classification. Reserved development images from authors' training release.",
                         runtime=DockerfileBuild("Dockerfile"), tasks=[
                             TaskSpec(name=t["id"], split="test", env_resources={"cpus": .25, "memory_mb": 256},
                                      run_command="python /app/harness.py", env_vars={"GALAXY_CASE": t["id"]}) for t in tasks])
    if state.get("operation_id"):
        operation = get_operation(c, state["operation_id"])
    else:
        operation = start_push(c, spec, agent_id=project_id, root=frozen, build_images=True, idempotency_key="galaxy-upload-" + digest)
        state["operation_id"] = operation.id
        save(path, state)
    result = operation.result(timeout=1800)
    state["bench_id"] = result.status.bench_id
    if not c.specs.retrieve_readiness(state["bench_id"]).ready:
        raise ValueError("Uploaded spec not ready yet")
    save(path, state)
    return state


def launch(c, args, tasks, digest):
    import math
    path = STATE / args.stage
    bench = read(path / "upload.json")
    if bench["digest"] != digest:
        raise ValueError("Uploaded inputs differ")
    ids = {r["id"] for r in tasks}
    remote = list(c.specs.tasks.list(bench["bench_id"]))
    if len(remote) != len(tasks) or {t.label for t in remote} != ids or any(t.split != "test" for t in remote):
        raise ValueError("Remote task list differs from this batch")
    model = MODELS[args.model]
    options = c.evals.list_options(bench_id=bench["bench_id"], base_model_slug=model)
    entry = next(x for x in options.models if x.base_model_slug == model)
    for key, value in OPTIONS.items():
        opt = entry.options[key]
        if opt.choices and value not in opt.choices:
            raise ValueError(f"Unsupported {key}={value}")
        if isinstance(value, (float, int)) and ((opt.min is not None and value < opt.min) or (opt.max is not None and value > opt.max)):
            raise ValueError(f"Option out of range: {key}")
    if not all(x is not None and math.isfinite(x) and x > 0 for x in (args.reserve_usd, args.budget_usd)):
        raise ValueError("Positive monitored estimate and joint campaign allowance required")
    request = {"bench_id": bench["bench_id"], "base_model_slug": model, "display_name": f"galaxy-{args.stage}-{args.model}",
               "task_split": "test", "options": OPTIONS}
    record = {"digest": digest, "request": request, "reserve_usd": args.reserve_usd}
    dest = path / args.model / "launch.json"
    with lock(STATE):
        if dest.exists():
            prior = read(dest)
            if prior["request"] != request or prior["digest"] != digest:
                raise ValueError("An incompatible run occupies this stage")
            if prior.get("run_id"):
                return prior
            raise ValueError("Previous launch pending; reconcile before retry")
        reserved = sum(read(p)["reserve_usd"] for p in STATE.glob("*/*/launch.json"))
        if reserved + args.reserve_usd > args.budget_usd + 1e-8:
            raise ValueError("Would exceed campaign allowance")
        save(dest, record)
        run = c.evals.create(**request, idempotency_key=f"galaxy-{args.model}-{digest}")
        record["run_id"] = run.eval_run_id
        save(dest, record)
        return record


def capture_image(c, artifact_id, original, destination):
    import httpx2
    from PIL import Image
    remote = dump(c.artifacts.retrieve(artifact_id))
    url = remote.pop("download_url")
    if remote["artifact_id"] != artifact_id or urlsplit(url).scheme != "https":
        raise ValueError("Invalid captured image reference")
    if not 0 < remote["size_bytes"] <= 2_000_000:
        raise ValueError("Unexpected image size")
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.is_file():
        captured = destination.read_bytes()
    else:
        chunks = bytearray()
        # Signed artifact download on a new client. No organization API header.
        with httpx2.Client(timeout=45, follow_redirects=True) as http:
            with http.stream("GET", url) as result:
                result.raise_for_status()
                for chunk in result.iter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > remote["size_bytes"]:
                        raise ValueError("Oversized capture")
        captured = bytes(chunks)
    if len(captured) != remote["size_bytes"]:
        raise ValueError("Incomplete captured image")
    if remote.get("md5"):
        import base64
        if base64.b64encode(hashlib.md5(captured).digest()).decode() != remote["md5"]:
            raise ValueError("Captured image digest differs from the service")
    if not destination.exists():
        destination.write_bytes(captured)
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(captured)) as b:
        if (a.size != (224, 224) or b.size != a.size or b.mode not in {"L", "RGB", "RGBA"}
                or (b.mode == "RGBA" and b.getchannel("A").getextrema() != (255, 255))):
            raise ValueError("Capture dimensions, colors, or alpha changed")
        pixels = a.convert("RGB").tobytes()
        if pixels != b.convert("RGB").tobytes():
            raise ValueError("Captured galaxy pixels differ from the published photograph")
    return {"captured_artifact_id": artifact_id, "captured_sha256": sha(captured),
            "rgb_sha256": sha(pixels), "identical_file": captured == original, "exact_pixels": True}


def collect(c, stage, model, tasks, digest):
    path = STATE / stage / model
    record = read(path / "launch.json")
    if record["digest"] != digest:
        raise ValueError("Launch digest differs")
    run_id = record["run_id"]
    run = dump(c.evals.runs.retrieve(run_id))
    save(path / "resolved.json", run)
    if (run["bench_id"] != record["request"]["bench_id"] or run["base_model_slug"] != MODELS[model]
            or any(run["options"].get(k) != v for k, v in OPTIONS.items())):
        raise ValueError("Resolved run settings differ")
    metas = list(c.trajectories.list(eval_run_id=run_id))
    status = str(run["status"]).lower()
    if status not in {"succeeded", "completed"}:
        return {"status": run["status"], "terminal_failure": status in {"failed","error","cancelled","canceled"},
                "started": len(metas), "expected": len(tasks)}
    mapping = {t.task_id: t.label for t in c.specs.tasks.list(run["bench_id"])}
    source = {r["id"]: r for r in tasks}
    if len(metas) != len(tasks) or {mapping[m.task_id] for m in metas} != set(source):
        raise ValueError("Incomplete or duplicate cases")
    def one(meta):
        tid = meta.trajectory_id
        task = source[mapping[meta.task_id]]
        detail = dump(c.trajectories.retrieve(tid, include_reward_components=True))
        steps = [dump(s) for s in c.trajectories.steps.list(tid)]
        save(path / "raw" / f"{tid}.json", {"detail": detail, "steps": steps})
        rewards = [rw for rw in detail["reward_components"] if rw["name"] == "accuracy"]
        if len(rewards) != 1:
            raise ValueError("Missing model reply or reward")
        logged = json.loads(rewards[0]["explanation"])
        if logged["id"] != task["id"] or logged["image_sha256"] != task["sha256"]:
            raise ValueError("Image attribution changed")
        messages = [m for s in steps for m in (s.get("messages") or [])]
        users = [m for m in messages if m["role"] == "user"]
        assistants = [m for m in messages if m["role"] == "assistant"]
        parts = users[0]["content"] if len(users) == 1 else []
        if (not isinstance(parts, list) or len(parts) != 2
                or [s.get("text") for s in parts if s["type"] == "text"] != [PROMPT]
                or len([s for s in parts if s["type"] == "image" and s.get("artifact_id")]) != 1):
            raise ValueError("Model request with exact text and one image was not recorded")
        image_part = next(s for s in parts if s["type"] == "image")
        frozen_image = STATE / stage / "frozen" / "images" / (task["id"] + ".jpg")
        capture = capture_image(c, image_part["artifact_id"], frozen_image.read_bytes(), path / "captured" / f"{tid}.bin")
        if len(assistants) != 1 or assistants[0].get("content", "") != logged["raw"]:
            raise ValueError("Model reply differs from harness log")
        predicted = prediction(logged["raw"]) if assistants[0].get("finish_reason") == "stop" else None
        if predicted != logged["prediction"]:
            raise ValueError("Recomputed model answer differs")
        if detail.get("termination_reason") not in {"ENV_DONE", "TRUNCATION"}:
            raise ValueError("Technical trajectory failure; no aggregate result")
        return {**logged, **capture, "label": task["label"], "trajectory_id": tid}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = sorted(pool.map(one, metas), key=lambda r: r["id"])
    save(path / "results.json", rows)
    return {"status": run["status"], "n": len(rows), "correct": sum(r["label"] == r["prediction"] for r in rows),
            "invalid": sum(not r["valid"] for r in rows), "results": str(path / "results.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", nargs="?", default="plan", choices=["plan", "upload", "launch", "collect"])
    p.add_argument("--stage", choices=STAGES, default="probe")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--reserve-usd", type=float)
    p.add_argument("--budget-usd", type=float)
    p.add_argument("--go", action="store_true")
    args = p.parse_args()
    files, tasks, digest = packet(args.stage)
    if args.action == "plan":
        result = {"stage": args.stage, "tasks_each": len(tasks), "settings": OPTIONS, "models": MODELS,
                  "digest": digest, "paid_calls": 0, "counts": dict(Counter(t["label"] for t in tasks))}
    elif args.action == "upload" and args.go:
        with lock(STATE / args.stage):
            result = upload(client(), args.stage, files, tasks, digest)
    elif args.action == "launch" and args.go and args.model:
        result = launch(client(), args, tasks, digest)
    elif args.action == "collect" and args.model:
        result = collect(client(), args.stage, args.model, tasks, digest)
    else:
        p.error("Upload/launch requires --go, launch/collect requires --model, launch also needs a monitored budget and reservation.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
