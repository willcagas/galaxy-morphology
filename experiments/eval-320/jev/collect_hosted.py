"""Collect existing Jev decisions from Trajectory. Never creates or retries a run."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from PIL import Image

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
PREVIOUS = PANEL.parent / "official-check"
sys.path.insert(0, str(PREVIOUS))
spec = importlib.util.spec_from_file_location("jev_frozen_verifier", PREVIOUS / "final_run.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
from blind import QUESTION, check_distribution
from screen import dump, read, save, sha

MODEL = "typesafe/jev-1.14"
frozen.MODELS = {"jev": MODEL}
frozen.QWEN = MODEL  # Select the original verifier's eight-way decision branch.
require = frozen.require


@lru_cache(maxsize=1)
def images():
    path = HERE / "padded-manifest.jsonl"
    require(sha(path.read_bytes()) == "acf506c34bbc61ee147d224512f0d83aef7c7baed1ce79b06e47a41377aaa696",
            "Padded image manifest changed")
    return {row["id"]: row for row in frozen.stream_jsonl(path)}


def verify_capture(c, artifact_id, task):
    """Fetch image with its signed artifact URL only. Never persist a signed URL."""
    import httpx2

    metadata = dump(c.artifacts.retrieve(artifact_id))
    url = metadata["download_url"]
    size = metadata["size_bytes"]
    require(metadata["artifact_id"] == artifact_id and urlsplit(url).scheme == "https"
            and 0 < size <= 2_000_000, "Invalid captured image reference")
    raw = bytearray()
    with httpx2.Client(timeout=45, follow_redirects=True) as http:
        with http.stream("GET", url) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                raw.extend(chunk)
                require(len(raw) <= size, "Oversized captured PNG")
    require(len(raw) == size and sha(raw) == task["sha256"], "Captured PNG bytes differ from frozen input")
    if metadata.get("md5"):
        require(base64.b64encode(hashlib.md5(raw).digest()).decode() == metadata["md5"],
                "Captured image digest differs from artifact metadata")
    with Image.open(io.BytesIO(raw)) as photo:
        require(photo.format == "PNG" and photo.size == (280, 280) and photo.mode == "RGB"
                and sha(photo.tobytes()) == task["pixels_sha256"]
                and sha(photo.crop((28, 28, 252, 252)).tobytes()) == task["source_pixels_sha256"],
                "Captured padded or original galaxy pixels differ")


def verify_decision(task, meta, detail, steps):
    require(detail["trajectory_id"] == meta["trajectory_id"] and detail["task_id"] == meta["task_id"]
            and detail["status"] in ("completed", "finalizing"), "Trajectory identity or status changed")
    logged = frozen.log_record(detail)
    require(logged["id"] == task["id"] and logged["sha256"] == task["sha256"],
            "Remote identification of the blinded photograph differs")
    choice, artifact = frozen.verify_prediction("jev", logged, detail, steps)
    d = steps[0]["decision"]
    require(d["name"] == QUESTION["name"] and d["instructions"] == QUESTION["instructions"],
            "Question or decision prompt changed")
    check_distribution(logged["probabilities"], choice)
    usage = logged["usage"]
    require(isinstance(usage, dict) and all(type(usage.get(key)) is int and usage[key] >= 0
            for key in ("prompt_tokens", "completion_tokens")), "Token usage missing")
    return {"id": task["id"], "model": MODEL, "mode": "decision", "prediction": choice,
            "probabilities": {o["value"]: o["probability"] for o in d["choices"]},
            "sha256": task["source_sha256"], "pixels_sha256": task["source_pixels_sha256"],
            "padded_sha256": task["sha256"], "padded_pixels_sha256": task["pixels_sha256"],
            "trajectory_id": meta["trajectory_id"], "artifact_id": artifact, "usage": usage}


def collect_one(c, run_id, meta, task):
    tid = meta["trajectory_id"]
    path = HERE / "results" / (task["id"] + ".json")
    if path.exists():
        row = read(path)
        require((row["id"], row["trajectory_id"], row["eval_run_id"], row["model"], row["padded_sha256"])
                == (task["id"], tid, run_id, MODEL, task["sha256"]), "Cached decision identity changed")
        check_distribution(row["probabilities"], row["prediction"])
        return row
    detail = dump(c.trajectories.retrieve(tid, include_reward_components=True))
    steps = [dump(s) for s in c.trajectories.steps.list(tid, include_decisions=True)]
    row = verify_decision(task, meta, detail, steps)
    verify_capture(c, row["artifact_id"], task)
    row["eval_run_id"] = run_id
    save(path, row)
    return row


def collect(c, run_id, task_id_to_galaxy):
    tasks = images()
    expected = set(task_id_to_galaxy.values())
    require(re.fullmatch(r"evr_[a-zA-Z0-9_-]+", run_id)
            and len(expected) == len(task_id_to_galaxy) and expected <= tasks.keys(), "Invalid run or task mapping")
    run = dump(c.evals.runs.retrieve(run_id))
    require(run["base_model_slug"] == MODEL and not run.get("parent_checkpoint_id"), "Run has wrong Jev weights")
    metas = [dump(m) for m in c.trajectories.list(eval_run_id=run_id, limit=100)]
    require(len({m["task_id"] for m in metas}) == len(metas) == len({m["trajectory_id"] for m in metas})
            and all(m["task_id"] in task_id_to_galaxy for m in metas), "Duplicate or unexpected trajectories")
    terminal = [m for m in metas if m.get("termination_reason") or m.get("status") in ("failed", "error", "cancelled")]

    def inspect(meta):
        gid = task_id_to_galaxy[meta["task_id"]]
        fail = {"id": gid, "trajectory_id": meta["trajectory_id"], "task_id": meta["task_id"]}
        if meta.get("termination_reason") != "ENV_DONE":
            return None, {**fail, "reason": meta.get("termination_reason") or meta["status"]}
        try:
            return collect_one(c, run_id, meta, tasks[gid]), None
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            return None, {**fail, "reason": f"{type(exc).__name__}: {exc}"}
        # Transport faults propagate to the polling caller, allowing a fresh read without submitting inference.

    with ThreadPoolExecutor(max_workers=6) as workers:
        checked = list(workers.map(inspect, terminal))
    rows = [row for row, _ in checked if row is not None]
    failures = [failure for _, failure in checked if failure is not None]
    remaining = sorted(expected - {task_id_to_galaxy[m["task_id"]] for m in terminal})
    save(HERE / "trajectory" / run_id / "errors.json", failures)
    return {"count": len(rows), "failures": failures, "pending": len(remaining), "pending_ids": remaining,
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows), "status": run["status"]}
