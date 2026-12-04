"""Offline factory for a prepared native Trajectory decision benchmark."""
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_spec(frozen_dir=None):
    frozen = Path(frozen_dir) if frozen_dir is not None else Path(__file__).resolve().parent / "frozen"
    root = frozen / "bundle"
    audit = json.loads((frozen / "audit.json").read_text())
    splits_file = frozen / "splits.json"
    if file_sha(splits_file) != audit["split_sha256"]:
        raise ValueError("Unexpected benchmark splits")
    splits = json.loads(splits_file.read_text())
    tasks = json.loads((root / "tasks.json").read_text())
    if tasks.keys() != splits.keys() or set(splits.values()) != {"train", "test"}:
        raise ValueError("The benchmark split manifest and task IDs disagree")
    expected_names = {"Dockerfile", "harness.py", "decision_harness.py", "tasks.json"}
    specs, counts = [], Counter()
    for key in sorted(tasks):
        t = tasks[key]
        if not re.fullmatch(r"[gh]-[a-f0-9]+", key) or t["id"] != key or set(t) != {"id", "letter", "sha256"}:
            raise ValueError(f"Unexpected task format: {key}")
        name = f"images/{key}.jpg"
        expected_names.add(name)
        counts[(splits[key], t["letter"])] += 1
        specs.append(TaskSpec(name=key, split=splits[key],
                              run_command="python /app/decision_harness.py",
                              env_resources={"cpus": .25, "memory_mb": 256},
                              env_vars={"GALAXY_CASE": key}))
    recorded_counts = {(s, l): n for s, vals in audit["counts_per_class"].items() for l, n in vals.items()}
    if counts != recorded_counts:
        raise ValueError("Unexpected target or split counts")
    hashes = {p.relative_to(root).as_posix(): file_sha(p) for p in root.rglob("*") if p.is_file()}
    if hashes.keys() != expected_names or any(hashes[f"images/{k}.jpg"] != t["sha256"] for k, t in tasks.items()):
        raise ValueError("Runtime bundle contains a missing, changed or extra file")
    h = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if h != audit["bundle_digest"]:
        raise ValueError("Runtime content differs from the prepared bundle")
    n = sum(v for (s, _), v in counts.items() if s == "train")
    spec = BenchmarkSpec(name=f"galaxy-Qwen4B-RLCD-{n}-{h[:8]}",
                         description=audit.get("description", "Classify each galaxy image into one of eight AstroSight morphologies. "
                                                             "The test split is reserved development validation."),
                         visibility="private", benchmark_type="decision",
                         runtime=DockerfileBuild("Dockerfile"), tasks=specs)
    return spec, root


if __name__ == "__main__":
    spec, root = build_spec()
    print(json.dumps({"sdk": version("trajectory-sdk"), "name": spec.name, "type": spec.benchmark_type,
                      "counts": dict(Counter(t.split for t in spec.tasks)), "root": str(root)}))
