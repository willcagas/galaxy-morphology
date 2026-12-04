"""Preserve explicit, pre-generation billing rejections before a user-initiated retry."""
import fcntl
import json
from pathlib import Path
from uuid import uuid4

from evaluate import HERE, MODEL, inputs


def preserve_rejections(root, rows):
    for row in rows:
        path = root / "replies" / (row["id"] + ".json")
        if not path.exists():
            continue
        receipt = json.loads(path.read_bytes())
        if (set(receipt) != {"error", "id", "sha256", "model", "reserved", "complete"}
                or receipt["complete"] is not False
                or receipt["error"].split() != ["HTTP", "402", "RESOURCE_EXHAUSTED"]
                or receipt["id"] != row["id"] or receipt["sha256"] != row["sha256"]
                or receipt["model"] != MODEL):
            continue
        archive = root / "billing-rejections"
        archive.mkdir(exist_ok=True)
        path.rename(archive / (row["id"] + "-" + uuid4().hex + ".json"))
        print("Previous payment rejection saved. The image is eligible for the next attempt.")


if __name__ == "__main__":
    with (HERE / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The comparison is already running.")
        preserve_rejections(HERE, inputs())
