import hashlib
import json
import os
import re
from pathlib import Path

LABELS = ("round elliptical", "in-between elliptical", "cigar-shaped elliptical", "edge-on", "barred spiral", "unbarred spiral", "irregular", "merger")
PROMPT = ("[Output Constraints] Return the answer as one of the following options: 'A:round elliptical', "
          "'B:in-between elliptical', 'C:cigar-shaped elliptical', 'D:edge-on', 'E:Barred spirals', "
          "'F:Unbarred spirals', 'G:Irregular', 'H:merger'  Now, based on the morphological image, "
          "return the choice. Reply with the single letter A through H.")


def prediction(raw):
    """Accept a single letter or its unambiguous matching class name."""
    text = (raw or "").strip().strip("*").strip().rstrip(".").strip()
    text = re.sub(r"^(?:answer|option|choice)\s*[:=]?\s+", "", text, flags=re.I)
    match = re.fullmatch(r"([A-H])(?:\s*[:.)-]\s*(.*))?", text, flags=re.I)
    index, named = None, ""
    if match:
        index = ord(match[1].upper()) - ord("A")
        named = (match[2] or "").strip().lower().strip("*")
    else:
        named = text.lower()
    if named in ("barred spirals", "unbarred spirals"):
        named = named[:-1]
    if index is None:
        return named if named in LABELS else None
    return LABELS[index] if named in ("", LABELS[index]) else None


def run(client, task, data):
    from trajectory.types.artifacts import Artifact
    if hashlib.sha256(data).hexdigest() != task["sha256"]:
        raise ValueError("Frozen JPEG bytes changed")
    tid = client.trajectories.create().tid
    record = {"id": task["id"], "image_sha256": task["sha256"], "raw": "", "prediction": None, "valid": False}
    terminal = "ERROR"
    try:
        image = client.post(f"/api/v1/trajectories/{tid}/artifacts/content", cast_to=Artifact, content=data,
                            options={"headers": {"Content-Type": "application/octet-stream"}, "params": {"media_type": "image/jpeg"}})
        record["artifact_id"] = image.artifact_id
        content = [{"type": "image", "artifact_id": image.artifact_id}, {"type": "text", "text": PROMPT}]
        completion = client.chat.completions.create(model="policy", messages=[{"role": "user", "content": content}],
                                                    x_trajectory_id=tid, idempotency_key=tid + ":galaxy")
        reply = completion.choices[0]
        record.update(raw=reply.message.content or "", finish_reason=reply.finish_reason,
                      usage=completion.usage.model_dump(mode="json") if completion.usage else None)
        if reply.finish_reason == "stop":
            record["prediction"] = prediction(record["raw"])
        record["valid"] = record["prediction"] is not None
        terminal = "TRUNCATION" if reply.finish_reason == "length" else "ENV_DONE"
    except Exception as error:
        record["error"] = type(error).__name__
    client.trajectories.log_reward(tid, name="accuracy", value=float(record["prediction"] == task["label"]),
                                   explanation=json.dumps(record), weight=1, extra_body={"reward_id": tid + ":accuracy"})
    client.trajectories.complete(tid, termination_reason=terminal)


if __name__ == "__main__":
    from trajectory import Client
    root = Path(__file__).resolve().parent
    tasks = {row["id"]: row for row in json.loads((root / "tasks.json").read_text())}
    task = tasks[os.environ["GALAXY_CASE"]]
    run(Client(max_retries=0), task, (root / "images" / (task["id"] + ".jpg")).read_bytes())
