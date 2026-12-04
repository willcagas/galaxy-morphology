"""Trajectory container entrypoint: emit one prediction and never load a label."""
import hashlib
import json
import math
import os
from pathlib import Path

from harness import PROMPT

LETTERS = "ABCDEFGH"
QUESTION = {"type": "choice", "name": "morphology",
            "instructions": "Select the letter corresponding to the galaxy morphology.",
            "choices": [{"value": s} for s in LETTERS]}


def check_distribution(probs, choice):
    if set(probs) != set(LETTERS) or choice not in probs:
        raise ValueError("Incomplete probabilities or missing prediction")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in probs.values()):
        raise ValueError("Invalid probability")
    if abs(sum(probs.values()) - 1) > 1e-5 or probs[choice] < max(probs.values()) - 1e-6:
        raise ValueError("Decision distribution or modal choice differs")


def run(client, unit, image, mode):
    from trajectory.types.artifacts import Artifact
    if hashlib.sha256(image).hexdigest() != unit["sha256"]:
        raise ValueError("Frozen image changed")
    tid = client.trajectories.create().tid
    record = {"id": unit["id"], "sha256": unit["sha256"], "mode": mode}
    terminal = "ERROR"
    try:
        artifact = client.post(f"/api/v1/trajectories/{tid}/artifacts/content", cast_to=Artifact, content=image,
                               options={"headers": {"Content-Type": "application/octet-stream"},
                                        "params": {"media_type": "image/jpeg"}})
        parts = [{"type": "image", "artifact_id": artifact.artifact_id}, {"type": "text", "text": PROMPT}]
        if mode == "decision":
            response = client.decisions.create(model="policy", input=parts, questions=[QUESTION],
                                                x_trajectory_id=tid, idempotency_key=tid + ":morphology")
            d = response.result
            probs = {p.value: p.probability for p in d.probabilities}
            if len(d.probabilities) != 8:
                raise ValueError("Expected exactly eight probabilities")
            check_distribution(probs, d.choice)
            usage = d.usage
            record.update(choice=d.choice, probabilities=probs)
            terminal = "ENV_DONE"
        elif mode == "generative":
            response = client.chat.completions.create(model="policy", messages=[{"role":"user","content":parts}],
                                                       x_trajectory_id=tid, idempotency_key=tid + ":galaxy")
            if len(response.choices) != 1:
                raise ValueError("Unexpected number of model replies")
            reply = response.choices[0]
            record.update(raw=reply.message.content or "", finish_reason=reply.finish_reason)
            usage = response.usage
            terminal = "TRUNCATION" if reply.finish_reason == "length" else "ENV_DONE"
        else:
            raise ValueError("Unexpected inference mode")
        record.update(model=response.model, usage=usage.model_dump(mode="json") if usage else None)
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        terminal = "ERROR"
    # This is a transport-completeness indicator, not a science metric or training signal.
    client.trajectories.log_reward(tid, name="prediction_returned", value=int(terminal != "ERROR"),
                                   weight=1, explanation=json.dumps(record, allow_nan=False),
                                   extra_body={"reward_id": tid + ":returned"})
    client.trajectories.complete(tid, termination_reason=terminal)
    return terminal


if __name__ == "__main__":
    from trajectory import Client
    root = Path(__file__).resolve().parent
    unit = json.loads((root / "tasks.json").read_text())[os.environ["GALAXY_CASE"]]
    terminal = run(Client(max_retries=0), unit, (root / unit["image"]).read_bytes(), os.environ["GALAXY_MODE"])
    raise SystemExit(1 if terminal == "ERROR" else 0)
