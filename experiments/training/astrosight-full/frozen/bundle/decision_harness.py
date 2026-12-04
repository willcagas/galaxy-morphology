"""One image → one eight-way decision, supervised by the released class."""
import hashlib
import json
import math
import os
from pathlib import Path
from trajectory import Client
from trajectory.types.artifacts import Artifact
from harness import PROMPT

LETTERS = "ABCDEFGH"


def run(client, task, raw):
    if hashlib.sha256(raw).hexdigest() != task["sha256"] or task["letter"] not in tuple(LETTERS):
        raise ValueError("Image or training label differs from frozen manifest")
    tid = client.trajectories.create().tid
    terminal = "ERROR"
    record = {"id": task["id"], "image_sha256": task["sha256"], "valid": False}
    try:
        artifact = client.post(f"/api/v1/trajectories/{tid}/artifacts/content", cast_to=Artifact, content=raw,
                               options={"headers": {"Content-Type": "application/octet-stream"}, "params": {"media_type": "image/jpeg"}})
        response = client.decisions.create(model="policy", input=[{"type":"image", "artifact_id":artifact.artifact_id},
            {"type":"text", "text":PROMPT}], questions=[{"type":"choice", "name":"morphology",
                "instructions":"Select the letter corresponding to the galaxy morphology.", "choices":[{"value":s} for s in LETTERS]}],
            x_trajectory_id=tid, idempotency_key=tid + ":morphology")
        result = response.result
        probs = {p.value:p.probability for p in result.probabilities}
        if len(result.probabilities) != 8 or set(probs) != set(LETTERS) or result.choice not in LETTERS:
            raise ValueError("Incomplete eight-way distribution")
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in probs.values()) or abs(sum(probs.values())-1) > 1e-5:
            raise ValueError("Unnormalized distribution")
        if probs[result.choice] < max(probs.values())-1e-6:
            raise ValueError("Choice differs from modal class")
        if response.model != "Qwen/Qwen3.5-4B":
            raise ValueError("Unexpected model")
        outcomes = [int(s == task["letter"]) for s in LETTERS]
        brier = sum((probs[s] - y)**2 for s,y in zip(LETTERS, outcomes))
        for i,v in enumerate(outcomes):
            client.trajectories.log_reward(tid,name=f"decision.outcome.{i}",value=v,min_value=0,max_value=1,
                weight=0,extra_body={"reward_id":f"{tid}:outcome:{i}"})
        client.trajectories.log_reward(tid,name="brier",value=brier,min_value=0,max_value=2,weight=0,
            extra_body={"reward_id":tid+":brier"})
        record.update(valid=True,letter=task['letter'],prediction=result.choice,probabilities=probs,brier=brier,
            usage=result.usage.model_dump(mode="json") if result.usage else None,source_artifact=artifact.artifact_id,model=response.model)
        terminal="ENV_DONE"
    except Exception as e:
        record["error"]=type(e).__name__+": "+str(e)
    client.trajectories.log_reward(tid,name="accuracy",value=int(record.get("prediction")==task["letter"]),min_value=0,max_value=1,
        weight=1,explanation=json.dumps(record,allow_nan=False),extra_body={"reward_id":tid+":accuracy"})
    client.trajectories.complete(tid,termination_reason=terminal)
    return record


if __name__ == "__main__":
    path=Path(__file__).resolve().parent
    key=os.environ["GALAXY_CASE"]
    task=json.loads((path/"tasks.json").read_text())[key]
    record=run(Client(max_retries=0),task,(path/"images"/(key+".jpg")).read_bytes())
    print(json.dumps(record),flush=True)
    raise SystemExit(0 if record["valid"] else 1)
