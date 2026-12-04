"""Frozen Qwen supervised decision experiment on development photos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"runner"))
from screen import client, read, save, sha, dump, lock
from harness import LABELS, PROMPT
from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild, get_operation, start_push
STATE = HERE/"state"
DATA = ROOT/"galaxy-data"
MODEL="Qwen/Qwen3.5-4B"
PID="agt_09397ae92bf54263aa913cbfa260f615"
N=32
STAGES={"learn":{"train":1024,"validation":64}, "paired":{"validation":128,"screen":64},
        "fresh2048":{"train":2048,"validation":64}}
COMMON=dict(reasoning_effort="off",temperature=0.,max_output_tokens_per_turn=256,image_max_pixels=224*224,trajectory_timeout_seconds=300)
EVAL=dict(**COMMON,val_trajectories_per_task=1,val_max_concurrent_trajectories=16)
TRAIN=dict(**COMMON,algorithm="rlcd",num_steps=N,batch_size=32,group_size=1,min_trajectories_per_group=1,
           max_concurrent_trajectories=32,max_staleness=1,learning_rate=2e-5,lr_warmup_steps=3,
           lr_hold_steps=22,lr_min_ratio=.3,train_on_all_fail=True,train_on_all_pass=True,train_on_zero_advantage=True,
           train_on_error=False,train_on_timeout=False,train_on_truncation=False,shuffle_tasks=True,val_enabled=True,
           val_interval_steps=16,val_num_tasks=64,val_trajectories_per_task=1,val_temperature=0.,val_reasoning_effort="off",
           val_max_output_tokens_per_turn=256,val_max_concurrent_trajectories=16,val_trajectory_timeout_seconds=300,val_final_wait_timeout_seconds=900.)
DOCKER=b'FROM python:3.12-slim\nWORKDIR /app\nRUN pip install --no-cache-dir trajectory-sdk==0.11.5\nCOPY tasks.json harness.py decision_harness.py /app/\nCOPY images/ /app/images/\n'

def prepare(stage):
    audit=read(DATA/"audit.json")
    if audit["any_selected_pixel_sha256_also_in_published_test"] is not False:
        raise ValueError("Published test contamination")
    path=STATE/stage
    files={"Dockerfile":DOCKER,"harness.py":(ROOT/"runner/harness.py").read_bytes(),
           "decision_harness.py":(HERE/"decision_harness.py").read_bytes()}
    tasks={}
    seen=set()
    sets={}
    for group,n in STAGES[stage].items():
        manifest=(DATA/(group+".jsonl")).read_bytes()
        if sha(manifest)!=audit["manifests_sha256"][group]:
            raise ValueError("Source manifest changed")
        start=1024 if stage=="fresh2048" and group=="train" else 0
        rows=[json.loads(line) for line in manifest.splitlines()][start:start+n]
        if Counter(r["label"] for r in rows)!={label:n//8 for label in LABELS}: raise ValueError("Balance mismatch")
        for row in rows:
            key=row["id"]; image=row["image"]; blob=(DATA/image).read_bytes()
            if image!="images/"+key+".jpg" or sha(blob)!=row["sha256"] or key in tasks or sha(blob) in seen:
                raise ValueError("Image identity error")
            if LABELS.index(row["label"]) != "ABCDEFGH".index(row["letter"]): raise ValueError("Class map mismatch")
            seen.add(sha(blob));files[image]=blob
            tasks[key]={k:row[k] for k in ["id","letter","sha256"]}
            sets[key]=group
    files["tasks.json"]=json.dumps(tasks,sort_keys=True).encode()
    digest=sha(json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True).encode())
    if (path/"prepare.json").exists() and read(path/"prepare.json")["digest"]!=digest: raise ValueError("Frozen bundle changed")
    frozen=path/"bundle"
    for name,data in files.items():
        p=frozen/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():p.write_bytes(data)
        elif p.read_bytes()!=data:raise ValueError("Corrupt frozen bundle")
    save(path/"prepare.json",dict(digest=digest,groups=sets))
    return frozen,tasks,sets,digest

def upload(c,stage,*,preparer=prepare):
    path=STATE/stage
    with lock(path):
        root,tasks,sets,digest=preparer(stage)
        progress=path/"upload.json"; prior=read(progress) if progress.exists() else {}
        if prior.get("bench_id"): return prior
        spec=BenchmarkSpec(name="galaxy-Qwen4B-Brier-"+stage+"-"+digest[:8],benchmark_type="decision",
          description="Eight AstroSight classes on reserved development and training galaxies; the published test is excluded.",
          runtime=DockerfileBuild("Dockerfile"),tasks=[TaskSpec(name=k,split="train" if sets[k]=="train" else "test",
            run_command="python /app/decision_harness.py",env_resources={"cpus":.25,"memory_mb":256},env_vars={"GALAXY_CASE":k}) for k in tasks])
        if prior.get("operation_id"):op=get_operation(c,prior["operation_id"])
        else:
            op=start_push(c,spec,agent_id=PID,root=root,build_images=True,idempotency_key="galaxy-brier-"+digest)
            prior=dict(operation_id=op.id,digest=digest);save(progress,prior)
        out=op.result(timeout=1800);bid=out.status.bench_id
        if not c.specs.retrieve_readiness(bid).ready:raise RuntimeError("Runtime not ready")
        remote=list(c.specs.tasks.list(bid))
        if {x.label:x.split for x in remote}!={k:"train" if g=="train" else "test" for k,g in sets.items()} or len(remote)!=len(tasks):
            raise ValueError("Remote split differs")
        save(path/"remote.json",{x.task_id:x.label for x in remote})
        prior["bench_id"]=bid;save(progress,prior);return prior

def launch(c,tag):
    stage="learn" if tag=="train" else "paired"
    path=STATE/stage; upload_record=read(path/"upload.json");bench=upload_record["bench_id"]
    output=STATE/(tag+"-launch.json")
    if output.exists():
        old=read(output)
        if 'run_id' not in old: raise RuntimeError("Ambiguous prior launch; reconcile")
        return old
    settings=TRAIN if tag=="train" else EVAL
    if tag=="chosen":
        settings=dict(EVAL,trajectory_timeout_seconds=900,val_max_concurrent_trajectories=12)
    spec=dump(c.specs.retrieve(bench))
    if spec["agent_id"]!=PID or spec["benchmark_type"]!="decision":raise ValueError("Wrong task or project")
    opts=(c.rl if tag=="train" else c.evals).list_options(bench_id=bench,base_model_slug=MODEL)
    entry=next(m for m in opts.models if m.base_model_slug==MODEL)
    for k,v in settings.items():
        if k=="shuffle_tasks" and k not in entry.options:continue
        opt=entry.options[k]
        if k=="group_size" and v==1:continue # native supervised decisions use one sample
        if opt.choices and v not in opt.choices:raise ValueError(f"Unsupported {k}:{v}")
        if isinstance(v,(int,float)) and ((opt.min is not None and v<opt.min) or(opt.max is not None and v>opt.max)):raise ValueError(f"Invalid {k}:{v}")
    req=dict(bench_id=bench,base_model_slug=MODEL,display_name=f"galaxy-Qwen4B-RLCD-{tag}",options=settings)
    if tag!="train":req["task_split"]="test"
    if tag=="after":
        train=read(STATE/"train-launch.json")["run_id"]
        cps=list(c.rl.checkpoints.list(train))
        cp=next(x for x in cps if x.step_index==N)
        req["parent_checkpoint_id"]=cp.checkpoint_id
    elif tag=="chosen":
        selected=read(STATE/"extension/selected.json")
        if selected["selected"]=="step32":
            raise ValueError("Original checkpoint already evaluated; reuse its paired results")
        ext=selected["training_run_id"]
        matching=[x for x in c.rl.checkpoints.list(ext) if x.step_index==selected["local_step"] and x.checkpoint_id==selected["id"]]
        if len(matching)!=1:raise ValueError("Selected checkpoint not uniquely matched")
        req["parent_checkpoint_id"]=selected["id"]
    if tag=="train":
        proof=read(STATE/"base-first-audit.json")
        if proof["verified"]<1 or not proof["valid"]:raise ValueError("Need live verified decision labels before training")
    rec=dict(request=req,digest=upload_record["digest"])
    with lock(STATE):
        if output.exists():raise RuntimeError("Concurrent launch")
        save(output,rec)
        api=(c.rl.train if tag=="train" else c.evals.create)
        obj=api(**req,idempotency_key="galaxy-r1-"+tag+"-"+rec["digest"])
        rec["run_id"]=obj.training_run_id if tag=="train" else obj.eval_run_id
        save(output,rec)
    return rec

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("operation",choices=["prepare","upload","launch"]);p.add_argument("stage")
    a=p.parse_args()
    if a.operation=="prepare": print(prepare(a.stage)[-1])
    elif a.operation=="upload": print(upload(client(),a.stage))
    else: print(launch(client(),a.stage))
