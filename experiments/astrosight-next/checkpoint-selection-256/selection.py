"""Two inference-only evaluations on the original 256 validation tasks."""
from pathlib import Path
import argparse, json, sys
from datetime import datetime, timezone
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FULL = ROOT/"training/astrosight-full"
RUN = HERE.parent/"training/to20000"
sys.path.insert(0,str(FULL))
import checkpoint_score as validation
sys.path.insert(0,str(ROOT/"official-check"))
import final_run as tr
from screen import client, read, save, dump, lock, sha

STEPS = (63,167)
SOURCE = "trn_4cb92dbeb42d45a1afb49508d582675d"
BENCH = "bm_b60c03744ff8405ca68275c019e5b3ae"
SELECTION = "test"
N=256
require=tr.require
def now(): return datetime.now(timezone.utc).isoformat()
def folder(step): return HERE/f"global-{250+step}"


def local():
    tasks = validation.inputs()
    audit = read(FULL/"frozen/audit.json")
    upload = read(FULL/"state/upload.json")
    priordir = FULL/"state/to8000"
    prior = read(priordir/"checkpoint-score-122.json")
    original = read(priordir/"train-launch.json")
    base_opts = original["request"]["options"]
    mapping = read(FULL/"state/remote.json")
    fingerprint = sha(json.dumps(mapping,sort_keys=True,separators=(",",":")).encode())
    manifest_rows = (json.loads(line) for line in (validation.OFFICIAL/"inputs.jsonl").read_text().splitlines())
    expected = {r["id"]:r for r in manifest_rows}
    require(original["request"]["bench_id"] == upload["bench_id"] == BENCH and upload["project"]==tr.PID and len(mapping)==44608 and fingerprint==upload["remote_mapping_sha256"],"Original benchmark mismatch")
    require(prior["run_id"]==original["run_id"] and prior["step"]==122 and prior["metrics"]["complete"] and prior["records"].keys()==tasks.keys() and sum(row["prediction"]==tasks[k]["letter"] for k,row in prior["records"].items())==173,"Global-250 reference mismatch")
    require(sha((validation.OFFICIAL/"inputs.jsonl").read_bytes())==audit["monitor_inputs_sha256"] and sha((validation.OFFICIAL/"sealed/answers.jsonl").read_bytes())==audit["monitor_targets_sha256"],"Official monitoring key or manifest changed")
    for k,task in tasks.items():
        path=FULL/"frozen/bundle/images"/(k+".jpg")
        require(sha(path.read_bytes())==task["sha256"]==expected[k]["sha256"],"Frozen image changed")
        with Image.open(path) as im:
            require(sha(im.convert("RGB").tobytes())==expected[k]["pixels_sha256"] and im.size==(224,224),"Validation pixels changed")
    opts = {k:base_opts["val_"+k] for k in ("temperature","reasoning_effort","top_k","top_p","max_turns_per_trajectory","max_output_tokens_per_turn","max_output_tokens_per_trajectory","trajectory_timeout_seconds")}
    opts.update(image_max_pixels=base_opts["image_max_pixels"],val_trajectories_per_task=1,val_max_concurrent_trajectories=8)
    require(opts["reasoning_effort"]=="off" and opts["temperature"]==0 and opts["image_max_pixels"]==224**2,"Validation model options changed")
    return tasks, {tid:k for tid,k in mapping.items() if k in tasks}, prior, opts, expected


def launch(c, opts, mapping):
    spec=dump(c.specs.retrieve(BENCH))
    require(spec["agent_id"]==tr.PID and spec["benchmark_type"]=="decision","Wrong platform benchmark")
    remote={row.task_id:row.label for row in c.specs.tasks.list(BENCH,split="test",limit=100)}
    require(remote==mapping and len(remote)==256,"Wrong live test partition")
    existing=[dump(x) for x in c.evals.runs.list(BENCH,base_model_slug=tr.QWEN)]
    for step in STEPS:
        out=folder(step); ck=read(RUN/f"checkpoint-{step}.json")
        live=dump(c.rl.checkpoints.retrieve(SOURCE,step))
        require(all(live[k]==ck[k] for k in ("training_run_id","base_model_slug","step_index","checkpoint_id","is_deployable")) and (ck['training_run_id'],ck['step_index'],ck['base_model_slug'],ck['is_deployable'])==(SOURCE,step,tr.QWEN,True),"Unexpected checkpoint")
        name = f"AstroSight native validation 256 global {250+step}"
        req=dict(base_model_slug=tr.QWEN,bench_id=BENCH,parent_checkpoint_id=ck["checkpoint_id"],display_name=name,options=opts,task_split=SELECTION)
        key=f"galaxy-original-validation-{ck['checkpoint_id']}-{BENCH}"
        receipt=out/"launch.json"
        saved=read(receipt) if receipt.exists() else {"request":req,"idempotency_key":key,"scope":"256 repeated validation images, inference only"}
        require(saved['request']==req and saved['idempotency_key']==key,"Intent changed")
        same=[x for x in existing if x.get('parent_checkpoint_id')==ck['checkpoint_id'] or x['display_name']==name]
        require(len(same)<=1,"Ambiguous duplicate eval; no launch")
        if saved.get('run_id'): rid=saved['run_id']
        elif same: rid=same[0]['eval_run_id']
        else:
            save(receipt,saved)
            rid=c.evals.create(**req,idempotency_key=key).eval_run_id
        save(receipt,{**saved,"run_id":rid})
        tr.validate_run(dump(c.evals.runs.retrieve(rid)),req,N)
        print(now(),250+step,rid,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    tasks,mapping,prior,opts,_=local()
    if args.launch:
        with lock(HERE/"submission-lock"):launch(client(),opts,mapping)
    else:print("Verified original validation on 256 photos, 173 correct, native grading")
