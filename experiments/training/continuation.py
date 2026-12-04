"""Prepare the optional fresh 2,048-image block. A submission requires a new explicit launch."""
import argparse
from experiment import *

EXT = STATE/"extension"
OPTIONS = dict(TRAIN,num_steps=64,lr_warmup_steps=3,lr_hold_steps=50,lr_min_ratio=.3,
               load_weights_only=True,load_dataset=False,load_optimizer=False,load_scheduler=False,
               val_interval_steps=32)

def plan():
    _,tasks,sets,digest=prepare("fresh2048")
    orig=read(STATE/"learn/prepare.json")["groups"]
    ext={k for k,g in sets.items() if g=="train"};old={k for k,g in orig.items() if g=="train"}
    assert not (ext & old) and len(ext)==2048 and len(old)==1024
    assert Counter(tasks[k]["letter"] for k in ext)==dict.fromkeys("ABCDEFGH",256)
    plan=dict(digest=digest,options=OPTIONS,old_training_overlap=len(ext & old),unique_available=len(ext),optimizer_slots=64*32,
              review_steps=[0,32,64],allowance_usd=5,
              purpose="Additional training on the next 2,048 untouched training images, same supervised decision format; step-32 pilot weights only; no published test.")
    save(EXT/"plan.json",plan);return plan

def submit(c):
    proposal=plan()
    assert read(STATE/"monitor.json")["progress"]["completed_steps"]==32 and read(STATE/"validation-32.json")["metrics"]["n"]==64
    rule=read(EXT/"selection.json")
    assert rule["comparison"]==["step32","extension32","extension64"] and rule["use_only"]=="fixed64_native_validation"
    parent=read(STATE/"after-launch.json")["request"]["parent_checkpoint_id"]
    parent_run=read(STATE/"train-launch.json")["run_id"]
    assert any(x.step_index==32 and x.checkpoint_id==parent for x in c.rl.checkpoints.list(parent_run))
    up=upload(c,"fresh2048")
    req=dict(bench_id=up["bench_id"],base_model_slug=MODEL,parent_checkpoint_id=parent,
             display_name="galaxy-Qwen4B-RLCD-fresh2048",options=OPTIONS)
    options=c.rl.list_options(bench_id=up["bench_id"],base_model_slug=MODEL)
    opts=next(m.options for m in options.models if m.base_model_slug==MODEL)
    for k,v in OPTIONS.items():
        if k in ("shuffle_tasks","load_weights_only","load_dataset","load_optimizer","load_scheduler") and k not in opts:continue  # SDK resume flags; verify resolved values on the run
        o=opts[k]
        if o.choices and v not in o.choices: raise ValueError(f"Unsupported {k}")
        if k!="group_size" and type(v) in (float,int) and ((o.min is not None and v<o.min) or(o.max is not None and v>o.max)):raise ValueError(f"Invalid {k}:{v}")
    dest=EXT/"train-launch.json"
    with lock(EXT):
        if dest.exists():
            old=read(dest)
            if old["request"]!=req or not old.get("run_id"):raise ValueError("Ambiguous or different extension")
            return old
        rec=dict(request=req,digest=proposal["digest"]);save(dest,rec)
        obj=c.rl.train(**req,idempotency_key="galaxy-used32-fresh64-"+proposal["digest"])
        rec["run_id"]=obj.training_run_id;save(dest,rec);return rec

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["plan","launch"]);p.add_argument("--go",action="store_true");a=p.parse_args()
    if a.action=="plan":print(plan())
    elif a.go:print(submit(client()))
    else:p.error("A separate explicit --go is required for additional training.")
