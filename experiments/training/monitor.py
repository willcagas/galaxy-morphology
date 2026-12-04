"""Monitor only the frozen Qwen pilot; stop on runtime errors, budget or clear regression."""
from experiment import *
import time, math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone

def groups(c,rid,step,mode):
    rows=[];cursor=None
    while True:
        params=dict(mode=mode,limit=100)
        if cursor:params["cursor"]=cursor
        try:r=c.get(f"/api/v1/train/{rid}/steps/{step}/groups",cast_to=object,options={"params":params})
        except Exception as e:
            if getattr(e,"status_code",None)==404:return []
            raise
        if r["training_run_id"]!=rid or r["step"]!=step:raise ValueError("Step group mismatch")
        rows.extend(r["items"])
        if not r.get("has_more"):return rows
        following=r.get("next_cursor")
        if not following or following==cursor:raise ValueError("Invalid group pagination")
        cursor=following

def run(c, *, out=STATE, data="learn", cap=8.):
    launch=read(out/"train-launch.json");rid=launch["run_id"]
    desired=launch["request"]["options"]; total=desired["num_steps"]; mid=desired["val_interval_steps"]
    prev=None;evals={};used={};errors=0
    mapping=read(STATE/data/"remote.json")
    tasks=read(STATE/data/"bundle/tasks.json")
    split=read(STATE/data/"prepare.json")["groups"]
    while True:
        try:
            p=dump(c.rl.runs.progress(rid));resolved=dump(c.rl.runs.retrieve(rid))
            assert resolved["base_model_slug"]==MODEL and resolved["bench_id"]==launch["request"]["bench_id"] and resolved["parent_checkpoint_id"]==launch["request"].get("parent_checkpoint_id")
            assert all(resolved["options"].get(k)==v for k,v in desired.items()),"Run settings changed"
            completed=p["completed_steps"]; status=p["status"]; running=status in ("running","pending","queued","starting")
            metrics=[dump(m) for m in c.rl.runs.list_step_metrics(rid)]
            ckpts=[dump(k) for k in c.rl.checkpoints.list(rid)]
            bills=dump(c.billing.list_run_costs(limit=50,sort="launch_at",order="desc"))["items"]
            posted=next((b["cents"]/100 for b in bills if b["run_id"]==rid),None)
            for i in range(1,completed+1):
                if i in used:continue
                got=[g for g in groups(c,rid,i,"training") if g.get("in_training_batch")]
                if len(got)==32:
                    assert all(split[mapping[g["task_id"]]]=="train" and g["termination_reason"]=="ENV_DONE" for g in got)
                    used[i]=[mapping[g["task_id"]] for g in got]
            for i in [0,mid,total]:
                if i>completed or (i in evals and evals[i]["n"]==64):continue
                gs=[g for g in groups(c,rid,i,"eval") if g["termination_reason"]=="ENV_DONE"]
                for g in gs:
                    assert split[mapping[g["task_id"]]]=="validation"
                if gs:evals[i]=dict(n=len(gs),correct=sum(g["reward"]==1 for g in gs))
            token_counts=[m["trainer_tokens_per_second"]*m["training_seconds"] for m in metrics if m.get("trainer_tokens_per_second") and m.get("training_seconds")]
            unit=max((sum(token_counts)/len(token_counts)/32 if token_counts else 0),540)
            remaining=(total-completed)*32*1.2864*unit/1e6
            incurred=sum(token_counts)*1.2864/1e6
            forecast=max(posted or 0,incurred)+remaining*1.3+.9
            ids=[k for group in used.values() for k in group]
            recent=[m for m in metrics if m.get("brier_loss") is not None]
            state=dict(at=datetime.now(timezone.utc).isoformat(),run_id=rid,progress=p,training_brier_at_latest_step=max(recent,key=lambda x:x["step"])["brier_loss"] if recent else None,estimated_model_train_usd=incurred,posted_usd=posted,
                conservative_projected_total_usd=forecast,validation=evals,trained_slots=len(ids),distinct_consumed=len(set(ids)),by_class=dict(Counter(tasks[k]["letter"] for k in ids)),checkpoints=ckpts)
            save(out/"monitor.json",state);save(out/"consumed.json",used);save(out/"training-metrics.json",metrics)
            if (status,completed,tuple((i,b["n"]) for i,b in evals.items()))!=prev:
                print({k:v for k,v in state.items() if k not in ("checkpoints","by_class")},flush=True)
                prev=(status,completed,tuple((i,b["n"]) for i,b in evals.items()))
            reason=None
            if forecast>cap or (posted is not None and posted>cap-.5):reason="Projected/posted training spend"
            if evals.get(mid,{}).get("n")==64 and evals.get(0,{}).get("n")==64 and evals[mid]["correct"]<=evals[0]["correct"]-10:reason="Ten or more net independent validation regressions"
            if out != STATE and (out/f"validation-{mid}.json").exists():
                before=read(STATE/"validation-32.json")["metrics"]
                fixed=out/f"validation-{mid}-complete.json"
                now=read(fixed if fixed.exists() else out/f"validation-{mid}.json")["metrics"]
                if now["n"]==64 and now["correct"]<=before["correct"]-10:
                    reason="Ten or more net independent validation regressions"
                if now["n"]==64 and now["correct"]<=before["correct"]-6 and now["brier"]>=before["brier"]+.05:
                    reason="Independent validation accuracy and Brier both regressed substantially"
            if reason and running:
                save(out/"cancel.json",dict(reason=reason,run_id=rid,step=completed));c.rl.runs.cancel(rid)
            if not running and status not in ("cancelling","canceling"):return
            errors=0
        except Exception as e:
            errors+=1; print("Monitoring retry",errors,type(e).__name__,str(e)[:220],flush=True)
            if errors>=5:raise
        time.sleep(20)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--extension",action="store_true");a=p.parse_args()
    if a.extension:run(client(),out=STATE/"extension",data="fresh2048",cap=5.)
    else:run(client())
