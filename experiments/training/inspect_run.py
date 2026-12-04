"""Read verified decisions and measure predeclared paired accuracy and Brier."""
from experiment import *
from screen import capture_image
import math
import time
from concurrent.futures import ThreadPoolExecutor

LETTERS="ABCDEFGH"

def rows(c,tag,first=False):
    rec=read(STATE/(tag+"-launch.json"));rid=rec["run_id"]
    resolved=dump(c.evals.runs.retrieve(rid));save(STATE/(tag+"-resolved.json"),resolved)
    req=rec["request"]
    assert resolved["agent_id"]==PID and resolved["bench_id"]==req["bench_id"] and resolved["base_model_slug"]==MODEL and resolved["parent_checkpoint_id"]==req.get("parent_checkpoint_id")
    for k,v in req["options"].items():assert resolved["options"][k]==v,(k,v,resolved["options"].get(k))
    assert all(req["options"][k]==EVAL[k] for k in ("temperature","reasoning_effort","max_output_tokens_per_turn","image_max_pixels","val_trajectories_per_task"))
    if not first and resolved["status"] not in ["succeeded","completed","failed","error"]:return dict(status=resolved["status"])
    metas=list(c.trajectories.list(eval_run_id=rid,limit=200));mappings=read(STATE/"paired"/"remote.json")
    failed = [m for m in metas if m.termination_reason not in (None, "ENV_DONE")]
    if failed:
        name="repair_"+tag
        record_path=STATE/name/"launch.json"
        if not record_path.exists():return dict(status="waiting")
        repair=read(record_path)
        if not repair.get("run_id"):return dict(status="waiting")
        remote=dump(c.evals.runs.retrieve(repair["run_id"]))
        assert remote["bench_id"]==repair["request"]["bench_id"] and remote["parent_checkpoint_id"]==req.get("parent_checkpoint_id") and remote["base_model_slug"]==MODEL
        assert all(remote["options"].get(k)==v for k,v in repair["request"]["options"].items())
        if remote["status"] not in ("completed","succeeded"):return dict(status=remote["status"])
        failed_ids={mappings[m.task_id] for m in failed}
        extra=list(c.trajectories.list(eval_run_id=repair["run_id"],limit=200))
        second=read(STATE/name/"remote.json")
        assert failed_ids==set(repair["failed_ids"])==set(second.values())
        if len(extra)!=len(failed_ids) or set(m.task_id for m in extra)!=set(second) or any(m.termination_reason!="ENV_DONE" for m in extra):
            raise RuntimeError("Technical recovery incomplete; no aggregate result")
        mappings={k:v for k,v in mappings.items() if v not in failed_ids}
        mappings.update(second)
        metas=[m for m in metas if m.termination_reason=="ENV_DONE"]+extra
        save(STATE/(tag+"-recovery-audit.json"),dict(original_run=rid,original_complete=len(metas)-len(extra),recovered=len(extra),replacement_run=repair["run_id"],failed_ids=sorted(failed_ids)))
    metas=[m for m in metas if m.termination_reason=="ENV_DONE"]
    if first:
        if not metas:return dict(status="waiting")
        metas=metas[:3]
    elif len(metas)!=len(mappings) or {m.task_id for m in metas}!=set(mappings):
        raise RuntimeError("Missing or duplicate evaluation results")
    tasks=read(STATE/"paired/bundle/tasks.json");groups=read(STATE/"paired/prepare.json")["groups"]
    def one(m):
        tid=m.trajectory_id;key=mappings[m.task_id];task=tasks[key]
        out=STATE/"records"/tag/(tid+".json")
        if out.exists():return read(out)
        d=dump(c.trajectories.retrieve(tid,include_reward_components=True))
        steps=[dump(s) for s in c.trajectories.steps.list(tid,include_decisions=True)]
        modes={r["name"]:r for r in d["reward_components"]}
        letter=task["letter"];target=[int(i==letter) for i in LETTERS]
        if [modes["decision.outcome."+str(i)]["value"] for i in range(8)]!=target:raise ValueError("Wrong ordered labels submitted")
        reported=json.loads(modes["accuracy"]["explanation"]);s=steps[0]
        assert len(steps)==1 and not s["has_error"] and reported["valid"] and reported["id"]==key and reported["letter"]==letter
        msg=[x for x in s["messages"] if x["role"]=="user"][0]["content"]
        assert len(msg)==2 and msg[1]==dict(type="text",text=PROMPT) and msg[0]["type"]=="image"
        assert reported["image_sha256"]==task["sha256"]
        dec=s["decision"];assert dec["has_request_order"] and [p["value"] for p in dec["choices"]]==list(LETTERS)
        assert dec["selected_choice"]==reported["prediction"]
        probs={p["value"]:p["probability"] for p in dec["choices"]}
        assert all(abs(probs[i]-reported["probabilities"][i])<1e-6 for i in LETTERS)
        assert probs[dec["selected_choice"]]>=max(probs.values())-1e-6
        brier=sum((probs[i]-t)**2 for i,t in zip(LETTERS,target)); assert abs(brier-reported["brier"])<1e-5
        pc=STATE/"capture"/tag;pc.mkdir(parents=True,exist_ok=True)
        cap=capture_image(c,msg[0]["artifact_id"],(STATE/"paired/bundle/images"/(key+".jpg")).read_bytes(),pc/(key+".bin"))
        record=dict(**reported,group=groups[key],verified_pixels=cap["exact_pixels"],tid=tid)
        save(out,record)
        return record
    with ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(one,metas))
    if first:
        result=dict(verified=len(records),valid=True,rows=records);save(STATE/"base-first-audit.json",result)
        return dict(verified=len(records),usage=records[0]["usage"])
    save(STATE/(tag+"-results.json"),sorted(records,key=lambda r:r["id"]))
    summary={}
    for group in ["screen","validation"]:
        batch=[r for r in records if r["group"]==group]
        summary[group]=dict(n=len(batch),correct=sum(r["prediction"]==r["letter"] for r in batch),
            mean_brier=sum(r["brier"] for r in batch)/len(batch))
    save(STATE/(tag+"-metrics.json"),summary);return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=["base","after","chosen"]);p.add_argument("--first",action="store_true");a=p.parse_args();c=client()
    while True:
        res=rows(c,a.tag,a.first)
        if "status" not in res: print(res,flush=True);break
        if res["status"] not in ("waiting","pending","running","queued"):raise RuntimeError(res)
        time.sleep(12)
