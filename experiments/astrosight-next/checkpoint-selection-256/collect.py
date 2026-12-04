"""Validate native inference records, score both fixed checkpoints, and record their charges."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json,time
import numpy as np
import selection as s
from stats import paired

def capture(c,step,meta,key,task,expected):
    out=s.folder(step)
    cache=out/"verified"/(meta.trajectory_id+".json")
    if cache.exists():
        saved=s.read(cache)
        s.require(saved["id"]==key and saved["trajectory_id"]==meta.trajectory_id
                  and saved["sha256"]==task["sha256"] and saved["pixels_sha256"]==expected["pixels_sha256"],"Cached input mismatch")
        return saved
    detail=s.dump(c.trajectories.retrieve(meta.trajectory_id,include_reward_components=True))
    s.require(detail["task_id"]==meta.task_id and detail["termination_reason"]=="ENV_DONE","Incomplete model result")
    steps=[s.dump(x) for x in c.trajectories.steps.list(meta.trajectory_id,include_decisions=True)]
    graded=s.validation.scored(detail,task,meta.trajectory_id)
    logged=json.loads(next(x["explanation"] for x in detail["reward_components"] if x["name"]=="accuracy"))
    pred,aid=s.tr.verify_prediction("candidate",{**logged,"mode":"decision","choice":logged["prediction"]},detail,steps)
    s.require(pred==graded["prediction"] and logged["source_artifact"],"Returned choice or uploaded source missing")
    photo=(s.FULL/"frozen/bundle/images"/(key+".jpg")).read_bytes()
    captured=s.tr.capture_image(c,aid,photo,out/"captured"/(meta.trajectory_id+".bin"))
    s.require(captured["rgb_sha256"]==expected["pixels_sha256"],"Received pixel digest mismatch")
    s.save(out/"raw"/(meta.trajectory_id+".json"),{"detail":detail,"steps":steps})
    result={**graded,"id":key,"sha256":task["sha256"],"pixels_sha256":captured["rgb_sha256"],
            "usage":logged["usage"],"native_chosen_letter":pred,"uploaded_artifact_id":logged["source_artifact"],
            "received_artifact_id":aid,"received_file_sha256":captured["captured_sha256"]}
    s.save(cache,result)
    return result


def logged_decision(c,step,meta,key,task,expected):
    """A scorer connection can fail after the hosted model has saved its complete answer."""
    out=s.folder(step); tid=meta.trajectory_id
    if meta.termination_reason!="ERROR":
        return None
    path=out/"technical"/(tid+".json")
    if path.exists():
        raw=s.read(path); detail,steps=raw["detail"],raw["steps"]
    else:
        detail=s.dump(c.trajectories.retrieve(tid,include_reward_components=True))
        steps=[s.dump(x) for x in c.trajectories.steps.list(tid,include_decisions=True)]
        s.save(path,{"detail":detail,"steps":steps})
    if not (detail["status"]=="completed" and detail["termination_reason"]==meta.termination_reason
            and "Connection error" in str(detail.get("error")) and detail["num_steps"]==1
            and len(steps)==1 and not steps[0].get("has_error") and steps[0].get("decision")):
        return None
    s.require(detail["task_id"]==meta.task_id and detail["trajectory_id"]==tid,"Failed task identity changed")
    decision=steps[0]["decision"]; messages=steps[0]["messages"]
    s.require([m["role"] for m in messages]==["system","user","assistant"] and
              not messages[0].get("content") and all(m.get("tool_calls") in (None,"","[]",[]) for m in messages),
              "Unexpected messages on failed scorer")
    parts=messages[1]["content"]
    s.require(len(parts)==2 and parts[1]=={"type":"text","text":s.tr.PROMPT}
              and parts[0].get("type")=="image" and parts[0].get("artifact_id"),"Incorrect prompt or image")
    s.require(decision["has_request_order"] and decision["name"]=="morphology" and
              decision["instructions"]=="Select the letter corresponding to the galaxy morphology."
              and [r["value"] for r in decision["choices"]]==list("ABCDEFGH"),"Unexpected decision or order")
    probs={r["value"]:r["probability"] for r in decision["choices"]};pred=decision["selected_choice"]
    s.tr.check_distribution(probs,pred)
    s.require(messages[-1]["content"]==pred,"Decision/assistant letter differs")
    usage={k:messages[-1][k] for k in ("prompt_tokens","completion_tokens")}
    s.require(all(type(v)==int and v>=0 for v in usage.values()),"No original usage")
    photo=(s.FULL/"frozen/bundle/images"/(key+".jpg")).read_bytes()
    aid=parts[0]["artifact_id"]
    cap=s.tr.capture_image(c,aid,photo,out/"captured"/(tid+".bin"))
    s.require(cap["rgb_sha256"]==expected["pixels_sha256"],"Failed scorer input differs")
    label=task["letter"]
    row={"id":key,"letter":label,"prediction":pred,"probs":probs,"brier":sum((p-(k==label))**2 for k,p in probs.items()),
         "trajectory_id":tid,"sha256":task["sha256"],"pixels_sha256":cap["rgb_sha256"],"usage":usage,
         "native_chosen_letter":pred,"received_artifact_id":aid,"received_file_sha256":cap["captured_sha256"],
         "score_source":"original_complete_native_decision_after_scorer_connection_error"}
    s.save(out/"verified"/(tid+".json"),row)
    return row


def fetch(c,step,mapping,tasks,expected):
    out=s.folder(step); launch=s.read(out/"launch.json");rid=launch["run_id"]
    run=s.dump(c.evals.runs.retrieve(rid));s.tr.validate_run(run,launch["request"],s.N)
    metas=list(c.trajectories.list(eval_run_id=rid,limit=100))
    s.require(len({m.task_id for m in metas})==len(metas) and all(m.task_id in mapping for m in metas),"Unmatched or duplicate trajectory")
    completed=[m for m in metas if m.termination_reason=="ENV_DONE"]
    technical={m.trajectory_id:m.termination_reason for m in metas if m.termination_reason not in (None,"ENV_DONE")}
    def one(m):
        key=mapping[m.task_id]
        return capture(c,step,m,key,tasks[key],expected[key])
    with ThreadPoolExecutor(max_workers=8) as pool: rows={r["id"]:r for r in pool.map(one,completed)}
    recovered={}
    for meta in metas:
        if meta.trajectory_id not in technical:
            continue
        key=mapping[meta.task_id]
        cache=out/"verified"/(meta.trajectory_id+".json")
        row=s.read(cache) if cache.exists() else logged_decision(c,step,meta,key,tasks[key],expected[key])
        if row is not None:
            s.require(row["id"]==key and key not in rows and row["trajectory_id"]==meta.trajectory_id,"Duplicate recovered answer")
            rows[key]=row;recovered[key]=meta.trajectory_id
    cost=0.
    for r in rows.values():
        u=r["usage"]
        cost+=(s.tr.RATES['candidate'][0]*u["prompt_tokens"]+s.tr.RATES['candidate'][1]*u["completion_tokens"])/1e6
    st={"as_of_utc":s.now(),"run_id":rid,"status":run["status"],"n":len(rows),"technical":technical,"recovered_original":recovered,"token_cost_usd":cost}
    s.save(out/"progress.json",st)
    if run["status"] in s.tr.TERMINAL:
        s.save(out/"results.json",rows)
        proof={"run_id":rid,"parent_checkpoint_id":launch["request"]["parent_checkpoint_id"],"status":run["status"],
               "sha256":s.sha((out/"results.json").read_bytes()),"count":len(rows),"expected":s.N,
               "missing_ids":sorted(tasks.keys()-rows.keys()),"technical":technical,"recovered_original":recovered,"native_benchmark":s.BENCH,
               "paired_reference_sha256":s.sha((s.FULL/"state/to8000/checkpoint-score-122.json").read_bytes())}
        s.save(out/"receipt.json",proof)
    return st


def results(tasks,prior):
    rows={"250":prior["records"]}
    for step in s.STEPS:
        out=s.folder(step);receipt=s.read(out/"receipt.json")
        current=s.read(out/"results.json")
        s.require(receipt["sha256"]==s.sha((out/"results.json").read_bytes()) and len(current)==receipt["count"],"Stored result digest mismatch")
        rows[str(step+250)]=current
    report={"sample":"Original 256-image checkpoint-selection panel. Multiple looks; descriptive validation only.",
            "metric":"Exact native selected A–H class, using the same modal/tie checks as the original validation.",
            "brier_note":"Summed Brier is the sum over eight classes, range 0–2, lower is better. Half Brier divides by two, matching the historic monitoring file.",
            "scores":{},"paired":{},"as_of_utc":s.now()}
    for name,model in rows.items():
        ids=sorted(model)
        n=len(ids)
        correct=sum(model[k]["prediction"]==tasks[k]["letter"] for k in ids)
        loss=sum(model[k]["brier"] for k in ids)/n if n else None
        report["scores"][name]={"n":n,"expected":s.N,"correct":correct,"accuracy_observed":correct/n if n else None,
                                 "full_accuracy_bounds":[correct/s.N,(correct+s.N-n)/s.N],"offline_recovered_original_answers":sum("score_source" in r for r in model.values()),"summed_brier":loss,
                                 "half_brier":loss/2 if n else None,"per_class":{}}
        for label in "ABCDEFGH":
            xs=[k for k in ids if tasks[k]["letter"]==label]
            report["scores"][name]["per_class"][label]={"n":len(xs),"correct":sum(model[k]["prediction"]==label for k in xs)}
    for first,second in (("313","250"),("417","250"),("417","313")):
        ids=sorted(rows[first].keys()&rows[second].keys())
        if not ids: continue
        flags=lambda model:[rows[model][k]["prediction"]==tasks[k]["letter"] for k in ids]
        detail=paired(flags(first),flags(second))
        delta=np.array([rows[first][k]["brier"]-rows[second][k]["brier"] for k in ids])
        gen=np.random.default_rng(20261203)
        draws=np.concatenate([delta[gen.integers(len(ids),size=(500,len(ids)))].mean(axis=1) for _ in range(40)])
        detail.update(n=len(ids),summed_brier_new_minus_reference=float(delta.mean()),
                      summed_brier_delta_95=np.quantile(draws,[.025,.975]).tolist())
        report["paired"][first+"_vs_"+second]=detail
    s.save(s.HERE/"scores.json",report)
    return report


def monitor():
    tasks,mapping,prior,_,expected=s.local();c=s.client()
    while True:
        try:
            progress={}
            for step in s.STEPS:
                out=s.folder(step)
                progress[str(step+250)]=s.read(out/"progress.json") if (out/"receipt.json").exists() else fetch(c,step,mapping,tasks,expected)
            costs={r["run_id"]:r["cents"]/100 for r in s.dump(c.billing.list_run_costs(limit=50,sort="launch_at",order="desc"))["items"]}
            rates=s.read(s.ROOT/"eval-320/cost-audit/summary.json")["same_320"]["candidate"]["total_usd"]/320
            bill={k:{"current_platform_posted_usd":costs.get(a["run_id"]), "model_token_cost_usd":a["token_cost_usd"],
                     "conservative_estimated_or_posted_usd":max(costs.get(a["run_id"],0),a["n"]*rates,a["token_cost_usd"])}
                  for k,a in progress.items()}
            s.save(s.HERE/"billing.json",{"as_of_utc":s.now(),"models":bill})
            print(s.now(),{k:(a["status"],a["n"],len(a["technical"])) for k,a in progress.items()},flush=True)
            if all(a["status"] in s.tr.TERMINAL for a in progress.values()):
                report=results(tasks,prior)
                print("Scored", {k:r["correct"] for k,r in report["scores"].items()},flush=True)
                return
            if sum(v['conservative_estimated_or_posted_usd'] for v in bill.values())>1.90:
                for a in progress.values():
                    if a['status'] not in s.tr.TERMINAL: c.evals.runs.cancel(a['run_id'])
                raise ValueError("Requested cancellation before $2 evaluation allowance")
        except (KeyError,ValueError): raise
        except Exception as exc:
            if getattr(exc,"status_code",None) in (400,401,403,422):raise
            print(s.now(), "Network read interruption",type(exc).__name__,flush=True)
        time.sleep(25)


if __name__=="__main__":
    with s.lock(s.HERE/"collector-lock"):monitor()
