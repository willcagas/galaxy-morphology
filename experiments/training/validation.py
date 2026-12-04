"""Collect immutable native validation rows with their eight probabilities and Brier."""
import time
from monitor import *

def collect(c, *, out=STATE, data="learn", rounds=(0,16,32)):
    rid=read(out/"train-launch.json")["run_id"]
    mapping=read(STATE/data/"remote.json");tasks=read(STATE/data/"bundle/tasks.json")
    groups_by_key=read(STATE/data/"prepare.json")["groups"]
    for step in rounds:
        while True:
            all_rows=groups(c,rid,step,"eval")
            rows=[r for r in all_rows if r["termination_reason"]=="ENV_DONE"]
            if len(rows)==64 or (len(all_rows)==64 and all(r["termination_reason"] not in (None,"NONE") for r in all_rows)):break
            status=dump(c.rl.runs.progress(rid))
            if status["status"] in ("cancelled","error","failed"):return
            if status["status"] in ("completed","succeeded") and len(rows)<64:
                print("Incomplete native validation",step,len(rows),flush=True);break
            time.sleep(20)
        records={}
        def info(r):
            k=mapping[r["task_id"]];task=tasks[k]
            assert groups_by_key[k]=="validation"
            data=dump(c.trajectories.retrieve(r["trajectory_id"],include_reward_components=True))
            rew={w["name"]:w for w in data["reward_components"]}
            logged=json.loads(rew["accuracy"]["explanation"])
            assert logged["valid"] and logged["id"]==k and logged["letter"]==task["letter"] and logged["image_sha256"]==task["sha256"]
            probs=logged["probabilities"];actual=task["letter"];pred=logged["prediction"]
            assert all(abs(rew["decision.outcome."+str(i)]["value"]-(a==actual))<1e-9 for i,a in enumerate("ABCDEFGH"))
            brier=sum((probs[i]-(i==actual))**2 for i in "ABCDEFGH")
            assert abs(brier-logged["brier"])<1e-6 and probs[pred]>=max(probs.values())-1e-6
            return k,dict(letter=actual,prediction=pred,brier=brier,probs=probs)
        with ThreadPoolExecutor(max_workers=6) as pool:
            records=dict(pool.map(info,rows))
        if len(records)!=len(rows): raise ValueError("Duplicate validation target")
        got=dict(n=len(records),correct=sum(r["letter"]==r["prediction"] for r in records.values()),
                 brier=sum(r["brier"] for r in records.values())/len(records)) if records else {"n":0}
        save(out/f"validation-{step}.json",{"metrics":got,"records":records});print(step,got,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--extension",action="store_true");p.add_argument("--step",type=int,choices=[0,32,64]);a=p.parse_args()
    if a.extension:collect(client(),out=STATE/"extension",data="fresh2048",rounds=(a.step,) if a.step is not None else (0,32,64))
    else:collect(client())
