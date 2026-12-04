"""Verify an actual optimizer batch's eight-way supervision and recompute its Brier loss."""
import argparse
from monitor import *
from screen import capture_image

def audit(c,step,extension=False):
    out=STATE/"extension" if extension else STATE
    source=STATE/("fresh2048" if extension else "learn")
    rid=read(out/"train-launch.json")["run_id"]
    group=[g for g in groups(c,rid,step,"training") if g.get("in_training_batch")]
    assert len(group)==32 and len(set(g["trajectory_id"] for g in group))==32
    lookup=read(source/"remote.json");tasks=read(source/"bundle/tasks.json")
    out_path=out
    def sample(pair):
        i,g=pair;key=lookup[g["task_id"]];task=tasks[key];tid=g["trajectory_id"]
        rec=dump(c.trajectories.retrieve(tid,include_reward_components=True))
        a={w["name"]:w for w in rec["reward_components"]};out=json.loads(a["accuracy"]["explanation"])
        target=[int(t==task["letter"]) for t in "ABCDEFGH"]
        assert sum(target)==1 and [a[f"decision.outcome.{j}"]["value"] for j in range(8)]==target
        assert out["valid"] and out["id"]==key and out["letter"]==task["letter"] and out["image_sha256"]==task["sha256"]
        rq=[dump(s) for s in c.trajectories.steps.list(tid,include_decisions=True)]
        assert len(rq)==1 and rq[0]["decision"]["has_request_order"]
        dec=rq[0]["decision"];assert [o["value"] for o in dec["choices"]]==list("ABCDEFGH")
        assert dec["selected_choice"]==out["prediction"]
        b=sum((o["probability"]-target[j])**2 for j,o in enumerate(dec["choices"]))
        assert abs(b-out["brier"])<1e-6
        user=[m for m in rq[0]["messages"] if m["role"]=="user"][0]["content"]
        assert len(user)==2 and user[0]["type"]=="image" and user[1]=={"type":"text","text":PROMPT}
        if i<2:capture_image(c,user[0]["artifact_id"],(source/"bundle/images"/(key+".jpg")).read_bytes(),out_path/"train-capture"/f"{tid}.bin")
        return dict(id=key,tid=tid,brier=b,correct=int(dec['selected_choice']==task['letter']))
    with ThreadPoolExecutor(max_workers=5) as pool:rows=list(pool.map(sample,enumerate(group)))
    loss=next(m.brier_loss for m in c.rl.runs.list_step_metrics(rid) if m.step==step)
    avg=sum(r["brier"] for r in rows)/len(rows)
    s=dict(step=step,n=len(rows),correct=sum(x["correct"] for x in rows),brier_sum_classes=avg,logged_optimizer_brier=loss,
           observed_ratio=loss/avg,verified_one_hot=32,verified_decisions=32,pixels_verified=2)
    save(out/f"batch-{step}.json",dict(summary=s,rows=rows));print(s)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('step',type=int);p.add_argument('--extension',action='store_true');a=p.parse_args();audit(client(),a.step,a.extension)
