"""Recover once only zero-decision timeouts, preserving every completed prediction."""
from experiment import *
import time,shutil

def upload_subset(c,name,source,keys):
    state=STATE/name
    def prep(stage):
        sets=read(STATE/source/'prepare.json')['groups'];frozen=STATE/source/'bundle'
        all_tasks=read(frozen/'tasks.json')
        tasks={k:all_tasks[k] for k in sorted(keys)}
        files={n:(frozen/n).read_bytes() for n in ('Dockerfile','harness.py','decision_harness.py')}
        files['tasks.json']=json.dumps(tasks,sort_keys=True).encode()
        for k in tasks:
            image='images/'+k+'.jpg';files[image]=(frozen/image).read_bytes()
            assert sha(files[image])==tasks[k]['sha256']
        folder=state/'bundle';digest=sha(json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True).encode())
        for k,data in files.items():
            path=folder/k;path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():assert path.read_bytes()==data
            else:path.write_bytes(data)
        sg={k:sets[k] for k in tasks};save(state/'prepare.json',dict(groups=sg,digest=digest))
        return folder,tasks,sg,digest
    return upload(c,name,preparer=prep)

def recover(c,tag):
    src=read(STATE/(tag+"-launch.json"));rid=src['run_id'];submit=src['request']
    while True:
        res=dump(c.evals.runs.retrieve(rid));ms=list(c.trajectories.list(eval_run_id=rid,limit=200))
        if res['status'] in ('completed','succeeded','failed','error','cancelled') or (len(ms)==192 and all(m.termination_reason for m in ms)):break
        time.sleep(15)
    mapping=read(STATE/'paired/remote.json');assert len(ms)==len(mapping) and {m.task_id for m in ms}==set(mapping)
    failed=[m for m in ms if m.termination_reason!='ENV_DONE']
    if not failed:print("All records complete");return
    keys={mapping[m.task_id] for m in failed}
    for m in failed:
        assert m.termination_reason=='TIMEOUT'
        d=dump(c.trajectories.retrieve(m.trajectory_id,include_reward_components=True));steps=[dump(s) for s in c.trajectories.steps.list(m.trajectory_id,include_decisions=True)]
        save(STATE/'technical'/f'{m.trajectory_id}.json',dict(meta=dump(m),detail=d,steps=steps))
        if d['reward_components'] or any(s.get('decision') for s in steps):raise ValueError("A model answer may already exist. Inspect before recovering.")
    name='repair_'+tag; state=STATE/name;recfile=state/'launch.json'
    if recfile.exists():
        r=read(recfile)
        if "run_id" not in r:raise RuntimeError("Ambiguous recovery launch")
        return r
    issued=upload_subset(c,name,'paired',keys)
    opts=dict(submit['options'],trajectory_timeout_seconds=900,val_max_concurrent_trajectories=3)
    req=dict(submit,bench_id=issued['bench_id'],display_name=submit['display_name']+'-technical-recovery',options=opts)
    rec=dict(request=req,original_run_id=rid,failed_ids=sorted(keys),original_status=res['status'])
    with lock(state):
        if recfile.exists():raise RuntimeError("Another recovery already launched")
        save(recfile,rec)
        obj=c.evals.create(**req,idempotency_key='galaxy-technical-recovery-'+str(issued['digest'])+'-'+tag)
        rec['run_id']=obj.eval_run_id;save(recfile,rec)
    return rec

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['after','chosen']);p.add_argument('--go',action='store_true');a=p.parse_args()
    if not a.go:p.error('Explicit --go required to recover failed decisions')
    print(recover(client(),a.tag))
