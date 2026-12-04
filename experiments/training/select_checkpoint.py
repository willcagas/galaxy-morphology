"""Select the checkpoint using only the frozen 64 validation targets."""
from experiment import *

def select(c):
    ext=STATE/"extension";rule=read(ext/"selection.json")
    before=read(STATE/"validation-32.json")
    rows=set(before["records"])
    if len(rows)!=64 or sha(json.dumps(sorted(rows)).encode())!=rule["validation_ids_sha256"]:
        raise ValueError("Validation membership changed")
    candidates=[dict(key="step32",id=rule['original_step32']['id'],n=64,correct=before["metrics"]["correct"],brier=before["metrics"]["brier"],local_step=32)]
    rid=read(ext/'train-launch.json')['run_id'];progress=dump(c.rl.runs.progress(rid))
    cutoffs=[s for s in (32,64) if s<=progress['completed_steps']]
    if progress['status'] not in ('cancelled','succeeded','completed') and progress['completed_steps']<64:
        raise ValueError("Final candidate not determined yet")
    cids={x.step_index:x.checkpoint_id for x in c.rl.checkpoints.list(rid)}
    sessions=[(step,ext,step,cids[step],rid) for step in cutoffs]
    resumed=ext/'resume'
    if (resumed/'train-launch.json').exists():
        receipt=read(resumed/'train-launch.json')
        stop=progress['completed_steps']
        if (progress['status']!='cancelled' or stop!=receipt['source_local_step']
            or receipt['source_run']!=rid or receipt['request']['parent_checkpoint_id']!=cids[stop]
            or stop+receipt['additional_updates']!=64):
            raise ValueError("Resume does not continue the saved extension")
        resumed_id=receipt['run_id']
        end=dump(c.rl.runs.progress(resumed_id))
        if end['status'] not in ('succeeded','completed') or end['completed_steps']!=receipt['additional_updates']:
            raise ValueError("Wait for all remaining updates before selecting")
        local=end['completed_steps']
        last=next(cp for cp in c.rl.checkpoints.list(resumed_id) if cp.step_index==local)
        sessions.append((64,resumed,local,last.checkpoint_id,resumed_id))
    for step,directory,local,checkpoint,owner in sessions:
        f=directory/f"validation-{local}.json"
        repaired=directory/f"validation-{local}-complete.json"
        v=read(repaired if repaired.exists() else f)
        if set(v['records'])!=rows:raise ValueError("Incomplete validation; recover before selection")
        if any(v['records'][i]['letter']!=before['records'][i]['letter'] for i in rows):raise ValueError("Labels changed")
        candidates.append(dict(key="extension"+str(step),id=checkpoint,local_step=local,training_run_id=owner,**v['metrics']))
    candidates[0]['training_run_id']=read(STATE/'train-launch.json')['run_id']
    best=max(candidates,key=lambda m:(m['correct'],-m['brier']));out=dict(selected=best['key'],id=best['id'],local_step=best['local_step'],candidates=candidates,
       selection="most correct, then lowest class-summed Brier, then earlier, on the same fixed 64 validation galaxies")
    out['training_run_id']=best['training_run_id']
    if (ext/'selected.json').exists() and read(ext/'selected.json')!=out:raise ValueError("Existing selection differs")
    save(ext/'selected.json',out)
    print(out)
if __name__=="__main__":select(client())
