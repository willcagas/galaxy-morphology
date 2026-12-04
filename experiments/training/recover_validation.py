"""Backfill only missing validation records for one checkpoint, before comparing models."""
import argparse
import time
from experiment import *
from monitor import groups
from recover import upload_subset
from screen import capture_image

def recover_validation(c,step,*,out=None):
    ext=out or STATE/'extension'; source='fresh2048'
    original=ext/f'validation-{step}.json'
    while not original.exists():
        time.sleep(12)
    work=read(original)
    baseline=read(STATE/'validation-32.json')['records']
    records=work['records']
    if set(records)==set(baseline):
        print(f'All 64 validation images complete at extension step {step}',flush=True)
        return
    if not set(records)<set(baseline):raise ValueError('Wrong validation rows')
    rid=read(ext/'train-launch.json')['run_id']
    mid=read(STATE/source/'remote.json')
    group_rows=groups(c,rid,step,'eval')
    extras=set(baseline)-set(records)
    for row in group_rows:
        if mid[row['task_id']] in extras:
            tid=row['trajectory_id']; detail=dump(c.trajectories.retrieve(tid,include_reward_components=True))
            steps=[dump(s) for s in c.trajectories.steps.list(tid,include_decisions=True)]
            save(STATE/'technical'/f'{tid}.json',dict(meta=row,detail=detail,steps=steps))
            if row['termination_reason']!='TIMEOUT' or any(s.get('decision') for s in steps) or detail['reward_components']:
                raise ValueError('Existing validation answer must be inspected manually')
    checkpoint=next(k.checkpoint_id for k in c.rl.checkpoints.list(rid) if k.step_index==step)
    name=f'repair_extval{step}';folder=STATE/name; dest=folder/'launch.json'
    spec=upload_subset(c,name,source,extras)
    opts=dict(EVAL,trajectory_timeout_seconds=900,val_max_concurrent_trajectories=3)
    req=dict(bench_id=spec['bench_id'],base_model_slug=MODEL,parent_checkpoint_id=checkpoint,task_split='test',
             display_name=f'galaxy-Qwen4B-validation-technical-recovery-{step}',options=opts)
    with lock(folder):
        if dest.exists():
            receipt=read(dest)
            if receipt['request']!=req or not receipt.get('run_id'):raise ValueError('Ambiguous or mismatched recovery launch')
        else:
            receipt=dict(request=req,validation_run=rid,step=step,ids=sorted(extras));save(dest,receipt)
            ev=c.evals.create(**req,idempotency_key='galaxy-val-recovery-'+checkpoint+'-'+spec['digest'])
            receipt['run_id']=ev.eval_run_id;save(dest,receipt)
    while True:
        res=dump(c.evals.runs.retrieve(receipt['run_id']))
        if res['status'] in ['completed','succeeded']:break
        if res['status'] not in ['pending','queued','running','starting']:raise RuntimeError(res['status'])
        time.sleep(10)
    assert res['parent_checkpoint_id']==checkpoint and res['base_model_slug']==MODEL and res['bench_id']==spec['bench_id']
    assert all(res['options'].get(k)==v for k,v in opts.items())
    local=read(STATE/source/'bundle/tasks.json');ident=read(folder/'remote.json')
    got=list(c.trajectories.list(eval_run_id=receipt['run_id'],limit=100))
    assert len(got)==len(extras) and {ident[r.task_id] for r in got}==extras
    for r in got:
        assert r.termination_reason=='ENV_DONE'
        key=ident[r.task_id];task=local[key];actual=task['letter']
        detail=dump(c.trajectories.retrieve(r.trajectory_id,include_reward_components=True))
        by_name={v['name']:v for v in detail['reward_components']}
        info=json.loads(by_name['accuracy']['explanation'])
        [s]=[dump(s) for s in c.trajectories.steps.list(r.trajectory_id,include_decisions=True)]
        msg=next(m['content'] for m in s['messages'] if m['role']=='user')
        assert len(msg)==2 and msg[1]==dict(type='text',text=PROMPT) and msg[0]['type']=='image'
        cap=capture_image(c,msg[0]['artifact_id'],(folder/'bundle/images'/f'{key}.jpg').read_bytes(),folder/'captures'/f'{key}.bin')
        assert cap['exact_pixels'] and info['image_sha256']==task['sha256'] and info['valid'] and info['id']==key
        dec=s['decision'];prob={val['value']:val['probability'] for val in dec['choices']}
        prediction=dec['selected_choice']
        assert dec['has_request_order'] and list(prob)==list('ABCDEFGH')
        assert info['letter']==actual==baseline[key]['letter'] and info['prediction']==prediction
        assert prob[prediction]>=max(prob.values())-1e-6
        for i,letter in enumerate('ABCDEFGH'):
            assert abs(info['probabilities'][letter]-prob[letter])<1e-6 and by_name[f'decision.outcome.{i}']['value']==(letter==actual)
        brier=sum((q-(x==actual))**2 for x,q in prob.items());assert abs(brier-info['brier'])<1e-5
        records[key]=dict(letter=actual,prediction=prediction,brier=brier,probs=prob)
    assert set(records)==set(baseline)
    metrics=dict(n=len(records),correct=sum(r['letter']==r['prediction'] for r in records.values()),brier=sum(r['brier'] for r in records.values())/len(records))
    save(ext/f'validation-{step}-complete.json',dict(records=records,metrics=metrics,recovery=receipt))
    print('Recovered',len(extras),'validation records',metrics,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',type=int,choices=[32,64]);p.add_argument('--go',action='store_true');args=p.parse_args()
    if not args.go:p.error('Explicit --go required for technical recovery')
    recover_validation(client(),args.step)
