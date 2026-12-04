"""Finish the 15 missed updates after the user-paused, 49-update extension."""
from experiment import *

EXT=STATE/'extension'
R=EXT/'resume'
SOURCE='trn_5cdb51a662bb45e9b1f57c83f6411cee'
SOURCE_CHECKPOINT='cpt_7539b862-6eea-4f40-b50c-7ec8003c655e'
def launch_remaining(c):
    cp=next(k for k in c.rl.checkpoints.list(SOURCE) if k.step_index==49)
    assert cp.checkpoint_id==SOURCE_CHECKPOINT
    source=c.rl.runs.retrieve(SOURCE);status=c.rl.runs.progress(SOURCE)
    assert source.status=='cancelled' and status.completed_steps==49
    assert source.bench_id==read(STATE/'fresh2048/upload.json')['bench_id']
    assert source.base_model_slug==MODEL
    posted=next(b.cents/100 for b in c.billing.list_run_costs(limit=50,sort='launch_at',order='desc').items if b.run_id==SOURCE)
    bound=posted+15*0.0221*1.5+0.9
    assert bound<=read(EXT/'selection.json')['budget_extension_usd'], (posted,bound)
    exclude={'load_weights_only','load_optimizer','load_scheduler','load_dataset','learning_rate','lr_warmup_steps','lr_hold_steps','lr_min_ratio'}
    options=source.options.model_dump(exclude=exclude,exclude_none=True)
    options.update(num_steps=15,load_weights_only=True,load_optimizer=True,load_scheduler=True,load_dataset=True)
    req=dict(bench_id=source.bench_id,base_model_slug=MODEL,parent_checkpoint_id=SOURCE_CHECKPOINT,
             display_name='galaxy-Qwen4B-RLCD-last15-resumed-from49',options=options)
    path=R/'train-launch.json'
    with lock(R):
        if path.exists():
            old=read(path)
            if old['request']!=req or not old.get('run_id'):raise ValueError('Ambiguous prior start')
            return old
        active=[r.training_run_id for r in c.rl.runs.list(source.bench_id) if r.status not in ('succeeded','cancelled','error','failed','completed')]
        if active:raise ValueError(('Active run already exists',active))
        receipt=dict(request=req,source_run=SOURCE,source_local_step=49,additional_updates=15,
          source_posted_usd=posted,combined_conservative_forecast_usd=bound,
          resume_semantics='Documented fork, same spec and batch, restore weights, optimizer, learning-rate schedule and dataset cursor. 15 additional updates. Native evaluation runs at startup and normal completion.',
          docs='https://docs.trajectory.ai/guides/training#4-resume-from-a-checkpoint')
        save(path,receipt)
        run=c.rl.train(**req,idempotency_key='galaxy-finish-64-restore-49-v1')
        receipt['run_id']=run.training_run_id;save(path,receipt)
        return receipt
def finish(c):
    import time
    from validation import collect
    from recover_validation import recover_validation
    from select_checkpoint import select

    receipt=read(R/'train-launch.json')
    rid=receipt['run_id']
    remaining=receipt['additional_updates']
    while True:
        state=c.rl.runs.progress(rid)
        if state.status in ('completed','succeeded'):
            break
        if state.status in ('cancelled','error','failed'):
            raise RuntimeError(f'Resumed training ended at {state.completed_steps}: {state.status}')
        time.sleep(20)
    if state.completed_steps!=remaining or receipt['source_local_step']+remaining!=64:
        raise ValueError('Unexpected training endpoint')
    if not (R/f'validation-{remaining}.json').exists():
        collect(c,out=R,data='fresh2048',rounds=(remaining,))
    recover_validation(c,remaining,out=R)
    select(c)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['launch','finish'], default='launch', nargs='?')
    if p.parse_args().action=='finish':
        finish(client())
    else:
        print(launch_remaining(client()))
