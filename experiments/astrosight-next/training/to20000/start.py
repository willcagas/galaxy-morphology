"""Submit or reconnect to the user-authorized fixed 375-step continuation."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys

OUT = Path(__file__).resolve().parent
PLANS = OUT.parent
ROOT = PLANS.parents[1]
FULL = ROOT / "training/astrosight-full"
sys.path.insert(0, str(FULL))
from launch import PID, STATE, check_options, client, fingerprint, lock, read, save
from trajectory.types.run_options import RunOptions

PARENT = 'trn_68b2796112ac45e78c8b5f8b4f5dcadb'
PARENT_STEP = 122
SPEC = 'bm_b60c03744ff8405ca68275c019e5b3ae'
CHECKPOINT = 'cpt_d14dc0c9-652a-4915-a336-71d53484c59e'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def now():
    return datetime.now(timezone.utc).isoformat()


def plan():
    request = read(PLANS / 'fixed-20000-request.json')
    report = read(PLANS / 'fixed-20000-audit.json')
    parent = read(STATE / 'to8000/train-launch.json')
    expect = dict(parent['resolved_options'])
    expect.update(num_steps=375, lr_hold_steps=278, val_enabled=False, val_interval_steps=0)
    opts = request['options']
    require(opts == expect and (opts['batch_size'], opts['max_concurrent_trajectories']) == (32,32), 'Planned settings differ')
    require(request['parent_checkpoint_id'] == CHECKPOINT and request['bench_id'] == SPEC
            and request['base_model_slug'] == parent['request']['base_model_slug']
            and parent['run_id'] == PARENT and report['source_checkpoint'] == CHECKPOINT
            and report['observed_unique_train'] == 8000 and report['total_author_train'] == 44352,
            'Different training lineage or coverage')
    RunOptions(**opts)
    return request, parent


def submit():
    request, parent = plan()
    digest = fingerprint(request)
    key = 'galaxy-to20000-' + digest
    options = request['options']
    c = client()
    with lock(OUT):
        path = OUT / 'train-launch.json'
        local = read(path) if path.exists() else {}
        require(not local or (local['request'] == request and local['idempotency_key'] == key), 'Local request differs')
        source = c.rl.runs.retrieve(PARENT)
        progress = c.rl.runs.progress(PARENT)
        cp = c.rl.checkpoints.retrieve(PARENT,PARENT_STEP)
        require(cp.checkpoint_id == CHECKPOINT and cp.training_run_id == PARENT and cp.step_index == PARENT_STEP
                and cp.base_model_slug == request['base_model_slug'] and source.status == 'succeeded'
                and source.bench_id == SPEC and source.agent_id == PID and progress.completed_steps == PARENT_STEP
                and source.options.model_dump(exclude_none=True) == parent['resolved_options'], 'Live source state differs')
        # Effective parent settings include server-supported fields the options catalog omits.
        # The parent above proves their values; validate the changed settings against the current catalog.
        changed = {k: v for k, v in options.items() if parent['resolved_options'].get(k) != v}
        check_options(c,SPEC,changed)
        cursor = None
        candidate = None
        n = 0
        while True:
            page = c.rl.runs.list(SPEC,limit=100,cursor=cursor)
            for row in page.items:
                n += 1
                if row.parent_checkpoint_id == CHECKPOINT or row.display_name == request['display_name']:
                    require(row.parent_checkpoint_id == CHECKPOINT and row.display_name == request['display_name']
                            and row.base_model_slug == request['base_model_slug'] and candidate is None,
                            'A different child already uses this checkpoint or request name')
                    candidate = row.training_run_id
            if not page.has_more:
                break
            require(page.next_cursor and page.next_cursor != cursor,'Duplicate lookup did not advance')
            cursor = page.next_cursor
        if not local:
            local = dict(request=request, request_sha256=digest, idempotency_key=key, source_run=PARENT,
                         source_local_step=PARENT_STEP, source_cumulative_step=250, additional_updates=375,
                         audited_unique_at_start=8000, target_unique=20000, max_additional_training_images=12000,
                         requested_at_utc=now(), monitored_campaign_usd=25,
                         preflight_benchmark_run_count=n, preflight_balance='Not exposed by installed organization or billing SDK')
            save(path,local)
        if local.get('run_id'):
            require(candidate in (None,local['run_id']), 'Another matching run appeared')
        else:
            rid = candidate or c.rl.train(**request,idempotency_key=key).training_run_id
            local['run_id'] = rid
            local['recorded_at_utc'] = now()
            save(path,local)
        rid = local['run_id']
        job = c.rl.runs.retrieve(rid)
        require(job.training_run_id == rid and job.parent_checkpoint_id == CHECKPOINT and job.bench_id == SPEC
                and job.base_model_slug == request['base_model_slug'] and job.display_name == request['display_name'],
                'Server job identity differs')
        resolved = job.options.model_dump(exclude_none=True)
        differences = {k: {"requested": v, "effective": resolved.get(k)}
                       for k, v in options.items() if resolved.get(k) != v}
        inactive_interval = {"val_interval_steps": {"requested": 0, "effective": 1}}
        require(not differences or (resolved.get("val_enabled") is False and differences == inactive_interval),
                f'Service changed active training settings: {differences}')
        local.update(resolved_options=resolved, normalized_inactive_options=differences,
                     launch_status=job.status, live_verified_at_utc=now())
        save(path,local)
        print(json.dumps({'run_id':rid,'status':job.status,'timestamp':local['live_verified_at_utc'],'steps':375}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--go', action='store_true')
    if parser.parse_args().go:
        submit()
    else:
        print('Verified fixed request',fingerprint(plan()[0]))
