"""Prepare, launch and verify the four prespecified blind evaluation runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "runner"))
from harness import LABELS, PROMPT, prediction
from screen import OPTIONS, capture_image, client, dump, lock, read, save, sha
from blind import LETTERS, check_distribution

STATE = HERE / "run-state"
PID = "agt_09397ae92bf54263aa913cbfa260f615"
QWEN = "Qwen/Qwen3.5-4B"
MODELS = {"candidate": QWEN, "base": QWEN, "astra": "openai/gpt-6-astra", "opus": "anthropic/claude-opus-5.5"}
RATES = {"candidate": (.3168, 1.2864), "base": (.3168, 1.2864), "astra": (13, 65), "opus": (5.2, 26)}
FRONTIER_OPTIONS = {**OPTIONS,"val_max_concurrent_trajectories":4}
QWEN_OPTIONS = {"reasoning_effort": "off", "temperature": 0., "max_output_tokens_per_turn": 256,
                "image_max_pixels": 224*224, "trajectory_timeout_seconds": 900,
                "val_trajectories_per_task": 1, "val_max_concurrent_trajectories": 6}
TERMINAL = {"completed", "succeeded", "cancelled", "failed", "error"}
DOCKER = b"FROM python:3.12-slim\nWORKDIR /app\nRUN pip install --no-cache-dir trajectory-sdk==0.11.5\nCOPY harness.py blind.py tasks.json /app/\nCOPY images/ /app/images/\n"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stream_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def kind(model):
    return "decision" if MODELS[model] == QWEN else "generative"


def inputs():
    path = HERE / "inputs.jsonl"
    audit = read(HERE / "freeze.json")
    require(sha(path.read_bytes()) == audit["public_manifest_sha256"], "Input manifest changed")
    rows = stream_jsonl(path)
    require(len(rows) == 256 and len({r["id"] for r in rows}) == 256, "Incomplete/duplicate sealed IDs")
    for r in rows:
        key = r["id"]
        require(set(r) == {"id","image","sha256","pixels_sha256"} and re.fullmatch(r"h-[0-9a-f]{16}", key)
                and r["image"] == f"images/{key}.jpg", "Inputs must be blind")
    return {r["id"]: r for r in rows}


def bundle(tasks):
    files = {"Dockerfile": DOCKER, "harness.py": (ROOT / "runner/harness.py").read_bytes(),
             "blind.py": (HERE / "blind.py").read_bytes(), "tasks.json": json.dumps(tasks,sort_keys=True).encode()}
    for r in tasks.values():
        data = (HERE / r["image"]).read_bytes()
        require(sha(data) == r["sha256"], "A frozen JPEG changed")
        files[r["image"]] = data
    digest = sha(json.dumps({k:sha(v) for k,v in files.items()}, sort_keys=True).encode())
    return files, digest


def freeze_run(c, checkpoint, train_run, budget):
    tasks = inputs()
    files, digest = bundle(tasks)
    require(re.fullmatch(r"cpt_[A-Za-z0-9-]+", checkpoint or "") and re.fullmatch(r"trn_[A-Za-z0-9-]+", train_run or ""),
            "Provide the exact development-selected checkpoint and its training run")
    require(math.isfinite(budget) and budget > 0, "Positive campaign budget needed")
    train = dump(c.rl.runs.retrieve(train_run))
    require(train["agent_id"] == PID and train["base_model_slug"] == QWEN, "Wrong training model/project")
    checkpoints = list(c.rl.checkpoints.list(train_run))
    require(any(cp.checkpoint_id == checkpoint for cp in checkpoints), "Checkpoint missing from named training run")
    selection = {"checkpoint": checkpoint, "train_run": train_run, "budget_usd": budget, "digest": digest,
                 "input_sha256": read(HERE/"freeze.json")["public_manifest_sha256"], "protocol_sha256":sha((HERE/"protocol.md").read_bytes()),
                 "scorer_sha256":sha((HERE/"stats.py").read_bytes()), "runner_sha256":sha(Path(__file__).read_bytes()),
                 "parser_sha256":sha(files["harness.py"]), "settings": {k: QWEN_OPTIONS if kind(k)=="decision" else FRONTIER_OPTIONS for k in MODELS}}
    path = STATE / "selected.json"
    with lock(STATE):
        if path.exists():
            require(read(path) == selection, "A different final campaign has already been committed")
        else:
            save(path, selection)
        for name,data in files.items():
            location = STATE / "upload-files" / name
            location.parent.mkdir(parents=True,exist_ok=True)
            if location.exists():
                require(location.read_bytes() == data, "Snapshot changed")
            else:
                location.write_bytes(data)
        actual={str(p.relative_to(STATE/"upload-files")) for p in (STATE/"upload-files").rglob("*") if p.is_file()}
        require(actual==set(files), "Unexpected files in upload directory")
    return selection, tasks


def remote_tasks(c, bench_id, tasks):
    remote = list(c.specs.tasks.list(bench_id, limit=100))
    require(len(remote) == len(tasks) and {r.label for r in remote} == set(tasks)
            and all(r.split == "test" for r in remote), "Remote task split/cardinality differs")
    return {r.task_id:r.label for r in remote}


def register(c, mode, selection, tasks, repair_model=None):
    from trajectory import BenchmarkSpec, TaskSpec
    from trajectory.lib import DockerfileBuild, get_operation, start_push
    scope = STATE / (f"repair-spec-{repair_model}" if repair_model else mode)
    descriptor = f"{mode}-repair-{repair_model}" if repair_model else mode
    membership = sha(json.dumps(sorted(tasks)).encode())
    path = scope / "upload.json"
    with lock(scope):
        result = read(path) if path.exists() else {"digest":selection["digest"],"membership":membership}
        require(result["digest"] == selection["digest"] and result["membership"]==membership, "Registered inputs differ")
        if "bench_id" not in result:
            spec = BenchmarkSpec(name=f"AstroSight official {len(tasks)} {descriptor} {membership[:8]}",
                benchmark_type=mode, description="Blind photography-only published-test confirmation. Prediction return is transport status.",
                runtime=DockerfileBuild("Dockerfile"),tasks=[TaskSpec(name=key,split="test",
                run_command="python /app/blind.py",env_resources={"cpus":.25,"memory_mb":256},
                env_vars={"GALAXY_CASE":key,"GALAXY_MODE":mode}) for key in tasks])
            if "operation_id" not in result:
                op = start_push(c,spec,agent_id=PID,root=STATE/"upload-files",build_images=True,
                                idempotency_key=f"galaxy-official-{descriptor}-{selection['digest'][:16]}-{membership}")
                result["operation_id"] = op.id
                save(path,result)
            else:
                op = get_operation(c,result["operation_id"])
            bid = op.result(timeout=1800).status.bench_id
            require(c.specs.retrieve_readiness(bid).ready,"Remote spec has no ready runtime")
            result["bench_id"] = bid
            save(path,result)
        spec=dump(c.specs.retrieve(result["bench_id"]))
        require(spec["agent_id"]==PID and spec["benchmark_type"]==mode,"Wrong remote project/spec type")
        save(scope/"mapping.json",remote_tasks(c,result["bench_id"],tasks))
        return result["bench_id"]


def validate_run(run, request, expected_count=256):
    require(run["agent_id"]==PID and run["bench_id"]==request["bench_id"] and run["base_model_slug"]==request["base_model_slug"]
            and run.get("parent_checkpoint_id")==request.get("parent_checkpoint_id")
            and all(run["options"].get(k)==v for k,v in request["options"].items()),"Resolved settings/checkpoint changed")
    if run.get("task_selection"):
        selection=run["task_selection"]
        require(selection["split"]=="test" and selection["selected_task_count"]==expected_count,"Wrong resolved split/size")


def launch(c, model, bench, selection, repair_count=0):
    tag=f"repair-{model}" if repair_count else model
    scope = STATE / tag
    path = scope / "launch.json"
    settings=dict(selection["settings"][model])
    if repair_count:
        settings.update(val_max_concurrent_trajectories=2,trajectory_timeout_seconds=900)
    request={"bench_id":bench,"base_model_slug":MODELS[model],"task_split":"test","options":settings,
             "display_name":f"official-galaxy256-{tag}-{selection['digest'][:7]}"}
    if model=="candidate":
        request["parent_checkpoint_id"]=selection["checkpoint"]
    with lock(scope):
        prior=read(path) if path.exists() else None
        if prior:
            require(prior["request"]==request,"Request differs from prior run")
            if prior.get("run_id"):
                return prior["run_id"]
            matching=[dump(r) for r in c.evals.runs.list(bench,base_model_slug=MODELS[model]) if r.display_name==request["display_name"]]
            require(len(matching)<=1,"Ambiguous prior submission")
            if matching:
                validate_run(matching[0],request,repair_count or 256)
                prior["run_id"]=matching[0]["eval_run_id"];save(path,prior);return prior["run_id"]
        available=c.evals.list_options(bench_id=bench,base_model_slug=MODELS[model])
        opts=next(m.options for m in available.models if m.base_model_slug==MODELS[model])
        for k,v in request["options"].items():
            opt=opts[k]
            require(not opt.choices or v in opt.choices,f"Unsupported {k}={v}")
            if isinstance(v,(float,int)):
                require((opt.min is None or opt.min<=v) and (opt.max is None or opt.max>=v),f"Out-of-range {k}")
        key=f"official256-{tag}-{selection['digest']}-{selection['checkpoint']}"
        save(path,{"request":request,"idempotency_key":key})
        run=c.evals.create(**request,idempotency_key=key)
        save(path,{"request":request,"run_id":run.eval_run_id,"idempotency_key":key})
        return run.eval_run_id


def log_record(detail):
    r=[v for v in detail["reward_components"] if v["name"]=="prediction_returned"]
    require(len(r)==1 and r[0]["value"]==1 and detail["termination_reason"] in ("ENV_DONE","TRUNCATION"),
            "Missing or failed remote inference record")
    return json.loads(r[0]["explanation"])


def verify_prediction(model, logged, detail, steps):
    require(len(steps)==1 and not steps[0].get("has_error"),"Expected one successful model step")
    messages=steps[0]["messages"]
    users=[m for m in messages if m["role"]=="user"]
    require(len(users)==1 and all(m.get("role") in ("user","assistant","system") and m.get("tool_calls") in (None,"","[]",[])
            and (m["role"]!="system" or not m.get("content")) for m in messages),"Unexpected context or tools")
    parts=users[0]["content"]
    require(isinstance(parts,list) and len(parts)==2 and parts[1]=={"type":"text","text":PROMPT}
            and parts[0].get("type")=="image" and parts[0].get("artifact_id"),"Altered input")
    require(logged["model"]==MODELS[model] and logged["mode"]==kind(model),"Returned wrong model/format")
    if kind(model)=="decision":
        d=steps[0]["decision"]
        require(detail["termination_reason"]=="ENV_DONE" and d["has_request_order"] and
                [o["value"] for o in d["choices"]]==list(LETTERS),"Decision path/order differs")
        probs={o["value"]:o["probability"] for o in d["choices"]}
        selected=d["selected_choice"]
        check_distribution(probs,selected)
        require(selected==logged["choice"] and all(abs(logged["probabilities"][k]-v)<=1e-6 for k,v in probs.items()),
                "Decision output differs from collector")
    else:
        answers=[m for m in messages if m["role"]=="assistant"]
        require(len(answers)==1 and not steps[0].get("decision"),"Expected one generative reply")
        a=answers[0]
        require((a.get("content") or "")==logged["raw"] and a.get("finish_reason")==logged["finish_reason"],"Return/capture mismatch")
        require((a.get("finish_reason")=="length")==(detail["termination_reason"]=="TRUNCATION"),"Inconsistent truncation")
        chosen=prediction(logged["raw"]) if a.get("finish_reason")=="stop" else None
        selected=LETTERS[LABELS.index(chosen)] if chosen in LABELS else None
    return selected,parts[0]["artifact_id"]


def verify_one(c, model, tid, task):
    path=STATE/model
    cache=path/"records"/(tid+".json")
    if cache.exists():
        old=read(cache)
        require(old["id"]==task["id"] and old["pixels_sha256"]==task["pixels_sha256"],"Invalid cached record")
        return old
    detail=dump(c.trajectories.retrieve(tid,include_reward_components=True))
    steps=[dump(s) for s in c.trajectories.steps.list(tid,include_decisions=kind(model)=="decision")]
    save(path/"raw"/(tid+".json"),dict(detail=detail,steps=steps))
    returned=[r for r in detail["reward_components"] if r["name"]=="prediction_returned"]
    if not returned and kind(model)=="generative" and detail["termination_reason"]=="TRUNCATION":
        # The platform can terminate the container at the cap before it records the technical reward.
        assistants=[m for s in steps for m in s["messages"] if m["role"]=="assistant"]
        require(len(assistants)==1 and assistants[0].get("finish_reason")=="length","Unverified truncation")
        reply=assistants[0]
        logged={"id":task["id"],"sha256":task["sha256"],"mode":"generative","model":MODELS[model],
                "raw":reply.get("content") or "","finish_reason":"length",
                "usage":{k:reply.get(k) for k in ("prompt_tokens","completion_tokens")}}
    else:
        logged=log_record(detail)
    require(logged["id"]==task["id"] and logged["sha256"]==task["sha256"],"Wrong task image")
    choice,artifact=verify_prediction(model,logged,detail,steps)
    image=(HERE/task["image"]).read_bytes()
    captured=capture_image(c,artifact,image,path/"captured"/(tid+".bin"))
    require(captured["rgb_sha256"]==task["pixels_sha256"],"Frozen image changed")
    usage=logged["usage"]
    require(isinstance(usage,dict) and all(type(usage.get(k))==int and usage[k]>=0 for k in ("prompt_tokens","completion_tokens")),
            "Usage cannot be verified")
    row={**logged,"id":task["id"],"prediction":choice,"trajectory_id":tid,"pixels_sha256":captured["rgb_sha256"]}
    save(cache,row)
    return row


def zero_call_timeout(meta, detail, steps):
    """Only the platform's empty pre-inference timeout signature can be retried."""
    return (
        meta["termination_reason"] == detail.get("termination_reason") == "TIMEOUT"
        and meta.get("trajectory_id") == detail.get("trajectory_id")
        and meta.get("task_id") == detail.get("task_id")
        and meta.get("status") == detail.get("status") == "completed"
        and meta.get("num_steps") == detail.get("num_steps") == 0
        and detail.get("reward_components") == [] and not detail.get("steps") and steps == []
        and all(obj.get(field) is None for obj in (detail,meta) for field in
                ("reward","model_id","model_association_metadata","model_association_source","trace_id"))
    )


def technical_record(c, meta, key, scope):
    path = scope/"technical"/(meta.trajectory_id+".json")
    if path.exists():
        return read(path)
    detail = dump(c.trajectories.retrieve(meta.trajectory_id,include_reward_components=True))
    steps = [dump(s) for s in c.trajectories.steps.list(meta.trajectory_id,include_decisions=True)]
    evidence = {"meta":dump(meta),"detail":detail,"steps":steps}
    row = {"id":key,"trajectory_id":meta.trajectory_id,"eligible":zero_call_timeout(dump(meta),detail,steps),
           "termination_reason":meta.termination_reason,"evidence":evidence}
    save(path,row)
    return row


def snapshot(c, model, tasks, repair=False):
    tag=f"repair-{model}" if repair else model
    scope=STATE/tag
    launch_record=read(scope/"launch.json")
    rid=launch_record["run_id"]
    run=dump(c.evals.runs.retrieve(rid))
    validate_run(run,launch_record["request"],len(tasks))
    mapping=read(STATE/(f"repair-spec-{model}" if repair else kind(model))/"mapping.json")
    require(set(mapping.values())==set(tasks) and len(mapping)==len(tasks),"Unexpected remote selection")
    metas=list(c.trajectories.list(eval_run_id=rid,limit=100))
    require(len({m.task_id for m in metas})==len(metas) and all(m.task_id in mapping for m in metas),"Duplicate or extra trajectory")
    completed=[m for m in metas if m.termination_reason in ("ENV_DONE","TRUNCATION")]
    technical=[m for m in metas if m.termination_reason is not None and m.termination_reason not in ("ENV_DONE","TRUNCATION")]
    def one(meta):
        return verify_one(c,model,meta.trajectory_id,tasks[mapping[meta.task_id]])
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(one,completed))
        failed=list(pool.map(lambda m:technical_record(c,m,mapping[m.task_id],scope),technical))
    ids={r["id"] for r in records}
    failures={r["id"] for r in failed}
    require(not (ids & failures) and (ids|failures)<=set(tasks),"Repeated or unexpected technical identity")
    # A true model failure/truncation is preserved as a model prediction and never eligible for repair.
    allowed=sorted(r["id"] for r in failed if r["eligible"])
    if run["status"] in TERMINAL:
        rows=sorted(records,key=lambda r:r["id"])
        save(scope/"attempt-results.json",rows)
        proof={"run_id":rid,"status":run["status"],"requested":len(tasks),"returned":len(rows),
               "zero_call":allowed,"other_failure":sorted(failures-set(allowed)),"missing":sorted(set(tasks)-ids-failures),
               "result_sha256":sha((scope/"attempt-results.json").read_bytes()),"source_ids":sorted(tasks)}
        save(scope/"attempt-receipt.json",proof)
    ir,orr=RATES[model]
    token_cost=sum((ir*r["usage"]["prompt_tokens"]+orr*r["usage"]["completion_tokens"])/1e6 for r in records)
    return {"status":run["status"],"verified":len(records),"requested":len(tasks),"technical":len(technical),
            "token_cost":token_cost,"run_id":rid,"model":model,"concurrency":launch_record["request"]["options"]["val_max_concurrent_trajectories"]}


def stop_existing(c):
    """Limit spend on this campaign's active primary and recovery runs."""
    for record in STATE.glob("*/launch.json"):
        rid=read(record).get("run_id")
        if rid and dump(c.evals.runs.retrieve(rid))["status"] not in TERMINAL:
            c.evals.runs.cancel(rid)


def collect_phase(c, selection, tasks_by_model, repair=False):
    if not tasks_by_model:
        return
    previous=read(STATE/"primary-spend.json") if repair else {}
    monitor_failures=0
    while True:
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures={k:pool.submit(snapshot,c,k,t,repair) for k,t in tasks_by_model.items()}
                progress={k:f.result() for k,f in futures.items()}
            visible=dump(c.billing.list_run_costs(limit=50,offset=0,sort="launch_at",order="desc"))["items"]
            monitor_failures=0
        except ValueError:
            stop_existing(c)
            raise
        except Exception as e:
            monitor_failures+=1
            if monitor_failures>=3:
                stop_existing(c)
                raise
            print(f"Read failed ({type(e).__name__}); retrying read-only monitoring",flush=True)
            time.sleep(5)
            continue
        amounts={s["run_id"]:s["token_cost"] for s in progress.values()}
        amounts.update(previous)
        billed={r["run_id"]:r["cents"]/100 for r in visible if r["run_id"] in amounts}
        current={rid:max(v,billed.get(rid,0)) for rid,v in amounts.items()}
        floor=sum(current.values())
        inflight=sum(min(s["requested"]-s["verified"]-s["technical"],s["concurrency"]) *
                     (selection["settings"][k]["max_output_tokens_per_turn"]*RATES[k][1]+1000*RATES[k][0])/1e6
                     for k,s in progress.items() if s["status"] not in TERMINAL)
        receipt={"phase":"recovery" if repair else "original","models":progress,"posted_usd_by_run":billed,"observed_usd_floor":floor,
                 "pending_token_reserve_usd":inflight,"allowance_usd":selection["budget_usd"],"runtime_reserve_usd":.5}
        save(STATE/("recovery-monitor.json" if repair else "monitor.json"),receipt)
        print(json.dumps(receipt),flush=True)
        if all(s["status"] in TERMINAL for s in progress.values()):
            save(STATE/("recovery-spend.json" if repair else "primary-spend.json"),current)
            return
        if floor+inflight+.5>=selection["budget_usd"]:
            stop_existing(c);raise RuntimeError("Reached monitored allowance; all original answers preserved")
        time.sleep(20)


def recovery_ids(tasks, receipt):
    require(set(receipt["source_ids"])==set(tasks) and receipt["requested"]==len(tasks),"Recovery source mismatch")
    # A partial cancelled run is not proof unstarted images had no inference and is never auto-recovered.
    if receipt["missing"] or receipt["other_failure"] or receipt["status"] not in {"succeeded","completed","failed","error"}:
        return None
    ids=receipt["zero_call"]
    require(len(set(ids))==len(ids) and set(ids)<=set(tasks) and len(ids)+receipt["returned"]==len(tasks),"Recovery denominator mismatch")
    return sorted(ids)


def merge_records(tasks, primary, allowed, replacement):
    original={r["id"] for r in primary}; new={r["id"] for r in replacement}
    require(len(original)==len(primary) and len(new)==len(replacement) and not original & new
            and new==set(allowed) and (original|new)==set(tasks),"Replacement duplicates, omits or changes an answer")
    return sorted(primary+replacement,key=lambda r:r["id"])


def publish_results(model,tasks,selection):
    path=STATE/model
    a=read(path/"attempt-receipt.json"); ids=recovery_ids(tasks,a)
    if ids is None:return False
    require(a["result_sha256"]==sha((path/"attempt-results.json").read_bytes()),"Original attempt file changed")
    first=read(path/"attempt-results.json"); fix=[]; replacement_run=None
    if ids:
        repair=STATE/("repair-"+model)
        if not (repair/"attempt-receipt.json").exists():return False
        b=read(repair/"attempt-receipt.json")
        if recovery_ids({key:tasks[key] for key in ids},b)!=[]:return False
        require(b["result_sha256"]==sha((repair/"attempt-results.json").read_bytes()),"Repair attempt file changed")
        fix=read(repair/"attempt-results.json");replacement_run=b["run_id"]
    rows=merge_records(tasks,first,ids,fix)
    save(path/"results.json",rows)
    save(path/"receipt.json",{"run_id":a["run_id"],"recovery_run_id":replacement_run,"recovered_ids":ids,
         "original_predictions":len(first),"recovery_predictions":len(fix),"count":len(rows),"model":MODELS[model],
         "parent_checkpoint_id":selection["checkpoint"] if model=="candidate" else None,"sha256":sha((path/"results.json").read_bytes())})
    return True


def watch(c, selection, tasks):
    if not (STATE/"primary-spend.json").exists():
        collect_phase(c,selection,{k:tasks for k in MODELS})
    recovery={}
    for model in MODELS:
        allowed=recovery_ids(tasks,read(STATE/model/"attempt-receipt.json"))
        if allowed:
            recovery[model]={k:tasks[k] for k in allowed}
        elif allowed==[]:
            publish_results(model,tasks,selection)
    if recovery:
        floor=sum(read(STATE/"primary-spend.json").values())
        per_image={m:RATES[m][0]*1000/1e6 + RATES[m][1]*selection["settings"][m]["max_output_tokens_per_turn"]/1e6 for m in recovery}
        reservation={m:per_image[m]*len(subset) for m,subset in recovery.items()}
        if not (STATE/"recovery-spend.json").exists():
            require(floor+sum(reservation.values())+.5<selection["budget_usd"],"Recovery token/runtime reservation exceeds campaign budget")
            save(STATE/"recovery-reservation.json",{"primary_floor":floor,"max_token_usd_by_model":reservation,
                 "runtime_buffer":.5,"ids":{k:sorted(t) for k,t in recovery.items()}})
            try:
                for model,subset in recovery.items():
                    bench=register(c,kind(model),selection,subset,repair_model=model)
                    launch(c,model,bench,selection,repair_count=len(subset))
            except Exception:
                stop_existing(c);raise
            collect_phase(c,selection,recovery,repair=True)
    coverage={model:publish_results(model,tasks,selection) for model in MODELS}
    save(STATE/"coverage.json",coverage)
    require(all(coverage.values()),"Incomplete coverage after the single allowed recovery. Preserve verified models; no combined scoring.")


def estimate_budget():
    costs=[read(ROOT/"runner/state"/stage/"estimated-token-cost.json") for stage in ("probe","expand","confirm")]
    frontier=sum(r["astra"]+r["opus"] for r in costs)*4
    prior=read(ROOT/"training/state/base-first-audit.json")["rows"]
    base_cost=sum((r["usage"]["prompt_tokens"]*RATES["base"][0]+r["usage"]["completion_tokens"]*RATES["base"][1])/1e6 for r in prior)/len(prior)
    pending=sum((QWEN_OPTIONS if kind(k)=="decision" else FRONTIER_OPTIONS)["val_max_concurrent_trajectories"] *
                ((QWEN_OPTIONS if kind(k)=="decision" else FRONTIER_OPTIONS)["max_output_tokens_per_turn"]*RATES[k][1]+1000*RATES[k][0])/1e6 for k in MODELS)
    return {"historical_frontier_256_token_estimate":frontier,"historical_qwen_pair_256_token_estimate":512*base_cost,
            "inflight_token_reserve":pending,"runtime_and_late_reserve":.5,
            "initial_monitored_allowance_estimate":frontier+512*base_cost+pending+.5}


def score():
    from stats import score_predictions
    tasks=inputs()
    selection=read(STATE/"selected.json")
    _,digest=bundle(tasks)
    require(selection["digest"]==digest and selection["scorer_sha256"]==sha((HERE/"stats.py").read_bytes())
            and selection["protocol_sha256"]==sha((HERE/"protocol.md").read_bytes())
            and selection["runner_sha256"]==sha(Path(__file__).read_bytes()),"Protocol or runner changed")
    all_preds={}
    for model in MODELS:
        source=STATE/model/"results.json"
        receipt=read(STATE/model/"receipt.json")
        launch_record=read(STATE/model/"launch.json")
        require(receipt["count"]==256 and receipt["run_id"]==launch_record["run_id"]
                and receipt["parent_checkpoint_id"]==(selection["checkpoint"] if model=="candidate" else None)
                and receipt["model"]==MODELS[model] and receipt["sha256"]==sha(source.read_bytes()),"Result file or run identity changed")
        rows=read(source)
        require(len(rows)==256 and {r["id"] for r in rows}==set(tasks),"Incomplete paired predictions")
        require(all(r["pixels_sha256"]==tasks[r["id"]]["pixels_sha256"] and r["model"]==MODELS[model] for r in rows),
                "Unverified prediction")
        all_preds[model]={r["id"]:r["prediction"] for r in rows}
    key=HERE/"sealed/answers.jsonl"
    require(sha(key.read_bytes())==read(HERE/"freeze.json")["sealed_key_sha256"],"Frozen key changed")
    answers={r["id"]:r["letter"] for r in stream_jsonl(key)}
    output=score_predictions(answers,all_preds)
    output["checkpoint"]=selection["checkpoint"]
    save(STATE/"paired-scores.json",output)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","watch","score"))
    p.add_argument("--checkpoint");p.add_argument("--training-run")
    p.add_argument("--budget-usd",type=float);p.add_argument("--go",action="store_true")
    args=p.parse_args()
    if args.action=="plan":
        tasks=inputs(); _,digest=bundle(tasks)
        return {"n":len(tasks),"models":MODELS,"blind_bundle_sha256":digest,"cost_planning":estimate_budget(),"official_runs_launched":0}
    require(args.go,"Live work or unsealing requires --go")
    if args.action=="score":
        return score()
    c=client()
    if args.action=="run":
        require(args.budget_usd is not None and args.budget_usd >= estimate_budget()["initial_monitored_allowance_estimate"],
                "Allowance below the historical-use estimate plus the pending-call and runtime reserves")
        selection,tasks=freeze_run(c,args.checkpoint,args.training_run,args.budget_usd)
        benches={m:register(c,m,selection,tasks) for m in ("decision","generative")}
        try:
            for model in MODELS:
                print(model,launch(c,model,benches[kind(model)],selection),flush=True)
        except Exception:
            stop_existing(c)
            raise
    else:
        tasks=inputs();selection=read(STATE/"selected.json")
    with lock(STATE/"monitor-lock"):
        watch(c,selection,tasks)
    return {"status":"complete","predictions":"sealed from answers; score is a separate explicit command"}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
