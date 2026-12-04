"""Publish the blind Jev image tasks and run the 3 + 317 disjoint evaluations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
PROJECT = PANEL.parent
sys.path.insert(0, str(PROJECT / "official-check"))
import final_run as shared

STATE = HERE / "trajectory"
MODEL = "typesafe/jev-1.14"
MANIFEST_HASH = "acf506c34bbc61ee147d224512f0d83aef7c7baed1ce79b06e47a41377aaa696"
FROZEN_SOURCE_HASH = "5481e4e0fd4df695b18255557a76b336277d5457ae066d100ad5e514fecaf7c2"
OPTIONS = {"image_max_pixels": 280 * 280, "trajectory_timeout_seconds": 900,
           "val_trajectories_per_task": 1, "val_max_concurrent_trajectories": 6}
RUNTIME = b"FROM python:3.12-slim\nWORKDIR /app\nRUN pip install --no-cache-dir trajectory-sdk==0.11.5\nCOPY harness.py blind.py tasks.json /app/\nCOPY images/ /app/images/\n"
read, save, sha, require = shared.read, shared.save, shared.sha, shared.require

def freeze(phase):
    manifest_file = HERE / "padded-manifest.jsonl"
    require(sha(manifest_file.read_bytes()) == MANIFEST_HASH, "Padding manifest changed")
    originals = {r["id"]:r for r in shared.stream_jsonl(PANEL/"inputs.jsonl")}
    require(sha((PANEL/"inputs.jsonl").read_bytes()) == read(PANEL/"freeze.json")["public_manifest_sha256"],
            "Original frozen cohort changed")
    rows = sorted(shared.stream_jsonl(manifest_file), key=lambda r:r["id"])
    require(len(rows)==320 and set(originals)=={r["id"] for r in rows}, "Wrong frozen cohort")
    subset = rows[:3] if phase=="probe" else rows[3:]
    scope = STATE/phase
    target = scope/"bundle"
    target.mkdir(exist_ok=True,parents=True)
    original_selected = read(PANEL/"run-state/selected.json")
    require(original_selected["digest"]==FROZEN_SOURCE_HASH, "Wrong benchmark source")
    harness_path = PROJECT/"runner/harness.py"
    blind_path = PROJECT/"official-check/blind.py"
    # Match the released source against the originally uploaded bundle when available.
    frozen_dir = PANEL/"run-state/upload-files"
    for name,path in (("harness.py",harness_path),("blind.py",blind_path)):
        if (frozen_dir/name).is_file():
            require((frozen_dir/name).read_bytes()==path.read_bytes(),f"Original {name} changed")
    files={"Dockerfile":RUNTIME,"harness.py":harness_path.read_bytes()}
    blind=blind_path.read_bytes()
    require(blind.count(b'"image/jpeg"')==1, "Unexpected reference harness")
    files["blind.py"]=blind.replace(b'"image/jpeg"',b'"image/png"')
    tasks={}
    names=set(files)
    for row in subset:
        key=row["id"]
        source=originals[key]
        require(row["source_sha256"]==source["sha256"] and row["source_pixels_sha256"]==source["pixels_sha256"],
                "Original photo hash changed")
        image_key=f"images/{key}.png"
        photo=HERE/row["image"]
        require(sha(photo.read_bytes())==row["sha256"], "Padding pixels or encoding changed")
        dest=target/image_key
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            os.link(photo,dest)
        require(sha(dest.read_bytes())==row["sha256"], "Stale bundle image")
        names.add(image_key)
        tasks[key]={"id":key,"sha256":row["sha256"],"image":image_key,"pixels_sha256":row["pixels_sha256"]}
    files["tasks.json"]=json.dumps(tasks,sort_keys=True).encode()
    names.update(files)
    for name,b in files.items():
        p=target/name
        if p.exists():
            require(p.read_bytes()==b, "Bundle text changed")
        else:
            p.write_bytes(b)
    require({str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}==names,"Unexpected bundle material")
    hashes={str(p.relative_to(target)):sha(p.read_bytes()) for p in target.rglob("*") if p.is_file()}
    digest=sha(json.dumps(hashes,sort_keys=True).encode())
    plan={"phase":phase,"digest":digest,"ids":list(tasks),"manifest_sha256":MANIFEST_HASH,
          "source_digest":FROZEN_SOURCE_HASH,"model":MODEL,"prompt_sha256":sha(shared.PROMPT.encode()),
          "request_questions":[shared.__dict__["LETTERS"]],"image_dimensions":[280,280],"image_border_px":28,
          "options":OPTIONS,"budget_usd_total":2,"selector":"sorted blind ID, first three then remaining 317"}
    if (scope/"freeze.json").exists():
        require(read(scope/"freeze.json")==plan,"Prior freeze changed")
    else:
        save(scope/"freeze.json",plan)
    return scope,tasks,digest

def publish(c,scope,tasks,digest):
    from trajectory import BenchmarkSpec,TaskSpec
    from trajectory.lib import DockerfileBuild,get_operation,start_push
    p=scope/"upload.json"
    state=read(p) if p.exists() else {"digest":digest}
    require(state["digest"]==digest,"Upload snapshot changed")
    if not state.get("bench_id"):
        if not state.get("operation_id"):
            spec=BenchmarkSpec(name=f"Galaxy Zoo Jev frozen 320 {scope.name} {digest[:7]}",benchmark_type="decision",
                    description=f"Blind Jev morphology evaluation, {len(tasks)} held-out images, black edge padding. No truth labels or training.",
                    runtime=DockerfileBuild("Dockerfile"),tasks=[TaskSpec(name=key,split="test",
                    run_command="python /app/blind.py",env_resources={"cpus":.25,"memory_mb":256},
                    env_vars={"GALAXY_CASE":key,"GALAXY_MODE":"decision"}) for key in tasks])
            op=start_push(c,spec,agent_id=shared.PID,root=scope/"bundle",build_images=True,
                    idempotency_key=f"galaxy-jev-{scope.name}-{digest}")
            state["operation_id"]=op.id
            save(p,state)
            print("Published build",scope.name,op.id,flush=True)
        else:
            op=get_operation(c,state["operation_id"])
        state["bench_id"]=op.result(timeout=1200).status.bench_id
        save(p,state)
    bid=state["bench_id"]
    require(c.specs.retrieve_readiness(bid).ready,"Build not ready")
    spec=shared.dump(c.specs.retrieve(bid))
    require(spec["agent_id"]==shared.PID and spec["benchmark_type"]=="decision","Wrong eval project/type")
    mapping=shared.remote_tasks(c,bid,tasks)
    save(scope/"mapping.json",mapping)
    print("Ready",scope.name,bid,len(mapping),flush=True)
    return bid

def launch(c,scope,bid,digest,tasks):
    if scope.name=="remainder":
        gate=read(STATE/"probe/gate.json")
        require(gate["verified"]==3 and gate["expected_total_usd"]<=2 and gate["passed"],"Three-image price/verification gate is pending")
    name=f"Jev baseline frozen galaxies {scope.name} {digest[:7]}"
    req={"bench_id":bid,"base_model_slug":MODEL,"task_split":"test","options":OPTIONS,"display_name":name}
    p=scope/"launch.json"
    key=f"galaxy320-jev-{scope.name}-{digest}"
    base={"idempotency_key":key,"request":req}
    if p.exists():
        prior=read(p)
        require(prior["request"]==req and prior["idempotency_key"]==key,"Launch request changed")
        if prior.get("run_id"):
            return prior["run_id"]
    cat=c.evals.list_models()
    row=next(shared.dump(m) for m in cat.items if m.base_model_slug==MODEL)
    require(row["supports_decisions"] and "image" in row["input_modalities"] and row["pricing"]["output"]==0 and row["pricing"]["input"]<=0.055,"Unexpected hosted catalog")
    save(scope/"model.json",row)
    opts=next(m.options for m in c.evals.list_options(bench_id=bid,base_model_slug=MODEL).models if m.base_model_slug==MODEL)
    for k,v in OPTIONS.items():
        o=opts[k]
        require((o.min is None or o.min<=v) and (o.max is None or o.max>=v) and (not o.choices or v in o.choices),f"Unsupported {k}={v}")
    prior=[r for r in c.evals.runs.list(bid,base_model_slug=MODEL) if r.display_name==name]
    require(len(prior)<=1,"Ambiguous prior run")
    save(p,base)
    rid=prior[0].eval_run_id if prior else c.evals.create(**req,idempotency_key=key).eval_run_id
    save(p,{**base,"run_id":rid})
    print("Launched",scope.name,rid,len(tasks),flush=True)
    return rid

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=["probe","remainder"])
    cli.add_argument("action",choices=["freeze","publish","launch","status","collect","finish"])
    args=cli.parse_args()
    with shared.lock(STATE/args.phase/"locks"):
        scope,tasks,digest=freeze(args.phase)
        if args.action=="freeze":
            print(args.phase,len(tasks),digest);return
        c=shared.client()
        if args.action in ("publish","launch"):
            bid=publish(c,scope,tasks,digest)
            if args.action=="launch":
                print(launch(c,scope,bid,digest,tasks),flush=True)
            return
        record=read(scope/"launch.json")
        run=shared.dump(c.evals.runs.retrieve(record["run_id"]))
        shared.validate_run(run,record["request"],len(tasks))
        costs=[x for x in shared.dump(c.billing.list_run_costs(limit=50,offset=0,sort="launch_at",order="desc"))["items"] if x["run_id"]==record["run_id"]]
        posted=costs[0]["cents"]/100 if costs else None
        print("Status",run["status"],run.get("progress",{}), "Posted USD",posted,flush=True)
        if args.action=="status":
            return
        from collect_hosted import collect
        result=collect(c,record["run_id"],read(scope/"mapping.json"))
        print("Verified",result["count"],"failed",len(result["failures"]),"pending",result["pending"],"tokens",result["prompt_tokens"],flush=True)
        save(scope/"progress.json",{"run_id":record["run_id"],**result,"posted_usd":posted})
        if args.action=="finish":
            require(result["count"]==len(tasks) and not result["failures"] and run["status"] in ("completed","succeeded"),"Incomplete run")
            if args.phase=="probe":
                projected_tokens=result["prompt_tokens"]*.0546e-6*320/3
                # The prior 320-photo decision eval bounds observed runtime; 60 cents reserve to account for overhead.
                hist=read(PANEL/"run-state/primary-spend.json")
                ref=read(PANEL/"run-state/candidate/launch.json")["run_id"]
                old_cost=hist[ref] if ref in hist else .60
                total=max(.60,old_cost)+projected_tokens+.60
                if posted is not None:
                    total=max(total,posted*320/3)
                save(scope/"gate.json",{"passed":total<=2,"verified":3,"expected_total_usd":total,"projected_token_usd":projected_tokens,
                        "posted_usd":posted,"historical_qwen_total_usd":old_cost})
                print("Projected total with reserve",round(total,3),flush=True)
            else:
                ids=sorted(row["id"] for row in shared.stream_jsonl(HERE/"padded-manifest.jsonl"))
                runs=[read(STATE/p/"progress.json") for p in ("probe","remainder")]
                posted=[run["posted_usd"] for run in runs]
                receipt={"count":len(ids),"model":MODEL,"eval_run_ids":[read(STATE/p/"launch.json")["run_id"] for p in ("probe","remainder")],
                    "results_digest_sha256":sha(b"".join((HERE/"results"/(i+".json")).read_bytes() for i in ids)),
                    "posted_usd":sum(posted) if all(amount is not None for amount in posted) else None,
                    "posted_usd_by_run":{record["run_id"]:record["posted_usd"] for record in runs},
                    "input_tokens":sum(record["prompt_tokens"] for record in runs),
                    "output_tokens":sum(record["completion_tokens"] for record in runs),
                    "input_usd_per_million":0.0546,
                    "estimated_inference_usd":sum(record["prompt_tokens"] for record in runs)*.0546e-6,
                    "manifest_sha256":MANIFEST_HASH,"source_digest":FROZEN_SOURCE_HASH}
                save(STATE/"receipt.json",receipt)
if __name__=="__main__":
    main()
