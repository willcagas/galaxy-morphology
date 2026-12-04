"""Local verification on synthetic cases and already-recorded development messages only."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import final_run as f
from blind import run
from stats import paired,score_predictions


@pytest.mark.skipif(not (f.HERE / "images").is_dir() or not (f.ROOT / "runner/state").is_dir(),
                    reason="uses the saved JPEGs and private cost records from the original run")
def test_blind_archive_and_sdk_task_shape():
    from trajectory import BenchmarkSpec,TaskSpec
    from trajectory.lib import DockerfileBuild
    tasks=f.inputs()
    files,_=f.bundle(tasks)
    assert len(tasks)==256 and len(files)==260
    assert not any("sealed" in x or "answers" in x for x in files)
    assert set(json.loads(files["tasks.json"])[list(tasks)[0]])=={"id","image","sha256","pixels_sha256"}
    for mode in ("decision","generative"):
        spec=BenchmarkSpec(name="local",benchmark_type=mode,runtime=DockerfileBuild("Dockerfile"),
                           tasks=[TaskSpec(name=k,split="test",run_command="python /app/blind.py",
                                   env_resources={"cpus":.25,"memory_mb":256},env_vars={"GALAXY_CASE":k,"GALAXY_MODE":mode}) for k in tasks])
        assert len(spec.tasks)==256
    estimate=f.estimate_budget()
    assert estimate["initial_monitored_allowance_estimate"]>estimate["historical_frontier_256_token_estimate"]


def test_native_blind_roundtrip_and_stable_choice_order():
    blob=b"synthetic"
    c=MagicMock()
    c.trajectories.create.return_value=NS(tid="t")
    c.post.return_value=NS(artifact_id="art1")
    probs={k:int(k=="B") for k in f.LETTERS}
    result=NS(probabilities=[NS(value=k,probability=v) for k,v in probs.items()],choice="B",usage=None)
    c.decisions.create.return_value=NS(result=result,model=f.QWEN)
    assert run(c,{"id":"h-x","sha256":f.sha(blob)},blob,"decision")=="ENV_DONE"
    kwargs=c.decisions.create.call_args.kwargs
    assert kwargs["questions"][0]["choices"]==[{"value":k} for k in "ABCDEFGH"]
    rewards=c.trajectories.log_reward.call_args.kwargs
    assert rewards["name"]=="prediction_returned"
    logged=json.loads(rewards["explanation"])
    assert "label" not in logged and "letter" not in logged
    d={"choices":[dict(value=k,probability=v) for k,v in probs.items()],"selected_choice":"B","has_request_order":True}
    step={"messages":[{"role":"system","content":"","tool_calls":"[]"},{"role":"user","content":kwargs["input"]}],
          "has_error":False,"decision":d}
    detail={"termination_reason":"ENV_DONE"}
    assert f.verify_prediction("candidate",logged,detail,[step])==("B","art1")
    d["choices"].reverse()
    with pytest.raises(ValueError,match="order"):
        f.verify_prediction("candidate",logged,detail,[step])


@pytest.mark.parametrize("model",["astra","opus"])
@pytest.mark.skipif(not (f.ROOT / "runner/state/probe").is_dir(), reason="requires archived model responses")
def test_remote_record_schema_on_real_development_capture_only(model):
    directory=f.ROOT/"runner/state/probe"/model
    development=json.loads((directory/"results.json").read_text())[0]
    sample=json.loads((directory/"raw"/(development["trajectory_id"]+".json")).read_text())
    logged={**development,"mode":"generative","model":f.MODELS[model]}
    result,artifact=f.verify_prediction(model,logged,sample["detail"],sample["steps"])
    assert result==f.LETTERS[f.LABELS.index(development["prediction"])]
    assert artifact.startswith("art_")
    sample["steps"][0]["messages"].append({"role":"system","content":"Different context"})
    with pytest.raises(ValueError,match="context"):
        f.verify_prediction(model,logged,sample["detail"],sample["steps"])


def test_launch_is_idempotent(tmp_path,monkeypatch):
    monkeypatch.setattr(f,"STATE",tmp_path)
    c=MagicMock(); c.evals.list_options.return_value=NS(models=[NS(base_model_slug=f.QWEN,options={})])
    c.evals.create.return_value=NS(eval_run_id="evr-one")
    selection={"settings":{"candidate":{}},"checkpoint":"cpt-test","digest":"abc"}
    assert f.launch(c,"candidate","bm-test",selection)=="evr-one"
    assert f.launch(c,"candidate","bm-test",selection)=="evr-one"
    assert c.evals.create.call_count==1
    assert c.evals.create.call_args.kwargs["parent_checkpoint_id"]=="cpt-test"
    with pytest.raises(ValueError,match="differs"):
        f.launch(c,"candidate","bm-test",{**selection,"checkpoint":"cpt-other"})


def test_unequal_checkpoint_rejected_and_missing_predictions_keep_key_shut(tmp_path,monkeypatch):
    request={"bench_id":"bm-1","base_model_slug":f.QWEN,"options":{},"parent_checkpoint_id":"cpt-first"}
    with pytest.raises(ValueError,match="checkpoint"):
        f.validate_run({"agent_id":f.PID,**{**request,"parent_checkpoint_id":None}},request)
    monkeypatch.setattr(f,"STATE",tmp_path)
    with pytest.raises(FileNotFoundError):
        f.score()
    assert not (tmp_path/"paired-scores.json").exists()


def test_stat_tests_on_synthetic_predictions_only():
    out=paired([True]*8,[False]*8)
    assert out["only_qwen"]==8 and out["only_opponent"]==0 and out["exact_two_sided_p"]==2/256
    assert out["paired_bootstrap_95_pp"]==[100.,100.]
    assert paired([True,False],[True,False])["exact_two_sided_p"]==1.
    keys=[str(i) for i in range(8)]
    good={k:"A" for k in keys};bad={k:None for k in keys}
    data=score_predictions(good,{"candidate":good,"astra":bad,"opus":bad,"base":bad})
    assert data["comparisons"]["astra"]["confirmed_superiority"]
    assert data["comparisons"]["opus"]["confirmed_superiority"]
    data=score_predictions(good,{"candidate":good,"astra":good,"opus":bad,"base":bad})
    assert not data["comparisons"]["opus"]["confirmatory_eligible"]
    assert not data["comparisons"]["base"]["confirmed_superiority"]
    with pytest.raises(ValueError):
        score_predictions(good,{"candidate":good,"astra":bad,"opus":{},"base":bad})


def test_only_demonstrably_preinference_timeouts_are_recoverable():
    technical=dict(termination_reason="TIMEOUT",trajectory_id="t0",task_id="k0",status="completed",num_steps=0)
    detail={**technical,"steps":[],"reward_components":[],"model_id":None,"trace_id":None}
    assert f.zero_call_timeout(technical,detail,[])
    assert not f.zero_call_timeout(technical,detail,[{"decision":{"selected_choice":"H"}}])
    for key,value in [("termination_reason","TRUNCATION"),("termination_reason","ENV_DONE"),("model_id","Qwen/Qwen3.5-4B"),
                       ("trace_id","trace1"),("num_steps",1),("reward",0),("reward_components",[{"value":0}]),("task_id","k2")]:
        assert not f.zero_call_timeout(technical,{**detail,key:value},[])


@pytest.mark.skipif(not (f.ROOT / "training/state/technical").is_dir(), reason="requires archived timeout traces")
def test_real_development_empty_traces_match_recovery_signature():
    paths=list((f.ROOT/"training/state/technical").glob("*.json"))
    assert len(paths)>=6
    for path in paths[:6]:
        r=json.loads(path.read_text());assert f.zero_call_timeout(r["meta"],r["detail"],r["steps"])


def test_exact_id_recovery_keeps_wrong_and_truncated_answers():
    tasks={k:{} for k in "abc"}
    receipt={"source_ids":list(tasks),"requested":3,"returned":2,"zero_call":["c"],
             "missing":[],"other_failure":[],"status":"completed"}
    allowed=f.recovery_ids(tasks,receipt)
    assert allowed==["c"]
    primary=[{"id":"a","prediction":None,"finish_reason":"length"},{"id":"b","prediction":"G"}]
    complete=f.merge_records(tasks,primary,allowed,[{"id":"c","prediction":"B"}])
    assert complete[:2]==primary and len(complete)==3
    with pytest.raises(ValueError,match="duplicates"):
        f.merge_records(tasks,primary,allowed,[{"id":"b","prediction":"A"}])
    assert f.recovery_ids(tasks,{**receipt,"missing":["c"],"zero_call":[]}) is None


def test_second_zero_call_leaves_incomplete_and_preserves_successful_peer(tmp_path,monkeypatch):
    monkeypatch.setattr(f,"STATE",tmp_path)
    cases={"x":{},"y":{}}
    sel={"checkpoint":"cpt-good"}
    def attempt(scope,requested,answers,zero):
        f.save(scope/"attempt-results.json",answers)
        f.save(scope/"attempt-receipt.json",{"source_ids":requested,"requested":len(requested),"returned":len(answers),
               "zero_call":zero,"other_failure":[],"missing":[],"status":"completed","run_id":"evr-"+scope.name,
               "result_sha256":f.sha((scope/"attempt-results.json").read_bytes())})
    attempt(tmp_path/"candidate",["x","y"],[{"id":"x","prediction":"H"}],["y"])
    attempt(tmp_path/"repair-candidate",["y"],[],["y"])
    assert not f.publish_results("candidate",cases,sel)
    assert not (tmp_path/"candidate/receipt.json").exists()
    attempt(tmp_path/"astra",["x","y"],[{"id":"x","prediction":None},{"id":"y","prediction":"G"}],[])
    assert f.publish_results("astra",cases,sel)
    assert f.read(tmp_path/"astra/receipt.json")["count"]==2
    assert (tmp_path/"candidate/attempt-results.json").exists()


def test_recovery_launch_idempotency_and_unchanged_inference(tmp_path,monkeypatch):
    monkeypatch.setattr(f,"STATE",tmp_path)
    c=MagicMock()
    opts={k:NS(min=None,max=None,choices=None) for k in f.QWEN_OPTIONS}
    c.evals.list_options.return_value=NS(models=[NS(base_model_slug=f.QWEN,options=opts)])
    c.evals.create.return_value=NS(eval_run_id="evr-fix")
    select={"settings":{"candidate":dict(f.QWEN_OPTIONS)},"checkpoint":"cpt-frozen","digest":"xyz"}
    assert f.launch(c,"candidate","bm-subset",select,repair_count=2)=="evr-fix"
    assert f.launch(c,"candidate","bm-subset",select,repair_count=2)=="evr-fix"
    req=c.evals.create.call_args.kwargs
    assert c.evals.create.call_count==1 and req["parent_checkpoint_id"]=="cpt-frozen"
    assert req["options"]=={**f.QWEN_OPTIONS,"val_max_concurrent_trajectories":2,"trajectory_timeout_seconds":900}
    assert "repair-candidate" in req["idempotency_key"]
