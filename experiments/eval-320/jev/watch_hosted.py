"""Resume only already-frozen Jev evaluations, verify every return, and stop on a fault."""
import subprocess
import sys
import time
from pathlib import Path
from hosted import STATE, MODEL, read, shared

program=Path(__file__).with_name("hosted.py")

def cmd(phase,action):
    subprocess.run([sys.executable,"-u",str(program),phase,action],check=True)

def watch(phase):
    scope=STATE/phase
    while not (scope/"launch.json").is_file() or not read(scope/"launch.json").get("run_id"):
        time.sleep(5)
    rid=read(scope/"launch.json")["run_id"]
    polls_lost=0
    while True:
        try:
            cmd(phase,"collect")
        except subprocess.CalledProcessError:
            polls_lost+=1
            if polls_lost>=3:
                raise
            time.sleep(10)
            continue
        polls_lost=0
        state=read(scope/"progress.json")
        posted=state["posted_usd"] or 0
        if phase=="remainder":
            posted+=read(STATE/"probe/progress.json")["posted_usd"] or 0
        if posted>=1.90 and state["pending"]>0 and state["status"] not in shared.TERMINAL:
            shared.client().evals.runs.cancel(rid)
            raise ValueError("Stopped at budget reserve")
        if state["failures"]:
            if state["status"] not in shared.TERMINAL:
                shared.client().evals.runs.cancel(rid)
            raise ValueError("An image or transport failed verification")
        if state["status"] in shared.TERMINAL:
            cmd(phase,"finish")
            return
        time.sleep(15)

if __name__=="__main__":
    with shared.lock(STATE/"watcher"):
        watch("probe")
        if not read(STATE/"probe/gate.json")["passed"]:
            raise ValueError("Probe exceeded price gate")
        cmd("remainder","launch")
        watch("remainder")
