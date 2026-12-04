"""Run the prospectively specified, cost-limited Carbon follow-up."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import requests
import timeout202

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
GALAXIES = PANEL.parent
sys.path.insert(0, str(GALAXIES / "runner"))
from harness import LABELS, PROMPT, prediction

MODEL = "gemini-4-carbon"
CAP = 8192
BUDGET = 5_000_000  # microdollars throughout
INPUT_RATE = 4
OUTPUT_RATE = 20
ALLOWANCE = BUDGET - 100_000
RESERVE = 4096 * INPUT_RATE + CAP * OUTPUT_RATE
HELPER_HASH = "40fe707c330645bd41098fffd101777abbf61ff2e2ce53b302b4afdb1627f432"
MANIFEST_HASH = "d1e89eb03f764664431675779995a8784ba8c47f12ee79d71f9608cb3b57818a"
ORIGINAL_FREEZE = "31a66e807f6a454a5773d31839486676d6b785a0ae5341e45655a7d1b8511f41"
RETRY_ID = "h-d4c824a6444f1299"
INTERRUPTED_RECEIPT = "0839d5e6c33773f935194b35d60bc4598e8c0ac8121ebabd99240045556c4e72"
PRESERVED_FIRST_TWO = {
    "h-31d8217ee611c3d5": "b149d17685490a2be478c4b80c1b0740841ad7c8d9834efadcc87c62d339c260",
    "h-742182db32de4ceb": "322a31c5647b8f40b4095c0f2b877f3451e312e3bd9c6526c6cc9f753f45576d",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def inputs():
    manifest = PANEL / "inputs.jsonl"
    if sha(manifest) != MANIFEST_HASH or sha(GALAXIES / "runner/harness.py") != HELPER_HASH:
        raise ValueError("Manifest, prompt or parser changed")
    rows = records(manifest)
    if len(rows) != 320 or len({r["id"] for r in rows}) != 320:
        raise ValueError("Missing or duplicate photos")
    for r in rows:
        if (set(r) != {"id","sha256","pixels_sha256","image"}
                or r["image"] != f'images/{r["id"]}.jpg'
                or sha(PANEL / r["image"]) != r["sha256"]):
            raise ValueError("Unexpected image data or provenance")
    return rows


class Google:
    def __init__(self):
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.creds = None
        if self.key:
            self.model_url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}"
            self.route = "Google Gemini Developer API"
        else:
            from google.oauth2.credentials import Credentials
            path = Path("~/.config/gcloud/application_default_credentials.json").expanduser()
            if not path.is_file():
                raise RuntimeError("Set a dedicated paid GEMINI_API_KEY or configure a billing-enabled Vertex project")
            self.creds = Credentials.from_authorized_user_file(
                str(path), scopes=["https://www.googleapis.com/auth/cloud-platform"])
            if not self.creds.quota_project_id:
                raise RuntimeError("No Google Cloud quota project configured")
            self.model_url = ("https://aiplatform.googleapis.com/v1/projects/"
                              + self.creds.quota_project_id + "/locations/global/publishers/google/models/" + MODEL)
            self.route = "Google Cloud Vertex AI"

    def headers(self):
        if self.key:
            return {"x-goog-api-key": self.key}
        from google.auth.transport.requests import Request
        if not self.creds.valid:
            self.creds.refresh(Request())
        return {"Authorization": "Bearer " + self.creds.token,
                "x-goog-user-project": self.creds.quota_project_id}

    def preflight(self):
        meta = self.model_url if self.key else "https://aiplatform.googleapis.com/v1/publishers/google/models/" + MODEL
        reply = requests.get(meta, headers=self.headers(), timeout=30, allow_redirects=False)
        if reply.status_code != 200:
            raise RuntimeError(f"Read-only model check: {failure(reply)}")
        body = reply.json()
        if MODEL not in str(body.get("name", "")):
            raise RuntimeError("Unexpected model metadata")


def failure(reply):
    try:
        error = reply.json().get("error", {})
        reasons = [str(d["reason"]) for d in error.get("details", []) if "reason" in d]
        return f"HTTP {reply.status_code} {error.get('status','')} {' '.join(reasons)}"
    except ValueError:
        return f"HTTP {reply.status_code}"


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def charge(usage):
    prompt = usage["promptTokenCount"]
    total = usage["totalTokenCount"]
    if not isinstance(prompt,int) or not isinstance(total,int) or prompt <= 0 or total < prompt:
        raise ValueError("Invalid usage metadata")
    out = max(total-prompt, usage.get("candidatesTokenCount",0) + usage.get("thoughtsTokenCount",0))
    return prompt*INPUT_RATE + out*OUTPUT_RATE


def prepare_authorized_retry(frozen, fingerprint, rows):
    """Archive only the exact interrupted third receipt under the run's exclusive lock."""
    store = HERE / "replies"
    archive = HERE / "recovery"
    previous = json.loads(frozen.read_bytes())
    source = archive / "evaluate-before-retry.py.txt"
    if (sha(frozen) != ORIGINAL_FREEZE or sha(source) != previous["runner"]
            or previous != {**fingerprint, "runner":previous["runner"]}):
        raise RuntimeError("The authorized retry applies only to the original frozen run.")
    if rows[2]["id"] != RETRY_ID or [r["id"] for r in rows[:2]] != list(PRESERVED_FIRST_TWO):
        raise RuntimeError("Retry or prior image IDs differ.")
    for key, digest in PRESERVED_FIRST_TWO.items():
        if sha(store / (key + ".json")) != digest:
            raise RuntimeError("An original completed receipt changed.")
    archived = archive / (RETRY_ID + "-attempt-1.json")
    current = store / (RETRY_ID + ".json")
    amendment = archive / "authorized-retry.json"
    record = {**fingerprint, "original_freeze_sha256":ORIGINAL_FREEZE,
              "single_additional_attempt_for":RETRY_ID, "prior_receipt_sha256":INTERRUPTED_RECEIPT,
              "prior_cost_upper_bound_microdollars": RESERVE,
              "authorization":"User approved one blind retry of the third image with its full original reserve inside $5."}
    if amendment.exists() and json.loads(amendment.read_bytes()) != record:
        raise RuntimeError("Retry implementation or settings changed after the amendment.")
    if not archived.exists():
        if not current.exists() or sha(current) != INTERRUPTED_RECEIPT:
            raise RuntimeError("Missing the exact original interrupted attempt.")
        current.rename(archived)
    if sha(archived) != INTERRUPTED_RECEIPT:
        raise RuntimeError("Archived interrupted receipt changed.")
    if current.exists() and json.loads(current.read_bytes()).get("attempt") != 2:
        raise RuntimeError("Unexpected extra receipt for the authorized retry.")
    if not amendment.exists():
        save(amendment, record)
    return RESERVE


def analyze():
    sys.path.insert(0, str(GALAXIES / "official-check"))
    from stats import paired
    results = json.loads((PANEL / "run-state/candidate/results.json").read_text())
    qw = {r["id"]:r["prediction"] for r in results}
    labels = {r["id"]:r["letter"] for r in records(PANEL / "sealed/answers.jsonl")}
    candidates, competitors = [], []
    for row in inputs():
        key = row["id"]
        path = HERE / "replies" / (key + ".json")
        if not path.exists():
            raise ValueError("Incomplete Carbon run; withholding accuracy")
        r = json.loads(path.read_text())
        if not r.get("complete"):
            raise ValueError("Infrastructure failure; withholding accuracy")
        candidates.append(qw[key] == labels[key])
        competitors.append(r["letter"] == labels[key])
    result = dict(n=len(labels), qwen=sum(candidates), carbon=sum(competitors), paired=paired(candidates,competitors))
    if (HERE / "recovery/authorized-retry.json").exists():
        retries = 2 if (HERE / "recovery/authorized-retry-202.json").exists() else 1
        result["blind_retry_count"] = retries
        result["unmetered_original_request_upper_bound_usd"] = retries * RESERVE / 1e6
    save(HERE/"scores.json",result)
    print(json.dumps(result))


def execute(api, rows):
    store = HERE / "replies"
    store.mkdir(exist_ok=True)
    fingerprint = {"route":api.route, "model":MODEL, "manifest":MANIFEST_HASH, "prompt_and_parser":HELPER_HASH,
                   "protocol":sha(HERE/"protocol.md"), "runner":sha(Path(__file__)), "max_output":CAP,
                   "cap_microdollars":BUDGET}
    frozen = HERE/"freeze.json"
    prior_hold = 0
    if frozen.exists():
        if json.loads(frozen.read_bytes()) != fingerprint:
            if (HERE / "recovery/first-201-hashes.json").exists():
                # Validate the old recovery under its own immutable collector hash.
                previous = {**fingerprint, "runner": timeout202.PRIOR_RUNNER}
                prior_hold = prepare_authorized_retry(frozen, previous, rows)
                timeout202.stage(HERE, rows, fingerprint, save)
                prior_hold += RESERVE
            else:
                prior_hold = prepare_authorized_retry(frozen, fingerprint, rows)
    else:
        if any(store.glob("*.json")):
            raise RuntimeError("Existing receipts without a matching original freeze.")
        save(frozen, fingerprint)
    total = 0
    for n, row in enumerate(rows):
        key = row["id"]
        path = store / (key+".json")
        if path.exists():
            existing = json.loads(path.read_text())
            if not existing.get("complete"):
                raise RuntimeError("Prior request uncertain; unresolved reserve is retained. No retry.")
            total += existing["microdollars"]
            continue
        if n >= 8 and total * len(rows) + prior_hold * n > BUDGET * n:
            print(f"Paused on projected cost. {n} of {len(rows)} complete, ${total/1e6:.4f} metered.")
            return
        if prior_hold + total + RESERVE > ALLOWANCE:
            print(f"Stopped at budget guard. {n} complete, ${total/1e6:.4f} metered.")
            return
        payload = {"contents":[{"role":"user","parts":[
            {"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode((PANEL / row["image"]).read_bytes()).decode()}},
            {"text":PROMPT}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"MEDIUM"},
                                                   "maxOutputTokens":CAP, "candidateCount":1}}
        hdr = api.headers()
        receipt = {"id":key, "sha256":row["sha256"], "model":MODEL, "reserved":RESERVE, "complete":False}
        if (prior_hold and key == RETRY_ID) or (prior_hold == 2 * RESERVE and key == timeout202.ID):
            receipt["attempt"] = 2
        save(path,receipt)
        reply = requests.post(api.model_url+":generateContent", headers=hdr, json=payload,
                              timeout=(15,1800 if prior_hold == 2 * RESERVE else 600), allow_redirects=False)
        if reply.status_code != 200:
            receipt["error"] = failure(reply); save(path, receipt)
            raise RuntimeError(receipt["error"])
        body = reply.json()
        receipt["response"] = body
        save(path, receipt)
        if body.get("modelVersion") != MODEL:
            raise RuntimeError("Model version absent or changed. Raw reply saved for review.")
        if body.get("usageMetadata",{}).get("serviceTier") != "standard":
            raise RuntimeError("Standard service tier could not be verified. Raw reply saved for review.")
        cost = charge(body["usageMetadata"])
        items = body.get("candidates", [])
        if len(items) > 1:
            raise RuntimeError("Unexpected number of answers")
        answer = items[0] if items else {}
        reason = answer.get("finishReason")
        if not items and not body.get("promptFeedback",{}).get("blockReason"):
            raise RuntimeError("No candidate and no recorded refusal")
        parts = answer.get("content",{}).get("parts",[])
        output = "".join(p.get("text","") for p in parts if not p.get("thought"))
        label = prediction(output) if reason == "STOP" else None
        receipt.update(complete=True, letter=chr(65+LABELS.index(label)) if label is not None else None,
                       microdollars=cost, finish_reason=reason)
        save(path,receipt)
        total += cost
        if cost > RESERVE:
            raise RuntimeError("Google reported tokens above the reservation; halted")
        if n == 7 or (n+1) % 10 == 0:
            print(f"{n+1}/320 complete; ${total/1e6:.4f} metered.",flush=True)
    print(f"All {len(rows)} complete; ${total/1e6:.4f} metered. Run --score.")


def main():
    cli=argparse.ArgumentParser()
    flags=cli.add_mutually_exclusive_group()
    flags.add_argument("--go",action="store_true")
    flags.add_argument("--check-access",action="store_true")
    flags.add_argument("--score",action="store_true")
    args=cli.parse_args()
    rows=inputs()
    if args.score:
        analyze()
    elif args.go or args.check_access:
        api=Google(); api.preflight()
        print("Read-only model metadata check passed on",api.route,flush=True)
        if args.go:
            with (HERE/"run.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                execute(api,rows)
    else:
        print("Verified 320 JPEGs, original prompt and scorer. Carbon on medium; $5 maximum; no network calls.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, requests.RequestException) as error:
        raise SystemExit(str(error))
