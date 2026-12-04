"""Local, read-only audit. No answers are opened until all 320 completion flags are present."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
import timeout202

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
sys.path.insert(0, str(PANEL))
import score as original
sys.path.insert(0, str(PANEL.parent / "runner"))
from harness import LABELS, prediction

N = 320
SHA_MANIFEST = "d1e89eb03f764664431675779995a8784ba8c47f12ee79d71f9608cb3b57818a"
SHA_ORIGINAL = "31a66e807f6a454a5773d31839486676d6b785a0ae5341e45655a7d1b8511f41"
SHA_HARNESS = "40fe707c330645bd41098fffd101777abbf61ff2e2ce53b302b4afdb1627f432"
SHA_FIRST_TWO = ["b149d17685490a2be478c4b80c1b0740841ad7c8d9834efadcc87c62d339c260",
                 "322a31c5647b8f40b4095c0f2b877f3451e312e3bd9c6526c6cc9f753f45576d"]
MODEL = "gemini-4-carbon"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def completed_header(path):
    # The collector stores the boolean on its own line, ahead of any Google response.
    with path.open("rb") as stream:
        for _, line in zip(range(8), stream):
            if line.lstrip().startswith(b'"complete":'):
                return line.rstrip().rstrip(b",").endswith(b": true")
    return False


def audit():
    read, sha = original.read, original.digest
    expected = original.read_lines(PANEL / "inputs.jsonl")
    tasks = original.rows_by_id(expected)
    replies = HERE / "replies"
    paths = [replies / (r["id"] + ".json") for r in expected]
    if set(paths) != set(replies.glob("*.json")) or not all(completed_header(p) for p in paths):
        raise SystemExit("Waiting for 320 complete receipts. No answers or labels opened.")
    freeze = read(HERE / "freeze.json")
    amended = read(HERE / "recovery/authorized-retry.json")
    require(sha(HERE / "freeze.json") == amended["original_freeze_sha256"] == SHA_ORIGINAL, "Original freeze changed")
    second = HERE / "recovery/authorized-retry-202.json"
    first_collector = HERE / ("recovery/evaluate-before-timeout-202.py.txt" if second.exists() else "evaluate.py")
    require(sha(HERE / "recovery/evaluate-before-retry.py.txt") == freeze["runner"]
            and sha(first_collector) == amended["runner"], "Original or resumed collector changed")
    require(sha(PANEL / "inputs.jsonl") == freeze["manifest"] == amended["manifest"] == SHA_MANIFEST
            and sha(PANEL.parent / "runner/harness.py") == freeze["prompt_and_parser"] == SHA_HARNESS
            and sha(HERE / "protocol.md") == freeze["protocol"] == amended["protocol"], "Input or prompt provenance changed")
    require(freeze["model"] == amended["model"] == MODEL and freeze["max_output"] == amended["max_output"] == 8192
            and freeze["cap_microdollars"] == amended["cap_microdollars"] == 5_000_000, "Run settings changed")
    archive = HERE / "recovery" / (expected[2]["id"] + "-attempt-1.json")
    original_third = read(archive)
    reserve = 180224
    require(amended["single_additional_attempt_for"] == expected[2]["id"]
            and sha(archive) == amended["prior_receipt_sha256"]
            and original_third["reserved"] == amended["prior_cost_upper_bound_microdollars"] == reserve
            and all(sha(path) == digest for path, digest in zip(paths[:2], SHA_FIRST_TWO)),
            "Interrupted request or preserved original answers changed")
    retry_indices = {2}
    if second.exists():
        fp = {**freeze, "runner": sha(HERE / "evaluate.py")}
        reference = timeout202.inspect(HERE, expected, fp)
        late_archive = HERE / "recovery" / (timeout202.ID + "-attempt-1.json")
        require(read(second) == reference and sha(late_archive) == timeout202.RECEIPT
                and read(late_archive) == {"id": expected[201]["id"], "sha256": expected[201]["sha256"],
                                            "model": MODEL, "reserved": reserve, "complete": False},
                "Second retry or preserved interruption changed")
        retry_indices.add(201)
    reserve *= len(retry_indices)
    require(sha(PANEL / "sealed/answers.jsonl") == read(PANEL / "freeze.json")["sealed_key_sha256"],
            "Official labels changed")
    keys = original.rows_by_id(original.read_lines(PANEL / "sealed/answers.jsonl"))
    require(set(keys) == set(tasks), "Different galaxy IDs")
    candidate = original.verified_predictions("candidate", tasks)
    for model in ("astra", "opus"):
        config = read(PANEL / "run-state" / model / "launch.json")["request"]["options"]
        require(config["reasoning_effort"] == "medium" and config["temperature"] == 0
                and config["image_max_pixels"] == 224**2 and config["max_output_tokens_per_turn"] == 8192
                and config["val_trajectories_per_task"] == 1, "Earlier comparator configuration differs")

    qwen_ok, carbon_ok = [], []
    finish = Counter()
    usage = Counter()
    response_ids = []
    for index, (path, row) in enumerate(zip(paths, expected, strict=True)):
        key = row["id"]
        photo = PANEL / row["image"]
        rr = read(path)
        require(row["sha256"] == sha(photo) == rr["sha256"], f"Changed JPEG: {key}")
        with Image.open(photo) as img:
            require(img.size == (224,224) and hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() == row["pixels_sha256"],
                    f"Unexpected pixels: {key}")
        require(rr["id"] == key and rr["complete"] is True and rr["model"] == MODEL
                and rr.get("attempt", 1) == (2 if index in retry_indices else 1), f"Unexpected attempt: {key}")
        raw = rr["response"]
        meta = raw["usageMetadata"]
        require(raw["modelVersion"] == MODEL and meta["serviceTier"] == "standard", f"Wrong model or service: {key}")
        if raw.get("responseId"):
            response_ids.append(raw["responseId"])
        choices = raw.get("candidates", [])
        require(len(choices) == 1 or (not choices and raw.get("promptFeedback", {}).get("blockReason")),
                f"Missing response or refusal: {key}")
        answer = choices[0] if choices else {}
        reason = answer.get("finishReason")
        finish[reason or "BLOCKED"] += 1
        parts = answer.get("content", {}).get("parts", [])
        require(all("functionCall" not in part and "executableCode" not in part and "codeExecutionResult" not in part
                    for part in parts), f"Unexpected tool output: {key}")
        visible = "".join(p.get("text","") for p in parts if not p.get("thought"))
        label = prediction(visible) if reason == "STOP" else None
        letter = "ABCDEFGH"[LABELS.index(label)] if label is not None else None
        require(rr.get("letter") == letter and rr.get("finish_reason") == reason, f"Raw and parsed response mismatch: {key}")
        input_n, output_n = meta["promptTokenCount"], meta["totalTokenCount"] - meta["promptTokenCount"]
        thinking_n, answer_n = meta.get("thoughtsTokenCount",0), meta.get("candidatesTokenCount",0)
        priced_output = max(output_n, thinking_n + answer_n)
        require(0 < input_n <= 4096 and 0 <= priced_output <= 8192, f"Unexpected token count: {key}")
        require(rr["microdollars"] == 4 * input_n + 20 * priced_output, f"Cost mismatch: {key}")
        usage.update({"input_tokens":input_n, "priced_output_tokens":priced_output, "thinking_tokens":thinking_n,
                      "microdollars":rr["microdollars"]})
        target = keys[key]["letter"]
        require(target in "ABCDEFGH", "Unrecognized gold label")
        qwen_ok.append(candidate[key] == target)
        carbon_ok.append(letter == target)
    require(len(response_ids) == len(set(response_ids)), "Duplicate Google response ID")
    require(usage["microdollars"] + reserve <= 5_000_000, "Cost bound exceeded")
    result = original.paired(qwen_ok, carbon_ok)
    if (HERE / "scores.json").exists():
        official = read(HERE / "scores.json")
        require(official["blind_retry_count"] == len(retry_indices)
                and official["unmetered_original_request_upper_bound_usd"] == reserve / 1e6,
                "Retry count or reserve differs")
        require(official["paired"] == result and official["qwen"] == sum(qwen_ok)
                and official["carbon"] == sum(carbon_ok), "Independent scoring and collector disagree")
    return {"n":N, "qwen_correct":sum(qwen_ok), "carbon_correct":sum(carbon_ok),
            "paired":result, "service_tier":"standard", "reasoning_requested":"medium",
            "completion_reasons":dict(finish), "google_response_ids_available":len(response_ids),
            "blind_retry_count":len(retry_indices), "usage":dict(usage), "unmetered_original_request_reserve_usd":reserve / 1e6,
            "model_usage_usd":usage["microdollars"] / 1e6,
            "maximum_including_interruption_usd":(usage["microdollars"] + reserve) / 1e6}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
