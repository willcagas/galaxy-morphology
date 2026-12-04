"""Descriptive generation comparison after the primary 256-image test is scored."""
import hashlib
import json
import re
from pathlib import Path

from stats import paired

HERE = Path(__file__).resolve().parent


def historical():
    raw = (HERE / "sealed/author-gpt5.json").read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != "c31c0082019433c565798185dbbe95dd96cea3a0":
        raise ValueError("Source file checksum differs")
    # Original public file lacks the first opening brace in the detailed_results list.
    repaired, num = re.subn(r'("detailed_results"\s*:\s*\[\s*)("index"\s*:)',r'\1{\2',raw.decode(),count=1)
    rows = json.loads(repaired)["detailed_results"]
    by_asset = {Path(r["image_path"]).stem:r for r in rows}
    if num != 1 or len(rows) != len(by_asset) or len(rows) != 11082 or sum(r["true_label"] == r["predicted_label"] for r in rows) != 5510:
        raise ValueError("Author counts differ from published GPT-5 results")
    return by_asset


def compare(guesses_by_model):
    answers = [json.loads(s) for s in (HERE/"sealed/answers.jsonl").read_text().splitlines()]
    if any(len(guesses) != 256 or set(guesses) != {r["id"] for r in answers} for guesses in guesses_by_model.values()):
        raise ValueError("Complete matched predictions are required")
    old = historical()
    matched = [r for r in answers if r["source_asset_id"] in old]
    for r in matched:
        original = old[r["source_asset_id"]]
        if original["true_label"] != r["letter"] or original["index"] != r["source_test_index"]+1:
            raise ValueError("Published ID, label or row index differs")
    flags = [old[r["source_asset_id"]]["predicted_label"]==r["letter"] for r in matched]
    return {"n_shared":len(matched), "published_GPT5_unscored":len(answers)-len(matched), "GPT5_correct":sum(flags),
            "versus_gpt5":{m:paired([g[r["id"]]==r["letter"] for r in matched], flags) for m,g in guesses_by_model.items()}}
