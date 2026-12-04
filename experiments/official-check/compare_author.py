"""Join a completed official comparison to the released 38B predictions by asset ID."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_BLOB = "044dbbd583b085b3a2251b364eff329f58b1132d"


def parse(text):
    match = re.fullmatch(r"Answer: Based on the image information, option ([A-H]) is selected\.", text.strip())
    if match is None:
        raise ValueError("Unrecognized published answer format")
    return match.group(1)


def score(predictions):
    key = [json.loads(s) for s in (ROOT / "sealed/answers.jsonl").read_text().splitlines()]
    if len(key) != 256 or set(predictions) != {r["id"] for r in key} or any(v not in list("ABCDEFGH") for v in predictions.values()):
        raise ValueError("Expected a complete blind 256-case decision result")
    source = ROOT / "sealed/author-predictions.zip"
    blob = source.read_bytes()
    if hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest() != ARCHIVE_BLOB:
        raise ValueError("Author release checksum mismatch")
    records = {}
    with ZipFile(source) as archive, archive.open("InternVL2.5_38B_lora.jsonl") as stream:
        for line in stream:
            r = json.loads(line)
            asset = Path(r["images"][0]["path"]).stem
            if asset in records:
                raise ValueError("Duplicate published prediction")
            records[asset] = parse(r["labels"]), parse(r["response"])
    if len(records) != 11088 or sum(a == b for a,b in records.values()) != 9196:
        raise ValueError("Full author predictions differ from the published metric")
    ours, theirs = [], []
    for r in key:
        target, guess = records[r["source_asset_id"]]
        if target != r["letter"]:
            raise ValueError("Original asset ID and galaxy class disagree")
        ours.append(predictions[r["id"]] == target)
        theirs.append(guess == target)
    return {"comparison":"descriptive on the same 256 published-test images", "n":len(key),
            "qwen_correct":sum(ours),"astrosight_38b_correct":sum(theirs),
            "qwen_only":sum(a and not b for a,b in zip(ours,theirs)),
            "astrosight_only":sum(b and not a for a,b in zip(ours,theirs))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_map",type=Path,help="Complete dictionary of blind ID to predicted letter, after unsealing")
    print(json.dumps(score(json.loads(parser.parse_args().prediction_map.read_text())),indent=2))
