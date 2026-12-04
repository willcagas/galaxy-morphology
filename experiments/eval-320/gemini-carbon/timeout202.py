"""Local safeguards for a single blind retry of the timed-out 202nd photo."""
import hashlib
import json

ID = "h-c007f7bd5dbb2539"
APPROVAL = "Retry image 202 once and finish under $5."
RECEIPT = "3fd4ff8095f636eff5c811b99724e78f421edd855a9ddc6ae8e6d71bdfd74f74"
PRIOR_RUNNER = "2d71a2bc9afcdbb482442e9856ea8ad7fd03b1f9f8c78969ec3b4ad4020ca084"
PRIOR_AMENDMENT = "82464219dcb4c5277688439b4492d0381e5088cf940a5c96f51730d5d6ca48f7"
RECEIPT_LIST = "87276b63e05b852ae51f086b122affb1e1b2891c71d97833ca8ce08a6f3875b2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(root, rows, fingerprint):
    """Verify authorization, both prior freezes, and the byte identity of all 201 replies."""
    history = root / "recovery"
    approval = history / "approved-image-202.txt"
    check(approval.is_file() and approval.read_text().strip() == APPROVAL,
          "Image 202 requires explicit permission for one more Google request.")
    check(digest(history / "authorized-retry.json") == PRIOR_AMENDMENT
          and digest(history / "evaluate-before-timeout-202.py.txt") == PRIOR_RUNNER,
          "The first recovery or its frozen collector changed.")
    hash_list = history / "first-201-hashes.json"
    check(digest(hash_list) == RECEIPT_LIST, "The frozen list of 201 receipts changed.")
    hashes = json.loads(hash_list.read_bytes())
    check([r["id"] for r in rows[:201]] == list(hashes) and rows[201]["id"] == ID,
          "Original receipt order or timed-out image changed.")
    for key, expected in hashes.items():
        check(digest(root / "replies" / (key + ".json")) == expected, "An original receipt changed.")
    return {**fingerprint, "prior_amendment_sha256": PRIOR_AMENDMENT, "prior_runner_sha256": PRIOR_RUNNER,
            "completed_receipt_manifest_sha256": RECEIPT_LIST, "single_additional_attempt_for": ID,
            "prior_receipt_sha256": RECEIPT, "approval_sha256": digest(approval),
            "recovery_code_sha256": digest(root / "timeout202.py"),
            "total_unmetered_reserve_microdollars": 360448, "transport_read_timeout_seconds": 1800}


def stage(root, rows, fingerprint, save):
    record = inspect(root, rows, fingerprint)
    store = root / "replies"
    history = root / "recovery"
    note = history / "authorized-retry-202.json"
    first = history / (ID + "-attempt-1.json")
    current = store / (ID + ".json")
    if note.exists():
        check(json.loads(note.read_bytes()) == record, "Second recovery provenance changed.")
    if not first.exists():
        check(current.is_file() and digest(current) == RECEIPT,
              "The failed request is missing or changed.")
        known = {r["id"] + ".json" for r in rows[:202]}
        check({p.name for p in store.glob("*.json")} == known, "Unexpected existing requests.")
        current.rename(first)
    check(digest(first) == RECEIPT, "Original timed-out receipt changed.")
    if current.exists():
        with current.open("rb") as stream:
            # 'attempt' is recorded before the response. Do not parse the answer.
            header = b"".join(line.strip() for _,line in zip(range(7),stream))
        check(b'"attempt": 2' in header, "Unexpected additional attempt.")
    if not note.exists():
        save(note, record)
