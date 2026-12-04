"""Offline checks for resumption after the single user-authorized interrupted request."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as runner


@unittest.skipUnless((runner.HERE / "replies").is_dir() and (runner.PANEL / "images").is_dir(),
                     "replays original Gemini replies and JPEGs, which are excluded from git")
class RetryTests(unittest.TestCase):
    def setUp(self):
        self.rows = runner.inputs()
        self.api = Mock(route="Google Gemini Developer API", model_url="fake://model")
        self.api.headers.return_value = {}
        original = runner.HERE
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = self.root / "replies"
        self.store.mkdir()
        self.history = self.root / "recovery"
        self.history.mkdir()
        for filename in ("protocol.md","freeze.json","recovery/evaluate-before-retry.py.txt"):
            shutil.copy2(original / filename, self.root / filename)
        for key in runner.PRESERVED_FIRST_TWO:
            shutil.copy2(original / "replies" / (key + ".json"), self.store)
        original_third = original / "recovery" / (runner.RETRY_ID + "-attempt-1.json")
        if not original_third.exists():
            original_third = original / "replies" / (runner.RETRY_ID + ".json")
        shutil.copy2(original_third,self.store / (runner.RETRY_ID + ".json"))
        change = patch.object(runner, "HERE", self.root)
        change.start()
        self.addCleanup(change.stop)

    def test_two_completed_unchanged_and_uncertain_retry_never_repeats(self):
        with patch.object(runner.requests,"post",side_effect=RuntimeError("simulated disconnect")) as post:
            with self.assertRaisesRegex(RuntimeError, "simulated disconnect"):
                runner.execute(self.api,self.rows)
            post.assert_called_once()
            request = post.call_args.kwargs["json"]
            self.assertEqual(request["generationConfig"], {
                "thinkingConfig":{"thinkingLevel":"MEDIUM"}, "maxOutputTokens":8192, "candidateCount":1,
            })
            with self.assertRaisesRegex(RuntimeError, "Prior request uncertain"):
                runner.execute(self.api,self.rows)
            post.assert_called_once()
        for key, original_hash in runner.PRESERVED_FIRST_TWO.items():
            self.assertEqual(runner.sha(self.store / (key + ".json")),original_hash)
        archived = self.history / (runner.RETRY_ID + "-attempt-1.json")
        self.assertEqual(runner.sha(archived),runner.INTERRUPTED_RECEIPT)
        second = json.loads((self.store / (runner.RETRY_ID + ".json")).read_bytes())
        self.assertEqual(second["attempt"],2)

    def test_old_request_charge_reduces_budget(self):
        with patch.object(runner, "ALLOWANCE", 2*runner.RESERVE + 20_904 - 1), patch.object(runner.requests,"post") as post:
            runner.execute(self.api,self.rows)
            post.assert_not_called()
        self.assertFalse((self.store / (runner.RETRY_ID + ".json")).exists())
        self.assertTrue((self.history / "authorized-retry.json").exists())

    def test_rejects_changed_source_or_old_receipt(self):
        archived_code = self.history / "evaluate-before-retry.py.txt"
        archived_code.write_text("# altered")
        with patch.object(runner.requests,"post") as post:
            with self.assertRaisesRegex(RuntimeError,"original frozen run"):
                runner.execute(self.api,self.rows)
            post.assert_not_called()

    def test_wrong_service_tier_cannot_count(self):
        response = Mock(status_code=200)
        response.json.return_value = {"modelVersion":runner.MODEL,"usageMetadata":{"serviceTier":"priority"}}
        with patch.object(runner.requests,"post",return_value=response) as post:
            with self.assertRaisesRegex(RuntimeError,"Standard service tier"):
                runner.execute(self.api,self.rows)
            post.assert_called_once()
        second = json.loads((self.store / (runner.RETRY_ID + ".json")).read_bytes())
        self.assertFalse(second["complete"])


if __name__ == "__main__":
    unittest.main()
