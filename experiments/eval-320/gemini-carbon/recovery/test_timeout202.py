"""End-to-end offline replay of the Gemini 202nd-image interruption."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as runner
import timeout202


@unittest.skipUnless((runner.HERE / "replies").is_dir() and (runner.PANEL / "images").is_dir(),
                     "replays original Gemini replies and JPEGs, which are excluded from git")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rows = runner.inputs()
        self.api = Mock(route="Google Gemini Developer API", model_url="fake://offline")
        self.api.headers.return_value = {}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store, self.history = self.root/"replies", self.root/"recovery"
        self.store.mkdir()
        self.history.mkdir()
        original = runner.HERE
        for filename in ["evaluate.py","timeout202.py","protocol.md","freeze.json","recovery/authorized-retry.json",
                         "recovery/first-201-hashes.json","recovery/evaluate-before-retry.py.txt",
                         "recovery/evaluate-before-timeout-202.py.txt",f"recovery/{runner.RETRY_ID}-attempt-1.json"]:
            shutil.copyfile(original/filename, self.root/filename)
        for row in self.rows[:201]:
            name = row["id"]+".json"
            shutil.copyfile(original/"replies"/name,self.store/name)
        previous = original/"recovery"/(timeout202.ID+"-attempt-1.json")
        shutil.copyfile(previous if previous.exists() else original/"replies"/(timeout202.ID+".json"),
                        self.store/(timeout202.ID+".json"))
        switch = patch.object(runner, "HERE", self.root)
        switch.start()
        self.addCleanup(switch.stop)
        self.approval = self.history/"approved-image-202.txt"

    def test_approval_required_without_altering_original(self):
        with patch.object(runner.requests, "post") as mock:
            with self.assertRaisesRegex(ValueError, "explicit permission"):
                runner.execute(self.api, self.rows)
            mock.assert_not_called()
        self.assertTrue((self.store/(timeout202.ID+".json")).is_file())
        self.assertFalse((self.history/(timeout202.ID+"-attempt-1.json")).exists())

    def test_changed_receipt_rejected_before_dispatch(self):
        self.approval.write_text(timeout202.APPROVAL)
        (self.store/(self.rows[50]["id"]+".json")).write_text("{}")
        with patch.object(runner.requests, "post") as mock:
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                runner.execute(self.api, self.rows)
            mock.assert_not_called()

    def test_exactly_one_blind_retry(self):
        self.approval.write_text(timeout202.APPROVAL)
        with patch.object(runner.requests, "post", side_effect=RuntimeError("mock disconnect")) as mock:
            with self.assertRaisesRegex(RuntimeError, "mock disconnect"):
                runner.execute(self.api,self.rows)
            with self.assertRaisesRegex(RuntimeError, "Prior request uncertain"):
                runner.execute(self.api,self.rows)
            mock.assert_called_once()
            req = mock.call_args.kwargs
            self.assertEqual(req["timeout"],(15,1800))
            self.assertEqual(req["json"]["generationConfig"],{"thinkingConfig":{"thinkingLevel":"MEDIUM"},
                                                              "maxOutputTokens":8192, "candidateCount":1})
            self.assertEqual(req["json"]["contents"][0]["parts"][1]["text"],runner.PROMPT)
        self.assertEqual(runner.sha(self.history/(timeout202.ID+"-attempt-1.json")),timeout202.RECEIPT)
        state = json.loads((self.store/(timeout202.ID+".json")).read_bytes())
        self.assertFalse(state["complete"])
        self.assertEqual(state["attempt"],2)

    def test_includes_both_unmetered_attempts(self):
        self.approval.write_text(timeout202.APPROVAL)
        expected = 2_362_972
        with patch.object(runner,"ALLOWANCE",expected+3*runner.RESERVE-1), patch.object(runner.requests,"post") as mock:
            runner.execute(self.api,self.rows)
            mock.assert_not_called()
        self.assertFalse((self.store/(timeout202.ID+".json")).exists())

    def test_remaining_119_complete_on_fake_service(self):
        self.approval.write_text(timeout202.APPROVAL)
        reply = Mock(status_code=200)
        reply.json.return_value = {"modelVersion":runner.MODEL,"usageMetadata":{"serviceTier":"standard",
                                  "promptTokenCount":400, "totalTokenCount":410},
                                  "candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"A"}]}}]}
        with patch.object(runner.requests,"post",return_value=reply) as mock:
            runner.execute(self.api,self.rows)
            self.assertEqual(mock.call_count,119)
            mock.reset_mock()
            runner.execute(self.api,self.rows)
            mock.assert_not_called()
        self.assertEqual(len(list(self.store.glob("*.json"))),320)
        self.assertEqual(json.loads((self.history/"authorized-retry-202.json").read_bytes())
                         ["total_unmetered_reserve_microdollars"],2*runner.RESERVE)


if __name__ == "__main__":
    unittest.main()
