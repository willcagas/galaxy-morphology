"""Offline regression checks for fresh-only inference and recovery."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
# The historical 320 runner reconfigures final_run at import time. Keep its
# copy separate so the original 256-image tests can run in the same process.
original_transport = sys.modules.pop("final_run", None)
try:
    import run as r
finally:
    sys.modules.pop("final_run", None)
    if original_transport is not None:
        sys.modules["final_run"] = original_transport


class FreshConfirmation(unittest.TestCase):
    @unittest.skipUnless((r.HERE / "images").is_dir(), "requires the original 320 JPEGs")
    def test_real_blind_archive_and_settings(self):
        tasks = r.inputs()
        files, _ = r.bundle(tasks)
        self.assertEqual(len(tasks), 320)
        self.assertEqual(len(files), 324)
        for name in ("harness.py", "blind.py", "Dockerfile"):
            self.assertEqual(files[name], (r.PREVIOUS/"run-state/upload-files"/name).read_bytes())
        self.assertFalse(any("answer" in k or "sealed" in k for k in files))
        self.assertEqual(set(r.settings()), {"candidate","astra","opus"})

    def test_new_run_idempotence_recovery_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "STATE", Path(tmp)):
            selected = {"checkpoint":r.CHECKPOINT, "digest":"fresh", "settings":r.settings()}
            c = MagicMock()
            opts = {k:NS(min=None, max=None, choices=None) for k in r.transport.QWEN_OPTIONS}
            c.evals.list_options.return_value = NS(models=[NS(base_model_slug=r.MODELS["candidate"], options=opts)])
            c.evals.create.return_value = NS(eval_run_id="evr-fresh")
            self.assertEqual(r.launch(c,"candidate","bm-fresh",selected), "evr-fresh")
            self.assertEqual(r.launch(c,"candidate","bm-fresh",selected), "evr-fresh")
            self.assertEqual(c.evals.create.call_count, 1)
            req = c.evals.create.call_args.kwargs
            self.assertEqual(req["parent_checkpoint_id"],r.CHECKPOINT)
            self.assertEqual(req["task_split"],"test")
            self.assertTrue(req["idempotency_key"].startswith("fresh320-"))
            with self.assertRaises(ValueError):
                r.launch(c,"candidate","bm-fresh",{**selected,"checkpoint":"cpt-other"})
            r.launch(c,"candidate","bm-repair",selected,repair_count=1)
            self.assertIn("repair-candidate",c.evals.create.call_args.kwargs["idempotency_key"])
            self.assertEqual(c.evals.create.call_args.kwargs["parent_checkpoint_id"],r.CHECKPOINT)

    def test_wrong_remote_checkpoint_fails_before_commit(self):
        tasks = r.inputs()
        c = MagicMock()
        c.rl.checkpoints.retrieve.return_value = {"checkpoint_id":"cpt-bad"}
        # Choice and score checks are separate. Only the remote checkpoint is at issue here.
        with patch.object(r, "selection", return_value=({}, {})), self.assertRaisesRegex(ValueError,"Online checkpoint"):
            r.commit(c,tasks,7.5)
        c.evals.create.assert_not_called()

    def test_unfinished_old_sample_fails_closed(self):
        case = {"task_selection":{"split":"test","selected_task_count":256}, "agent_id":r.transport.PID,
                "bench_id":"bm-fresh","base_model_slug":r.MODELS["candidate"],"options":{},
                "parent_checkpoint_id":r.CHECKPOINT}
        with self.assertRaisesRegex(ValueError,"split/size"):
            r.transport.validate_run(case,case,expected_count=320)

    def test_read_only_monitor_retries_then_persists_terminal(self):
        terminal={"candidate":{"run_id":"evr-x","token_cost":.10,"requested":320,"verified":320,
                               "technical":0,"concurrency":6,"status":"completed"}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "STATE", Path(tmp)), \
              patch.object(r, "read_progress", side_effect=[TimeoutError(),TimeoutError(),TimeoutError(),(terminal,[])]), \
              patch.object(r.time, "sleep"),patch.object(r.transport, "stop_existing") as stop:
            r.collect_phase(MagicMock(),{"budget_usd":7.5,"settings":r.settings()},{"candidate":{}})
            stop.assert_not_called()
            self.assertEqual(r.read(Path(tmp)/"primary-spend.json"), {"evr-x": .10})


if __name__ == "__main__":
    unittest.main()
