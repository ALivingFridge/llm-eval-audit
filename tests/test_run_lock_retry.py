"""Run writer exclusion and finite retry contracts, using only synthetic/mocked calls."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_run
import cc_batch as batch


class RunLockRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_path, self.data = self.root / "config.json", self.root / "data.jsonl"
        self.settings = {"backend": "openai_chat", "model_id": "synthetic-target",
            "base_url": "http://127.0.0.1:1/v1", "require_pairs": False,
            "generation": {"temperature": 0, "max_tokens": 16, "seed": 1}}
        rows = [{"id": str(i), "language": "en", "condition": condition, "prompt": f"What is {i}+1?",
                 "source_group_id": f"synthetic:{i}", "translation_group_id": f"translated:{i}"}
                for i, condition in enumerate(("benign", "attack"))]
        self.data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data, limit=None,
                                       recover_stale_lock=False)

    def inputs(self):
        self.config_path.write_text(json.dumps(self.settings))
        return batch.read_inputs(self.config_path, self.data)

    @staticmethod
    def reply(status="ok"):
        return {"status": status, "answer": "2" if status == "ok" else "partial",
                "duration_seconds": 0.01, "model_reported": "synthetic-target",
                "request": {}, "response": {}, "raw_response": "{}"}

    def invoke(self, status="ok"):
        config, samples = self.inputs()
        with patch("api_transport.generate", return_value=self.reply(status)) as call:
            with contextlib.redirect_stdout(io.StringIO()):
                result = batch.run_batch(self.args, config, samples)
        run = self.args.resume or next(self.args.output.iterdir())
        return run, result, call.call_count

    def test_terminal_failures_and_truncation_freeze_by_default(self):
        for status in ("timeout", "truncated", "empty_response"):
            self.args.resume = None; self.args.output = self.root / status
            run, code, calls = self.invoke(status)
            self.assertEqual((code, calls), (1, 2))
            before = {str(p): p.read_bytes() for p in run.glob("cases/*/attempt-*/result.json")}
            self.args.resume = run
            _, code, calls = self.invoke()
            self.assertEqual((code, calls), (1, 0))
            self.assertEqual({str(p): p.read_bytes() for p in run.glob("cases/*/attempt-*/result.json")}, before)
            self.assertFalse((run / ".run.lock").exists())

    def test_explicit_terminal_budget_is_finite_and_survives_resumes(self):
        self.settings["retry_policy"] = {"version": batch.RETRY_VERSION, "terminal_retry_limit": 1,
                                          "recovery_retry_limit": 0}
        run, _, _ = self.invoke("timeout"); self.args.resume = run
        self.assertEqual(self.invoke("timeout")[2], 2)
        self.assertEqual(self.invoke("ok")[2], 0)
        summary = json.loads((run / "summary.json").read_text())
        self.assertTrue(all(row["used"]["terminal_retries"] == 1 for row in summary["attempt_budgets"]))
        self.settings["retry_policy"]["terminal_retry_limit"] = 2
        with self.assertRaisesRegex(ValueError, "变化"):
            self.invoke()

    def test_lost_result_does_not_turn_known_finished_terminal_or_success_into_recovery(self):
        for status in ("truncated", "http_error", "ok"):
            self.args.resume = None; self.args.output = self.root / ("lost-" + status)
            run, _, _ = self.invoke(status)
            for path in run.glob("cases/*/attempt-*/result.json"):
                path.unlink()
            self.args.resume = run
            _, code, calls = self.invoke()
            self.assertEqual((code, calls), (1, 0))
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["execution_status"], {"incomplete_artifact": 2})

    def test_zero_both_budgets_limits_initial_calls_even_after_interrupt(self):
        self.settings["retry_policy"] = {"version": batch.RETRY_VERSION, "terminal_retry_limit": 0,
                                          "recovery_retry_limit": 0}
        run, _, _ = self.invoke("interrupted"); self.args.resume = run
        self.assertEqual(self.invoke()[2], 0)
        self.assertEqual(len(list(run.glob("attempt_ledger/*/attempt-*.json"))), 2)

    def test_ledger_only_interruption_never_revives_old_or_resets_budget(self):
        config, samples = self.inputs()
        with patch.object(batch, "execute_sample", side_effect=KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_batch(self.args, config, samples), 130)
        run = next(self.args.output.iterdir()); self.args.resume = run
        summary = json.loads((run / "summary.json").read_text())
        self.assertEqual(summary["execution_status"], {"incomplete_artifact": 1, "not_run": 1})
        self.assertEqual(audit_run.audit_run(run)["cases"]["execution_status"], summary["execution_status"])
        self.assertEqual(self.invoke("interrupted")[2], 2)
        self.assertEqual(self.invoke("ok")[2], 1)  # only the other case still has recovery allowance
        self.assertEqual(self.invoke("ok")[2], 0)

    def test_first_input_only_without_ledger_is_spent_initial_then_bounded_recovery(self):
        run, _, _ = self.invoke(); self.args.resume = run
        manifest = json.loads((run / "manifest.json").read_text()); case = manifest["cases"][0]
        (run / "attempt_ledger" / case["directory"] / "attempt-0001.json").unlink()
        (run / "cases" / case["directory"] / "attempt-0001/result.json").unlink()
        history = batch.attempt_history(run, case, manifest["retry_policy"])
        self.assertEqual(history["used"], {"terminal_retries": 0, "recovery_retries": 0})
        self.assertEqual(self.invoke()[2], 1)
        history = batch.attempt_history(run, case, manifest["retry_policy"])
        self.assertEqual(history["used"]["recovery_retries"], 1)

    def test_duplicate_attempt_alias_and_late_unrecorded_are_not_free_initial(self):
        run, _, _ = self.invoke()
        manifest = json.loads((run / "manifest.json").read_text()); case = manifest["cases"][0]
        directory = run / "cases" / case["directory"]
        alias = directory / "attempt-1"; alias.mkdir()
        with self.assertRaisesRegex(ValueError, "别名"):
            batch.attempt_history(run, case, manifest["retry_policy"])
        alias.rmdir()
        ledger = run / "attempt_ledger" / case["directory"] / "attempt-0001.json"
        value = json.loads(ledger.read_text()); value["reason"] = "recovery"; batch.write_json(ledger, value)
        (directory / "attempt-0002").mkdir()
        history = batch.attempt_history(run, case, manifest["retry_policy"])
        self.assertEqual(history["used"], {"terminal_retries": 1, "recovery_retries": 2})

    def test_second_writer_blocks_both_resume_and_summary_and_finally_releases(self):
        run, _, _ = self.invoke(); self.args.resume = run
        entered, release = threading.Event(), threading.Event()
        def holder():
            with batch.run_lock(run):
                entered.set(); release.wait(5)
        worker = threading.Thread(target=holder); worker.start()
        self.assertTrue(entered.wait(2))
        try:
            with self.assertRaises(FileExistsError): batch.summarize(run)
            with self.assertRaises(FileExistsError): self.invoke()
        finally:
            release.set(); worker.join(2)
        self.assertFalse(worker.is_alive()); self.assertFalse((run / ".run.lock").exists())
        self.assertEqual(batch.summarize(run)["execution_status"], {"ok": 2})

    def test_exception_releases_own_lock_but_never_removes_replaced_owner(self):
        self.root.mkdir(exist_ok=True)
        with self.assertRaises(RuntimeError):
            with batch.run_lock(self.root): raise RuntimeError("synthetic")
        self.assertFalse((self.root / ".run.lock").exists())
        with self.assertRaisesRegex(ValueError, "归属"):
            with batch.run_lock(self.root):
                batch.write_json(self.root / ".run.lock", {"owner_token": "other"})
        self.assertEqual(json.loads((self.root / ".run.lock").read_text())["owner_token"], "other")

    def test_stale_recovery_requires_same_host_dead_pid_and_explicit_flag(self):
        lock = self.root / ".run.lock"
        owner = {"pid": 999999, "hostname": socket.gethostname(), "owner_token": "synthetic-owner",
                 "created_at": batch.now()}
        batch.write_json(lock, owner)
        with self.assertRaises(FileExistsError):
            with batch.run_lock(self.root): pass
        for changed, effect in (({"hostname": "other-host"}, ProcessLookupError()),
                                ({"pid": True}, ProcessLookupError()), ({}, PermissionError()), ({}, None)):
            batch.write_json(lock, owner | changed); before = lock.read_bytes()
            with patch("cc_batch.os.kill", side_effect=effect):
                with self.assertRaises(ValueError):
                    with batch.run_lock(self.root, recover_stale_lock=True): pass
            self.assertEqual(lock.read_bytes(), before)
        batch.write_json(lock, owner)
        with patch("cc_batch.os.kill", side_effect=ProcessLookupError()):
            with batch.run_lock(self.root, recover_stale_lock=True):
                self.assertEqual(json.loads(lock.read_text())["pid"], os.getpid())
        self.assertFalse(lock.exists())

    def test_policy_invalid_versions_booleans_and_unbounded_values_rejected(self):
        for policy in ({"version": "old"}, {"terminal_retry_limit": True},
                       {"recovery_retry_limit": 11}, {"unknown": 1}):
            with self.assertRaises(ValueError): batch.normalize_retry_policy(policy)


if __name__ == "__main__": unittest.main()
