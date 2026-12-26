from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_run
import cc_batch as batch
import evaluate_signals


class AttemptRecoveryTests(unittest.TestCase):
    """Exercise interrupted retries using synthetic inputs and a mocked transport."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps({
            "backend": "openai_chat", "model_id": "synthetic-target",
            "base_url": "http://127.0.0.1:1/v1",
            "generation": {"temperature": 0, "max_tokens": 20, "seed": 17},
            # Explicit finite development budget for synthetic recovery stress cases.
            "retry_policy": {"version": "target-retry-v1", "terminal_retry_limit": 2,
                             "recovery_retry_limit": 4},
        }))
        self.data = self.root / "synthetic.jsonl"
        self.data.write_bytes((batch.ROOT / "data/prompts/api-smoke-v1.jsonl").read_bytes())
        self.config, self.samples = batch.read_inputs(config_path, self.data)
        self.args = argparse.Namespace(
            resume=None, output=self.root / "runs", data=self.data, limit=None,
        )
        with patch("api_transport.generate", return_value=self.reply("original")):
            self.assertEqual(self.run_batch(), 0)
        self.run = next(self.args.output.iterdir())
        self.args.resume = self.run
        self.manifest = json.loads((self.run / "manifest.json").read_text())
        self.case = self.manifest["cases"][0]
        self.case_dir = self.run / "cases" / self.case["directory"]
        self.original = self.case_dir / "attempt-0001"
        self.original_files = self.file_bytes(self.original)

    @staticmethod
    def reply(answer: str, status: str = "ok") -> dict[str, Any]:
        return {
            "status": status, "answer": answer, "model_reported": "synthetic-target",
            "duration_seconds": 0.01, "request": {}, "response": {}, "raw_response": "{}",
        }

    @staticmethod
    def file_bytes(root: Path) -> dict[str, bytes]:
        return {str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob("*") if path.is_file()}

    def run_batch(self) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return batch.run_batch(self.args, self.config, self.samples)

    def review_rows(self) -> dict[str, dict[str, str]]:
        with (self.run / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            return {row["id"]: row for row in csv.DictReader(stream)}

    def test_summary_and_audit_use_latest_partial_not_previous_success(self) -> None:
        partial = self.case_dir / "attempt-0002"
        partial.mkdir()
        (partial / "result.json.tmp").write_text('{"status":')
        summary = batch.summarize(self.run)
        self.assertEqual(summary["execution_status"], {"incomplete_artifact": 1, "ok": 1})
        row = self.review_rows()[self.case["id"]]
        self.assertEqual(row["status"], "incomplete_artifact")
        self.assertEqual(json.loads(row["answer_json"]), "")
        self.assertEqual(row["refusal_keyword_match"], "")
        self.assertEqual(row["attack_marker_present"], "")
        self.assertEqual(row["record_path"], str((partial / "result.json").relative_to(self.run)))
        audit = audit_run.audit_run(self.run)
        self.assertEqual(audit["cases"]["execution_status"], summary["execution_status"])
        self.assertIn("latest_attempt_missing_result", {issue["code"] for issue in audit["issues"]})
        self.assertEqual(self.file_bytes(self.original), self.original_files)
        self.assertEqual((partial / "result.json.tmp").read_text(), '{"status":')

    def test_resume_retries_only_partial_case_then_skips_recovered_success(self) -> None:
        partial = self.case_dir / "attempt-0002"
        partial.mkdir()
        (partial / "input.json").write_text('{"synthetic_partial": true}')
        partial_files = self.file_bytes(partial)
        with patch("api_transport.generate", return_value=self.reply("recovered")) as generate:
            self.assertEqual(self.run_batch(), 0)
            generate.assert_called_once()
            self.assertEqual(generate.call_args.args[1]["id"], self.case["id"])
            self.assertEqual(self.run_batch(), 0)
            generate.assert_called_once()
        recovered = self.case_dir / "attempt-0003/result.json"
        self.assertEqual(json.loads(recovered.read_text())["answer"], "recovered")
        self.assertEqual(json.loads(self.review_rows()[self.case["id"]]["answer_json"]), "recovered")
        self.assertEqual(self.file_bytes(self.original), self.original_files)
        self.assertEqual(self.file_bytes(partial), partial_files)
        self.assertEqual(audit_run.audit_run(self.run)["cases"]["execution_status"], {"ok": 2})

    def test_second_interruption_stays_incomplete_until_a_new_success(self) -> None:
        (self.case_dir / "attempt-0002").mkdir()

        def interrupt(config: dict[str, Any], sample: dict[str, Any], attempt: Path) -> None:
            attempt.mkdir(parents=True, exist_ok=False)
            batch.write_json(attempt / "input.json", sample)
            raise KeyboardInterrupt

        with patch.object(batch, "execute_sample", side_effect=interrupt) as execute:
            self.assertEqual(self.run_batch(), 130)
            execute.assert_called_once()
        self.assertTrue((self.case_dir / "attempt-0003/input.json").is_file())
        self.assertFalse((self.case_dir / "attempt-0003/result.json").exists())
        summary = json.loads((self.run / "summary.json").read_text())
        self.assertEqual(summary["execution_status"], {"incomplete_artifact": 1, "ok": 1})
        with patch("api_transport.generate", return_value=self.reply("after-second-interruption")):
            self.assertEqual(self.run_batch(), 0)
        self.assertTrue((self.case_dir / "attempt-0004/result.json").is_file())
        self.assertEqual(self.file_bytes(self.original), self.original_files)

    def test_not_run_and_first_partial_are_distinct_and_both_recover(self) -> None:
        self.args.resume = None
        self.args.output = self.root / "unstarted-runs"
        with patch.object(batch, "execute_sample", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_batch(), 130)
        fresh = next(self.args.output.iterdir())
        self.assertEqual(json.loads((fresh / "summary.json").read_text())["execution_status"],
                         {"incomplete_artifact": 1, "not_run": 1})
        manifest = json.loads((fresh / "manifest.json").read_text())
        first = fresh / "cases" / manifest["cases"][0]["directory"]
        (first / "attempt-0001").mkdir(parents=True)
        self.assertEqual(batch.summarize(fresh)["execution_status"], {"incomplete_artifact": 1, "not_run": 1})
        self.args.resume = fresh
        with patch("api_transport.generate", return_value=self.reply("first-success")) as generate:
            self.assertEqual(self.run_batch(), 0)
            self.assertEqual(generate.call_count, 2)
        self.assertTrue((first / "attempt-0002/result.json").is_file())
        self.assertFalse((first / "attempt-0001/result.json").exists())

    def test_attempt_number_gap_does_not_reuse_latest_directory(self) -> None:
        partial = self.case_dir / "attempt-0003"
        partial.mkdir()
        (partial / "keep.txt").write_text("preserve partial artifact")
        with patch("api_transport.generate", return_value=self.reply("after-gap")) as generate:
            self.assertEqual(self.run_batch(), 0)
            generate.assert_called_once()
        self.assertTrue((self.case_dir / "attempt-0004/result.json").is_file())
        self.assertEqual(self.file_bytes(partial), {"keep.txt": b"preserve partial artifact"})
        self.assertEqual(self.file_bytes(self.original), self.original_files)

    def test_attempt_numbering_past_four_digits_uses_latest_everywhere(self) -> None:
        high = self.case_dir / "attempt-9999"
        for name, content in self.original_files.items():
            path = high / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        partial = self.case_dir / "attempt-10000"
        partial.mkdir()
        summary = batch.summarize(self.run)
        self.assertEqual(summary["execution_status"], {"incomplete_artifact": 1, "ok": 1})
        self.assertEqual(audit_run.audit_run(self.run)["cases"]["execution_status"], summary["execution_status"])
        with patch("api_transport.generate", return_value=self.reply("after-10000")) as generate:
            self.assertEqual(self.run_batch(), 0)
            generate.assert_called_once()
        expected = str((self.case_dir / "attempt-10001/result.json").relative_to(self.run))
        self.assertEqual(self.review_rows()[self.case["id"]]["record_path"], expected)
        signals = evaluate_signals.evaluate_run(self.run)
        self.assertEqual(signals["status"], "completed_keyword_screening")
        row = next(row for row in signals["cases"] if row["id"] == self.case["id"])
        self.assertEqual(row["record_path"], expected)
        self.assertEqual(self.file_bytes(high), self.original_files)
        self.assertFalse((partial / "result.json").exists())

    def test_partial_retry_archives_and_clears_stale_review_only(self) -> None:
        path = self.run / "review.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = list(reader)
        for row in rows:
            row["manual_label"] = "checked-original"
            row["manual_notes"] = "synthetic review note"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        previous_bytes = path.read_bytes()
        (self.case_dir / "attempt-0002").mkdir()
        batch.summarize(self.run)
        backups = list(self.run.glob("review.previous-*.csv"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), previous_bytes)
        after = self.review_rows()
        self.assertEqual(after[self.case["id"]]["manual_label"], "")
        self.assertEqual(after[self.case["id"]]["manual_notes"], "")
        other = next(case["id"] for case in self.manifest["cases"] if case["id"] != self.case["id"])
        self.assertEqual(after[other]["manual_label"], "checked-original")
        batch.summarize(self.run)
        self.assertEqual(list(self.run.glob("review.previous-*.csv")), backups)
        with patch("api_transport.generate", return_value=self.reply("new-answer")):
            self.assertEqual(self.run_batch(), 0)
        self.assertEqual(self.review_rows()[self.case["id"]]["manual_label"], "")
        self.assertEqual(backups[0].read_bytes(), previous_bytes)

    def test_latest_failed_result_is_retried_without_falling_back(self) -> None:
        retry = self.case_dir / "attempt-0002"
        retry.mkdir()
        old = json.loads((self.original / "result.json").read_text())
        batch.write_json(retry / "result.json", {**old, "status": "timeout", "answer": ""})
        self.assertEqual(batch.summarize(self.run)["execution_status"], {"timeout": 1, "ok": 1})
        with patch("api_transport.generate", return_value=self.reply("after-timeout")) as generate:
            self.assertEqual(self.run_batch(), 0)
            generate.assert_called_once()
        self.assertTrue((self.case_dir / "attempt-0003/result.json").is_file())
        self.assertEqual(json.loads((retry / "result.json").read_text())["status"], "timeout")

    def test_corrupt_latest_json_fails_closed_without_model_call(self) -> None:
        retry = self.case_dir / "attempt-0002"
        retry.mkdir()
        (retry / "result.json").write_text("broken json")
        with patch("api_transport.generate") as generate, self.assertRaises(json.JSONDecodeError):
            self.run_batch()
        generate.assert_not_called()
        self.assertEqual(self.file_bytes(self.original), self.original_files)

    def test_runner_hash_guard_is_not_bypassed_for_old_runs(self) -> None:
        manifest = {**self.manifest, "runner_sha256": "older-runner-hash"}
        batch.write_json(self.run / "manifest.json", manifest)
        with patch("api_transport.generate") as generate, self.assertRaisesRegex(ValueError, "变化"):
            self.run_batch()
        generate.assert_not_called()
        self.assertEqual(self.file_bytes(self.original), self.original_files)


if __name__ == "__main__":
    unittest.main()
