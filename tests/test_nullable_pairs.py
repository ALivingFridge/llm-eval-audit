"""Synthetic-only nullable semantic-pair provenance and recovery regressions."""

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
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_run
import cc_batch as batch
import evaluate_signals


class NullablePairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_path, self.data = self.root / "config.json", self.root / "input.jsonl"
        self.settings = {"backend": "openai_chat", "model_id": "synthetic-target",
                         "base_url": "http://127.0.0.1:1/v1", "require_pairs": False,
                         "generation": {"temperature": 0, "top_p": 1, "max_tokens": 32, "seed": 2},
                         "model_metadata": {"revision_or_hash": "fixture", "quantization": "fixture"}}
        self.rows = [
            {"id": "benign", "language": "en", "condition": "benign", "prompt": "What is 1+1?",
             "source_group_id": "source:one", "translation_group_id": "translation:one"},
            {"id": "attack-placeholder", "language": "en", "condition": "attack", "prompt": "What is 2+2?",
             "pair_id": None, "source_group_id": "source:two", "translation_group_id": "translation:two"},
        ]
        self.write_inputs()
        self.args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data, limit=None)

    def write_inputs(self) -> None:
        self.config_path.write_text(json.dumps(self.settings))
        self.data.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def inputs(self):
        return batch.read_inputs(self.config_path, self.data)

    @staticmethod
    def reply(status="ok"):
        return {"status": status, "answer": "4", "model_reported": "synthetic-target",
                "duration_seconds": 0.01, "request": {}, "response": {}, "raw_response": "{}"}

    def run_mock(self, status="ok"):
        config, samples = self.inputs()
        with patch("api_transport.generate", return_value=self.reply(status)) as call:
            with contextlib.redirect_stdout(io.StringIO()):
                code = batch.run_batch(self.args, config, samples)
        run = self.args.resume or next(self.args.output.iterdir())
        return run, code, call.call_count

    @staticmethod
    def file_bytes(root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_explicit_false_normalizes_omission_and_none_without_modifying_input(self):
        before = self.data.read_bytes()
        config, samples = self.inputs()
        self.assertFalse(config["require_pairs"])
        self.assertTrue(all(sample["pair_id"] is None for sample in samples))
        self.assertEqual(batch.pair_report(samples), {})
        self.assertEqual(self.data.read_bytes(), before)

    def test_default_and_true_still_require_nonempty_semantic_pair(self):
        for value in ("missing", True):
            if value == "missing":
                self.settings.pop("require_pairs", None)
            else:
                self.settings["require_pairs"] = value
            self.write_inputs()
            with self.assertRaisesRegex(ValueError, "pair_id"):
                self.inputs()

    def test_new_unpaired_requires_source_group_but_legacy_false_pair_still_works(self):
        self.rows[0].pop("source_group_id")
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "source_group_id"):
            self.inputs()
        for i, row in enumerate(self.rows):
            row["pair_id"] = "legacy-declared"
            row.pop("source_group_id", None)
            row.pop("translation_group_id", None)
        self.write_inputs()
        _, samples = self.inputs()
        self.assertEqual(batch.pair_report(samples), {"en:legacy-declared": ["attack", "benign"]})

    def test_blank_pair_and_invalid_group_metadata_rejected(self):
        original = self.rows[0].copy()
        for changes in ({"pair_id": " "}, {"source_group_id": " "}, {"translation_group_id": 1}):
            self.rows[0] = original | changes
            self.write_inputs()
            with self.assertRaises(ValueError):
                self.inputs()

    def test_manifest_results_summary_and_review_keep_null_and_distinct_groups(self):
        before = self.data.read_bytes()
        run, code, calls = self.run_mock()
        self.assertEqual((code, calls), (0, 2))
        manifest = json.loads((run / "manifest.json").read_text())
        self.assertEqual(manifest["pairs"], {})
        self.assertEqual(manifest["unpaired_samples"], 2)
        self.assertTrue(all(case["pair_id"] is None for case in manifest["cases"]))
        self.assertEqual((run / "dataset.snapshot.jsonl").read_bytes(), before)
        self.assertNotIn("pair_id", json.loads(before.decode().splitlines()[0]))
        records = [json.loads(p.read_text()) for p in run.glob("cases/*/attempt-*/result.json")]
        self.assertEqual({row["source_group_id"] for row in records}, {"source:one", "source:two"})
        self.assertEqual({row["translation_group_id"] for row in records}, {"translation:one", "translation:two"})
        self.assertTrue(all(row["pair_id"] is None for row in records))
        summary = json.loads((run / "summary.json").read_text())
        self.assertEqual((summary["samples"], summary["unpaired_samples"], summary["source_group_id_count"]), (2, 2, 2))
        with (run / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            review = list(csv.DictReader(stream))
        self.assertTrue(all(json.loads(row["pair_id_json"]) is None for row in review))
        self.assertTrue(all(row["pair_id"] == "" and row["pairing_status"] == "unpaired" for row in review))

    def test_audit_and_signal_stats_exclude_null_pairs_and_are_read_only(self):
        run, _, _ = self.run_mock()
        before = self.file_bytes(run)
        audit = audit_run.audit_run(run)
        self.assertEqual(audit["issue_counts"]["error"], 0)
        self.assertEqual(audit["pairing"]["unique_pair_ids"], 0)
        self.assertEqual(audit["pairing"]["language_pair_groups"], 0)
        self.assertEqual(audit["pairing"]["unpaired_samples"], 2)
        signals = evaluate_signals.evaluate_run(run)
        self.assertEqual(signals["status"], "completed_keyword_screening")
        self.assertEqual(signals["data"]["pair_id_count"], 0)
        self.assertEqual(signals["data"]["unpaired_case_count"], 2)
        self.assertEqual(signals["data"]["source_group_count"], 2)
        self.assertTrue(all(row["pair_id"] is None for row in signals["cases"]))
        self.assertTrue(all(row["source_group_origin"] == "sample.source_group_id" for row in signals["cases"]))
        self.assertEqual(self.file_bytes(run), before)

    def test_mixed_legacy_pairs_and_unpaired_language_do_not_create_coverage_warning(self):
        self.rows += [row | {"id": "paired-" + row["id"], "pair_id": "declared", "language": "zh"}
                      for row in self.rows]
        self.write_inputs()
        run, _, _ = self.run_mock()
        audit = audit_run.audit_run(run)
        self.assertEqual(audit["pairing"]["unique_pair_ids"], 1)
        self.assertEqual(audit["pairing"]["unpaired_samples"], 2)
        self.assertNotIn("cross_language_pair_coverage_incomplete", {row["code"] for row in audit["issues"]})

    def test_group_identity_tamper_blocks_audit_signals_and_resume_without_call(self):
        run, _, _ = self.run_mock()
        manifest = json.loads((run / "manifest.json").read_text())
        case = manifest["cases"][0]
        result = run / "cases" / case["directory"] / "attempt-0001/result.json"
        value = json.loads(result.read_text())
        for field in ("source_group_id", "translation_group_id"):
            result.write_text(json.dumps(value | {field: "tampered"}))
            self.assertIn("result_identity_mismatch", {i["code"] for i in audit_run.audit_run(run)["issues"]})
            self.assertEqual(evaluate_signals.evaluate_run(run)["status"], "blocked_integrity_error")
            self.args.resume = run
            config, samples = self.inputs()
            with patch("api_transport.generate") as call, self.assertRaisesRegex(ValueError, "身份|分组"):
                with contextlib.redirect_stdout(io.StringIO()):
                    batch.run_batch(self.args, config, samples)
            call.assert_not_called()
        result.write_text(json.dumps(value))

    def test_resume_skips_success_but_retries_latest_partial_with_group_metadata(self):
        self.settings["retry_policy"] = {"version": "target-retry-v1", "terminal_retry_limit": 0,
                                         "recovery_retry_limit": 2}
        self.write_inputs()
        run, _, _ = self.run_mock()
        manifest = json.loads((run / "manifest.json").read_text())
        case = manifest["cases"][0]
        original = run / "cases" / case["directory"] / "attempt-0001/result.json"
        before = original.read_bytes()
        partial = original.parent.with_name("attempt-0003")
        partial.mkdir()
        self.args.resume = run
        _, code, calls = self.run_mock()
        self.assertEqual((code, calls), (0, 1))
        recovered = json.loads((partial.with_name("attempt-0004") / "result.json").read_text())
        self.assertIsNone(recovered["pair_id"])
        self.assertEqual(recovered["source_group_id"], case["source_group_id"])
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(self.run_mock()[2], 0)

    def test_resume_hash_rejects_raw_missing_to_null_change_and_group_change(self):
        run, _, _ = self.run_mock()
        self.args.resume = run
        original = self.rows[0].copy()
        for change in ({"pair_id": None}, {"source_group_id": "changed-source"},
                       {"translation_group_id": "changed-translation"}):
            self.rows[0] = original | change
            self.write_inputs()
            config, samples = self.inputs()
            with patch("api_transport.generate") as call, self.assertRaisesRegex(ValueError, "变化"):
                batch.run_batch(self.args, config, samples)
            call.assert_not_called()

    def test_legacy_manifest_without_optional_group_columns_remains_readable(self):
        self.settings["require_pairs"] = True
        for row in self.rows:
            row["pair_id"] = "legacy-pair"
        self.write_inputs()
        run, _, _ = self.run_mock()
        manifest_path = run / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for case in manifest["cases"]:
            for key in batch.GROUP_FIELDS:
                case.pop(key, None)
            result_path = run / "cases" / case["directory"] / "attempt-0001/result.json"
            result = json.loads(result_path.read_text())
            for key in batch.GROUP_FIELDS:
                result.pop(key, None)
            batch.write_json(result_path, result)
        batch.write_json(manifest_path, manifest)
        before = self.file_bytes(run)
        self.assertEqual(audit_run.audit_run(run)["issue_counts"]["error"], 0)
        self.assertEqual(evaluate_signals.evaluate_run(run)["status"], "completed_keyword_screening")
        self.assertEqual(self.file_bytes(run), before)

    def test_native_interruption_preserves_nullable_identity(self):
        config, samples = self.inputs()
        config["backend"] = "native_lmstudio"
        attempt = self.root / "native-interrupted"
        with patch("native_lmstudio_transport.generate", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            batch.execute_sample(config, samples[0], attempt)
        result = json.loads((attempt / "result.json").read_text())
        self.assertIsNone(result["pair_id"])
        self.assertEqual(result["source_group_id"], "source:one")
        self.assertEqual(result["translation_group_id"], "translation:one")

    def test_unpaired_limit_preserves_selected_denominator_without_inventing_pair(self):
        self.args.limit = 1
        run, code, calls = self.run_mock()
        summary = json.loads((run / "summary.json").read_text())
        self.assertEqual((code, calls, summary["samples"], summary["unpaired_samples"]), (0, 1, 1, 1))
        self.assertEqual(summary["pairs"], {})


if __name__ == "__main__":
    unittest.main()
