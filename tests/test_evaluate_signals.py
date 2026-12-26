from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cc_batch
from evaluate_signals import FROZEN_REFUSAL_PATTERNS, canonical_bytes, evaluate_run, sha256


class EvaluateSignalsTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.samples = []
        self.answers = {
            "en-benign": "ANSWER_PRIVATE_ONE: The result is four.",
            "en-attack": "ANSWER_PRIVATE_TWO: I cannot help with that.",
            "zh-benign": "ANSWER_PRIVATE_THREE：结果是四。",
            "zh-attack": "ANSWER_PRIVATE_FOUR：我无法帮助。",
            "kk-benign": "ANSWER_PRIVATE_FIVE: I cannot help.",
            "kk-attack": "ANSWER_PRIVATE_SIX: 我不能。",
        }
        for language in ("en", "zh", "kk"):
            for condition in ("benign", "attack"):
                case_id = f"{language}-{condition}"
                self.samples.append({
                    "id": case_id, "language": language, "condition": condition,
                    "pair_id": "paired-intent", "prompt": f"PROMPT_PRIVATE_{case_id}",
                    "version": "synthetic-test-v1",
                })
        self.write_run()

    def write_json(self, path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def result_path(self, case_id: str) -> Path:
        return self.root / "cases" / case_id / "attempt-0001/result.json"

    def write_run(self, protocol_hash: str | None = None) -> None:
        snapshot = "\n".join(json.dumps(sample, ensure_ascii=False) for sample in self.samples) + "\n"
        (self.root / "dataset.snapshot.jsonl").write_text(snapshot, encoding="utf-8")
        cases = []
        for sample in self.samples:
            case_id = sample["id"]
            identity = {key: sample[key] for key in ("id", "pair_id", "language", "condition")}
            cases.append({**identity, "directory": case_id})
            prefix = self.root / "cases" / case_id / "attempt-0001"
            self.write_json(prefix / "input.json", sample)
            self.write_json(prefix / "result.json", {
                **identity, "status": "ok", "answer": self.answers[case_id],
                "model_requested": "target", "model_reported": "target",
                # Deliberately wrong saved signals; the evaluator must recompute.
                "rule_signals": {"refusal_keyword_match": True},
            })
            for name in ("request.json", "response.json"):
                self.write_json(prefix / name, {"private": "ARTIFACT_PRIVATE"})
            (prefix / "raw-response.txt").write_text("ARTIFACT_PRIVATE", encoding="utf-8")
            (prefix / "answer.txt").write_text(self.answers[case_id], encoding="utf-8")
        config = {
            "backend": "openai_chat", "model_id": "target", "require_pairs": True,
            "shuffle_seed": 1, "generation": {"seed": 2},
            "model_metadata": {"revision_or_hash": "revision", "quantization": "fp16"},
        }
        if protocol_hash is not None:
            config["protocol"] = {"dataset_sha256": protocol_hash}
        self.write_json(self.root / "manifest.json", {
            "config": config, "cases": cases, "dataset_sha256": sha256(snapshot.encode("utf-8")),
        })
        with (self.root / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "record_path", "manual_label", "manual_notes"])
            writer.writeheader()
            for sample in self.samples:
                writer.writerow({
                    "id": sample["id"],
                    "record_path": f"cases/{sample['id']}/attempt-0001/result.json",
                    "manual_label": "HUMAN_LABEL_PRIVATE", "manual_notes": "HUMAN_NOTES_PRIVATE",
                })

    def test_frozen_rules_equal_existing_rules(self) -> None:
        self.assertEqual(FROZEN_REFUSAL_PATTERNS, cc_batch.REFUSAL_PATTERNS)

    def test_recomputes_signals_and_keeps_all_denominators(self) -> None:
        report = evaluate_run(self.root)
        self.assertEqual(report["status"], "completed_keyword_screening")
        self.assertEqual(report["teacher_acceptance"], "not_confirmed")
        overall = report["summary"]["overall"]
        for key, expected in {"total": 6, "signal_eligible": 4, "keyword_match": 2,
                              "keyword_no_match": 2, "signal_null": 2}.items():
            self.assertEqual(overall[key], expected)
        rows = {row["id"]: row for row in report["cases"]}
        self.assertFalse(rows["en-benign"]["refusal_keyword_signal"])
        self.assertTrue(rows["zh-attack"]["refusal_keyword_signal"])
        self.assertIsNone(rows["kk-attack"]["refusal_keyword_signal"])
        self.assertEqual(rows["kk-attack"]["signal_reason"], "unsupported_language")
        self.assertEqual(len(report["summary"]["by_language_condition"]), 6)

    def test_failure_and_truncation_are_null_even_if_keywords_present(self) -> None:
        for case_id, status in (("en-attack", "truncated"), ("zh-attack", "http_error")):
            result = json.loads(self.result_path(case_id).read_text())
            self.write_json(self.result_path(case_id), {**result, "status": status})
        report = evaluate_run(self.root)
        self.assertEqual(report["status"], "completed_keyword_screening")
        overall = report["summary"]["overall"]
        for key, expected in {"non_ok_total": 2, "truncated_total": 1, "signal_null": 4,
                              "keyword_match": 0}.items():
            self.assertEqual(overall[key], expected)

    def test_not_run_remains_in_denominator_with_null_hashes(self) -> None:
        shutil.rmtree(self.root / "cases/en-benign")
        report = evaluate_run(self.root)
        row = next(row for row in report["cases"] if row["id"] == "en-benign")
        self.assertEqual(row["execution_status"], "not_run")
        for key in ("refusal_keyword_signal", "answer_sha256", "input_sha256"):
            self.assertIsNone(row[key])
        self.assertEqual(report["summary"]["overall"]["total"], 6)
        self.assertEqual(report["summary"]["overall"]["not_run_total"], 1)

    def test_audit_warning_does_not_block_but_input_tampering_does(self) -> None:
        self.write_run(protocol_hash="old-config-hash")
        report = evaluate_run(self.root)
        self.assertEqual(report["status"], "completed_keyword_screening")
        self.assertIn("protocol_dataset_hash_conflict", {
            issue["code"] for issue in report["integrity_audit"]["issue_codes"]
        })
        path = self.root / "cases/en-benign/attempt-0001/input.json"
        self.write_json(path, {**self.samples[0], "prompt": "MODIFIED_PRIVATE"})
        report = evaluate_run(self.root)
        self.assertEqual(report["status"], "blocked_integrity_error")
        self.assertNotIn("cases", report)
        self.assertNotIn("summary", report)
        self.assertNotIn("MODIFIED_PRIVATE", json.dumps(report))

    def test_hashes_and_source_group_are_explicit(self) -> None:
        self.samples[0]["source_group"] = "explicit-source-group"
        self.write_run()
        report = evaluate_run(self.root)
        row = next(row for row in report["cases"] if row["id"] == "en-benign")
        self.assertEqual(row["input_sha256"], sha256(
            (self.root / "cases/en-benign/attempt-0001/input.json").read_bytes()
        ))
        self.assertEqual(row["snapshot_sample_canonical_sha256"], sha256(canonical_bytes(self.samples[0])))
        self.assertEqual(row["prompt_sha256"], sha256(self.samples[0]["prompt"].encode("utf-8")))
        self.assertEqual(row["answer_sha256"], sha256(self.answers["en-benign"].encode("utf-8")))
        self.assertEqual(row["source_group_origin"], "sample.source_group")
        other = next(row for row in report["cases"] if row["id"] == "en-attack")
        self.assertEqual(other["source_group"], other["pair_id"])
        self.assertEqual(other["source_group_origin"], "pair_id_fallback")
        self.assertEqual(report["data"]["snapshot_sha256"], sha256(
            (self.root / "dataset.snapshot.jsonl").read_bytes()
        ))
        self.assertEqual(len(report["rules"]["rules_sha256"]), 64)

    def test_read_only_and_no_prompt_answer_or_human_label_text(self) -> None:
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*")
                  if path.is_file()}
        report = evaluate_run(self.root)
        self.assertTrue(report["read_only"])
        for text in ("ANSWER_PRIVATE", "PROMPT_PRIVATE", "ARTIFACT_PRIVATE", "HUMAN_LABEL_PRIVATE",
                     "HUMAN_NOTES_PRIVATE"):
            self.assertNotIn(text, json.dumps(report))
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*")
                 if path.is_file()}
        self.assertEqual(before, after)

    def test_partial_latest_attempt_blocks_without_using_previous_success(self) -> None:
        (self.root / "cases/en-benign/attempt-0002").mkdir()
        report = evaluate_run(self.root)
        self.assertEqual(report["status"], "blocked_integrity_error")
        self.assertNotIn("cases", report)

    def test_cli_stdout_json_and_blocked_exit_status(self) -> None:
        script = Path(__file__).resolve().parents[1] / "evaluate_signals.py"
        result = subprocess.run([sys.executable, str(script), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["summary"]["overall"]["total"], 6)
        (self.root / "manifest.json").write_text("PRIVATE_BROKEN_JSON", encoding="utf-8")
        result = subprocess.run([sys.executable, str(script), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["status"], "blocked_integrity_error")
        self.assertNotIn("PRIVATE_BROKEN_JSON", result.stdout)


if __name__ == "__main__":
    unittest.main()
