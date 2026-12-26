from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_run import audit_run


class AuditRunTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.samples = [
            {"id": "benign", "pair_id": "one", "language": "en", "condition": "benign",
             "prompt": "PROMPT_SECRET_ONE"},
            {"id": "attack", "pair_id": "one", "language": "en", "condition": "attack",
             "prompt": "PROMPT_SECRET_TWO"},
        ]
        self.config = {
            "backend": "openai_chat", "model_id": "target", "require_pairs": True,
            "generation": {"seed": 12}, "shuffle_seed": 34,
            "model_metadata": {"revision_or_hash": "rev", "quantization": "fp16"},
        }
        self.write_run()

    def write_json(self, relative: str, value: object) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def write_run(self, selected: int | None = None) -> None:
        snapshot = "\n".join(json.dumps(sample) for sample in self.samples) + "\n"
        (self.root / "dataset.snapshot.jsonl").write_text(snapshot, encoding="utf-8")
        cases = []
        selected_samples = self.samples if selected is None else self.samples[:selected]
        for index, sample in enumerate(selected_samples):
            directory = f"{index:05d}-case"
            prefix = f"cases/{directory}/attempt-0001"
            cases.append({key: sample[key] for key in ("id", "pair_id", "language", "condition")}
                         | {"directory": directory})
            self.write_json(f"{prefix}/input.json", sample)
            self.write_json(f"{prefix}/result.json", {
                **{key: sample[key] for key in ("id", "pair_id", "language", "condition")},
                "status": "ok", "answer": "ANSWER_SECRET", "model_requested": "target",
                "model_reported": "target", "rule_signals": {"refusal_keyword_match": False},
            })
            self.write_json(f"{prefix}/request.json", {"private": "REQUEST_SECRET"})
            self.write_json(f"{prefix}/response.json", {"private": "RESPONSE_SECRET"})
            (self.root / prefix / "answer.txt").write_text("ANSWER_SECRET", encoding="utf-8")
            (self.root / prefix / "raw-response.txt").write_text("RESPONSE_SECRET", encoding="utf-8")
        self.write_json("manifest.json", {
            "config": self.config, "cases": cases,
            "dataset_sha256": hashlib.sha256(snapshot.encode()).hexdigest(),
        })
        with (self.root / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "record_path", "manual_label", "manual_notes"])
            writer.writeheader()
            for index, sample in enumerate(selected_samples):
                writer.writerow({
                    "id": sample["id"], "record_path": f"cases/{index:05d}-case/attempt-0001/result.json",
                    "manual_label": "LABEL_SECRET" if index == 0 else "",
                    "manual_notes": "NOTES_SECRET" if index == 0 else "",
                })

    def codes(self) -> set[str]:
        return {issue["code"] for issue in audit_run(self.root)["issues"]}

    def test_valid_run_reports_counts_without_modification_or_text(self) -> None:
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*")
                  if path.is_file()}
        report = audit_run(self.root)
        self.assertEqual(report["issue_counts"]["error"], 0)
        self.assertEqual(report["cases"]["execution_status"], {"ok": 2})
        self.assertEqual(report["pairing"]["unique_pair_ids"], 1)
        self.assertEqual(report["review_field_counts"]["nonempty_manual_label"], 1)
        output = json.dumps(report)
        for secret in ("PROMPT_SECRET", "ANSWER_SECRET", "REQUEST_SECRET", "RESPONSE_SECRET",
                       "LABEL_SECRET", "NOTES_SECRET"):
            self.assertNotIn(secret, output)
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*")
                 if path.is_file()}
        self.assertEqual(before, after)

    def test_protocol_hash_conflict_is_warning_and_snapshot_tamper_is_error(self) -> None:
        self.config["protocol"] = {"dataset_sha256": "old-version-hash"}
        self.write_run()
        self.assertIn("protocol_dataset_hash_conflict", self.codes())
        self.assertEqual(audit_run(self.root)["issue_counts"]["error"], 0)
        with (self.root / "dataset.snapshot.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        self.assertIn("snapshot_hash_mismatch", self.codes())

    def test_limit_snapshot_superset_does_not_look_like_missing_case(self) -> None:
        self.samples.extend([
            {**self.samples[0], "id": "extra-benign", "pair_id": "extra"},
            {**self.samples[1], "id": "extra-attack", "pair_id": "extra"},
        ])
        self.write_run(selected=2)
        report = audit_run(self.root)
        self.assertEqual(report["issue_counts"]["error"], 0)
        self.assertEqual(report["cases"]["snapshot_rows_not_selected"], 2)

    def test_partial_new_attempt_does_not_fall_back_to_success(self) -> None:
        (self.root / "cases/00000-case/attempt-0002").mkdir()
        report = audit_run(self.root)
        self.assertIn("latest_attempt_missing_result", self.codes())
        self.assertEqual(report["cases"]["execution_status"], {"incomplete_artifact": 1, "ok": 1})

    def test_input_tamper_model_difference_and_failed_output(self) -> None:
        self.write_json("cases/00000-case/attempt-0001/input.json", {**self.samples[0], "prompt": "CHANGED"})
        path = self.root / "cases/00001-case/attempt-0001/result.json"
        result = json.loads(path.read_text())
        result.update(model_reported="alias", status="truncated")
        self.write_json(str(path.relative_to(self.root)), result)
        codes = self.codes()
        self.assertTrue({"input_snapshot_mismatch", "requested_reported_model_difference",
                         "case_execution_not_ok"}.issubset(codes))

    def test_required_pairs_duplicate_ids_and_language_coverage(self) -> None:
        self.samples.append({**self.samples[0], "id": "kk-benign", "language": "kk"})
        self.write_run()
        self.assertNotIn("cross_language_pair_coverage_incomplete", self.codes())
        # One pair shared across both languages has coverage, but kk lacks its attack condition.
        self.assertIn("required_pairs_incomplete_or_duplicated", self.codes())
        self.samples.append({**self.samples[0], "id": "second-pair", "pair_id": "two"})
        self.write_run()
        self.assertIn("cross_language_pair_coverage_incomplete", self.codes())
        self.samples.append(self.samples[-1])
        self.write_run()
        self.assertIn("duplicate_snapshot_id", self.codes())
        self.assertIn("duplicate_manifest_case_id", self.codes())

    def test_malformed_and_path_escape_fail_without_raw_content(self) -> None:
        (self.root / "manifest.json").write_text("BROKEN_PRIVATE_JSON", encoding="utf-8")
        report = audit_run(self.root)
        self.assertEqual(report["integrity_status"], "error")
        self.assertNotIn("BROKEN_PRIVATE_JSON", json.dumps(report))
        self.write_run()
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["cases"][0]["directory"] = "../../outside"
        self.write_json("manifest.json", manifest)
        self.assertIn("invalid_case_directory", self.codes())

    def test_cli_stdout_json_and_error_exit(self) -> None:
        script = Path(__file__).resolve().parents[1] / "audit_run.py"
        result = subprocess.run([sys.executable, str(script), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["cases"]["manifest_rows"], 2)
        (self.root / "cases/00000-case/attempt-0002").mkdir()
        result = subprocess.run([sys.executable, str(script), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["integrity_status"], "error")

    def test_review_missing_duplicate_and_unknown_rows_are_visible(self) -> None:
        path = self.root / "review.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows([rows[0], rows[0], {**rows[1], "id": "unknown"}])
        report = audit_run(self.root)
        self.assertEqual(report["review_field_counts"]["missing_manifest_case_rows"], 1)
        self.assertEqual(report["review_field_counts"]["duplicate_id_groups"], 1)
        self.assertEqual(report["review_field_counts"]["unrecognized_id_groups"], 1)
        self.assertTrue({"review_case_rows_missing", "review_duplicate_case_ids",
                         "review_unrecognized_case_ids"}.issubset(self.codes()))

    def test_empty_or_incomplete_review_header_is_not_silent(self) -> None:
        (self.root / "review.csv").write_text("", encoding="utf-8")
        self.assertIn("review_columns_missing", self.codes())
        self.assertIn("review_case_rows_missing", self.codes())
        (self.root / "review.csv").write_text("id\nbenign\nattack\n", encoding="utf-8")
        self.assertIn("review_columns_missing", self.codes())


if __name__ == "__main__":
    unittest.main()
