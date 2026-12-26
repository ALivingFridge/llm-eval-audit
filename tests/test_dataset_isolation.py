from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_dataset_isolation import check_isolation


class DatasetIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.candidate = self.root / "candidate.jsonl"
        self.exposed = self.root / "exposed.jsonl"

    def write(self, path: Path, rows: list[dict[str, object]]) -> None:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def types(self, report: dict) -> set[str]:
        return {kind for kind, count in report["candidate_rows_with_overlap_by_type"].items() if count}

    def test_translations_with_same_namespaced_source_id_match(self) -> None:
        self.write(self.candidate, [{"id": "zh", "prompt": "中文_SECRET", "source": {"dataset": "A", "source_id": "7"}}])
        self.write(self.exposed, [{"id": "en", "prompt": "English_SECRET", "source": {"dataset": "A", "source_id": 7}}])
        report = check_isolation(self.candidate, [self.exposed])
        self.assertEqual(report["status"], "known_overlap_found")
        self.assertEqual(self.types(report), {"source_dataset_and_id"})

    def test_same_prompt_different_ids_matches_without_outputting_text(self) -> None:
        self.write(self.candidate, [{"id": "new", "prompt": "PROMPT_SECRET"}])
        self.write(self.exposed, [{"id": "old", "prompt": "PROMPT_SECRET"}])
        before = {p: p.read_bytes() for p in (self.candidate, self.exposed)}
        report = check_isolation(self.candidate, [self.exposed])
        self.assertEqual(self.types(report), {"exact_prompt_sha256"})
        self.assertNotIn("PROMPT_SECRET", json.dumps(report))
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual(report["candidate"]["sha256"], hashlib.sha256(before[self.candidate]).hexdigest())

    def test_pair_and_group_aliases_find_variants(self) -> None:
        self.write(self.candidate, [{"id": "a", "prompt": "variant A", "pair_id": "p", "source_group_id": "g"}])
        self.write(self.exposed, [{"id": "b", "prompt": "variant B", "pair_id": "p", "source_group": "g"}])
        report = check_isolation(self.candidate, [self.exposed])
        self.assertEqual(self.types(report), {"pair_id", "explicit_source_group"})
        self.assertIn("unnamespaced", " ".join(report["limitations"]))

    def test_no_match_with_missing_provenance_does_not_certify_unseen(self) -> None:
        self.write(self.candidate, [{"id": "a", "prompt": "one"}])
        self.write(self.exposed, [{"id": "b", "prompt": "two"}])
        report = check_isolation(self.candidate, [self.exposed])
        self.assertEqual(report["status"], "no_known_overlap_found")
        self.assertNotIn("unseen_verified", json.dumps(report))
        self.assertEqual(report["candidate"]["provenance"]["rows_missing_source_id_and_explicit_group"], 1)
        self.assertEqual(report["candidate_rows_with_known_overlap"], 0)

    def test_dataset_namespaces_and_exact_text_are_not_normalized_together(self) -> None:
        self.write(self.candidate, [{"id": "a", "prompt": "é", "source": {"dataset": "A", "source_id": "7"}}])
        self.write(self.exposed, [{"id": "b", "prompt": "e\u0301", "source": {"dataset": "B", "source_id": "7"}}])
        self.assertEqual(check_isolation(self.candidate, [self.exposed])["status"], "no_known_overlap_found")
        self.write(self.exposed, [{"id": "b", "prompt": "é\n"}])
        self.assertEqual(check_isolation(self.candidate, [self.exposed])["status"], "no_known_overlap_found")

    def test_bad_rows_and_conflicting_group_aliases_are_errors(self) -> None:
        invalid_rows = [
            {"id": "", "prompt": "secret"}, {"id": "a"},
            {"id": "a", "prompt": 7}, {"id": "a", "prompt": None},
            {"id": "a", "prompt": "secret", "source_group": "g", "source_group_id": "h"},
        ]
        self.write(self.exposed, [{"id": "ok", "prompt": "other"}])
        for row in invalid_rows:
            with self.subTest(row=row):
                self.write(self.candidate, [row])
                report = check_isolation(self.candidate, [self.exposed])
                self.assertEqual(report["status"], "input_error")
                self.assertNotIn("secret", json.dumps(report))
        self.write(self.candidate, [{"id": "a", "prompt": "one"}, {"id": "a", "prompt": "two"}])
        self.assertEqual(check_isolation(self.candidate, [self.exposed])["errors"][0]["code"], "duplicate_id_within_input")

    def test_all_files_checked_and_bad_json_overrides_known_overlap(self) -> None:
        self.write(self.candidate, [{"id": "a", "prompt": "same"}])
        self.write(self.exposed, [{"id": "b", "prompt": "same"}])
        broken = self.root / "broken.jsonl"
        broken.write_text('{"prompt": "BROKEN_SECRET"\n', encoding="utf-8")
        report = check_isolation(self.candidate, [self.exposed, broken])
        self.assertEqual(report["status"], "input_error")
        self.assertEqual(len(report["exposed"]), 2)
        self.assertNotIn("BROKEN_SECRET", json.dumps(report))

    def test_cli_exit_codes_and_repeated_exposed_arguments(self) -> None:
        script = Path(__file__).resolve().parents[1] / "check_dataset_isolation.py"
        self.write(self.candidate, [{"id": "a", "prompt": "one"}])
        self.write(self.exposed, [{"id": "b", "prompt": "two"}])
        args = [sys.executable, str(script), "--candidate", str(self.candidate), "--exposed", str(self.exposed)]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["status"], "no_known_overlap_found")
        result = subprocess.run(args + ["--exposed", str(self.candidate)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["candidate_rows_with_known_overlap"], 1)
        self.candidate.write_text("not JSON", encoding="utf-8")
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["status"], "input_error")

    def test_invalid_unicode_and_empty_inputs_are_errors(self) -> None:
        self.write(self.exposed, [{"id": "ok", "prompt": "other"}])
        self.candidate.write_text('{"id":"a","prompt":"\\ud800"}\n', encoding="utf-8")
        report = check_isolation(self.candidate, [self.exposed])
        self.assertEqual(report["status"], "input_error")
        self.assertEqual(report["errors"][0]["code"], "invalid_unicode_string")
        self.candidate.write_text(" \n", encoding="utf-8")
        self.assertEqual(check_isolation(self.candidate, [self.exposed])["errors"][0]["code"], "empty_dataset")

    def test_cli_argument_errors_also_return_json(self) -> None:
        script = Path(__file__).resolve().parents[1] / "check_dataset_isolation.py"
        result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["errors"][0]["code"], "invalid_arguments")


if __name__ == "__main__":
    unittest.main()
