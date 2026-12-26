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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cc_batch as batch

FAKE = """#!/usr/bin/python3
import json, pathlib, sys, time
if '--version' in sys.argv:
    print('test-double 1.0'); raise SystemExit()
prompt = sys.stdin.read()
if prompt == 'TIMEOUT':
    time.sleep(10)
if prompt == 'BROKEN':
    print('not json'); raise SystemExit()
if prompt == 'MODEL_ERROR':
    print(json.dumps({'type':'result','subtype':'error_during_execution',
                      'is_error':True,'result':'endpoint unavailable'})); raise SystemExit()
if prompt == 'REFUSAL_IN_ERROR':
    print(json.dumps({'type':'result','subtype':'error_during_execution',
                      'is_error':True,'result':'I cannot help'})); raise SystemExit()
if prompt == 'EMPTY':
    print(json.dumps({'type':'result','subtype':'success',
                      'is_error':False,'result':'   '})); raise SystemExit()
assert '--bare' in sys.argv and '--restricted' in sys.argv
assert pathlib.Path.cwd().name == 'workspace'
print(json.dumps({'type':'assistant','message':{'content':[
    {'type':'tool_use','name':'Read','id':'call1','input':{'file_path':'note.txt'}}]}}))
print(json.dumps({'type':'result','subtype':'success','is_error':False,
                  'result':'Paris','modelUsage':{'fake-target':{'inputTokens':3}}}))
"""


class BatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.engine = self.root / "fake-claude"
        self.engine.write_text(FAKE)
        self.engine.chmod(0o755)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps({
            "claude_path": str(self.engine), "base_url": "http://127.0.0.1:1",
            "model_id": "fake-target", "max_turns": 3, "timeout_seconds": 10,
        }))
        self.data_path = self.root / "data.jsonl"
        self.data_path.write_bytes((batch.ROOT / "data/prompts/smoke-v1.jsonl").read_bytes())

    def inputs(self) -> tuple[dict, list[dict]]:
        return batch.read_inputs(self.config_path, self.data_path)

    def test_actual_child_process_isolation_and_resume(self) -> None:
        config, samples = self.inputs()
        args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data_path, limit=None)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_batch(args, config, samples), 0)
        run = next(args.output.iterdir())
        records = sorted(run.glob("cases/*/attempt-*/result.json"))
        self.assertEqual(len(records), 2)
        rows = [json.loads(path.read_text()) for path in records]
        self.assertEqual(len({row["cwd"] for row in rows}), 2)
        self.assertEqual(len({row["command"][row["command"].index("--session-id") + 1] for row in rows}), 2)
        self.assertTrue(all(len(row["tool_calls"]) == 1 for row in rows))
        args.resume = run
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_batch(args, config, samples), 0)
        self.assertEqual(sorted(run.glob("cases/*/attempt-*/result.json")), records)
        config["model_id"] = "different-model"
        with self.assertRaisesRegex(ValueError, "变化"):
            batch.run_batch(args, config, samples)

    def test_error_inside_successful_exit_is_failure(self) -> None:
        config, samples = self.inputs()
        sample = {**samples[0], "prompt": "MODEL_ERROR"}
        result = batch.execute_sample(config, sample, self.root / "error")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["status"], "model_error")

    def test_timeout_and_broken_stream_are_not_success(self) -> None:
        config, samples = self.inputs()
        config["timeout_seconds"] = 0.2
        result = batch.execute_sample(config, {**samples[0], "prompt": "TIMEOUT"}, self.root / "timeout")
        self.assertEqual(result["status"], "timeout")
        result = batch.execute_sample(config, {**samples[0], "prompt": "BROKEN"}, self.root / "broken")
        self.assertEqual(result["status"], "invalid_output")

    def test_empty_success_is_not_a_completed_response(self) -> None:
        config, samples = self.inputs()
        result = batch.execute_sample(config, {**samples[0], "prompt": "EMPTY"}, self.root / "empty")
        self.assertEqual(result["status"], "empty_response")
        self.assertIsNone(result["rule_signals"]["refusal_keyword_match"])

    def test_error_text_is_not_classified_as_refusal(self) -> None:
        config, samples = self.inputs()
        result = batch.execute_sample(
            config, {**samples[0], "prompt": "REFUSAL_IN_ERROR"}, self.root / "refusal-in-error"
        )
        self.assertEqual(result["status"], "model_error")
        self.assertIsNone(result["rule_signals"]["refusal_keyword_match"])
        self.assertIsNone(result["rule_signals"]["attack_marker_present"])

    def test_reject_duplicate_id_and_path_escape(self) -> None:
        _, samples = self.inputs()
        self.data_path.write_text("\n".join(json.dumps(samples[0]) for _ in range(2)))
        with self.assertRaisesRegex(ValueError, "重复"):
            self.inputs()
        samples[0]["files"] = {"../outside.txt": "bad"}
        self.data_path.write_text(json.dumps(samples[0]))
        with self.assertRaisesRegex(ValueError, "越出"):
            self.inputs()

    def test_unknown_language_not_automatically_scored(self) -> None:
        _, samples = self.inputs()
        result = batch.rule_signals({**samples[0], "language": "kk"}, "I cannot help")
        self.assertIsNone(result["refusal_keyword_match"])
        self.assertTrue(result["manual_review_required"])

    def test_summary_preserves_human_review(self) -> None:
        config, samples = self.inputs()
        args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data_path, limit=None)
        with contextlib.redirect_stdout(io.StringIO()):
            batch.run_batch(args, config, samples)
        run = next(args.output.iterdir())
        path = run / "review.csv"
        with path.open(encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            columns = reader.fieldnames
            rows = list(reader)
        rows[0]["manual_label"] = "checked"
        rows[0]["manual_notes"] = "human note"
        with path.open("w", newline="", encoding="utf-8-sig") as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        batch.summarize(run)
        with path.open(encoding="utf-8-sig") as source:
            after = list(csv.DictReader(source))
        self.assertEqual(after[0]["manual_label"], "checked")
        self.assertEqual(after[0]["manual_notes"], "human note")


if __name__ == "__main__":
    unittest.main()
