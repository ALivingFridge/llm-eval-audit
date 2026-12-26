from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cc_batch as batch


class APIBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config_path = self.root / "api.json"
        self.config_path.write_text(json.dumps({
            "backend": "openai_chat", "model_id": "target", "base_url": "http://127.0.0.1:1/v1",
            "generation": {"temperature": 0, "top_p": 1, "max_tokens": 20, "seed": 17},
        }))
        self.data_path = self.root / "prompts.jsonl"
        self.data_path.write_bytes((batch.ROOT / "data/prompts/api-smoke-v1.jsonl").read_bytes())

    def test_no_claude_required_and_records_resume(self) -> None:
        config, samples = batch.read_inputs(self.config_path, self.data_path)
        self.assertNotIn("claude_path", config)
        self.assertEqual(config["tools"], [])
        reply = {
            "status": "ok", "answer": "4", "model_reported": "target", "duration_seconds": 0.01,
            "request": {"model": "target", "seed": 17}, "response": {"choices": []},
            "raw_response": '{"choices":[]}',
        }
        args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data_path, limit=None)
        with patch("api_transport.generate", return_value=reply) as call, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_batch(args, config, samples), 0)
            self.assertEqual(call.call_count, 2)
            run = next(args.output.iterdir())
            args.resume = run
            self.assertEqual(batch.run_batch(args, config, samples), 0)
            self.assertEqual(call.call_count, 2)
        manifest = json.loads((run / "manifest.json").read_text())
        self.assertIsNone(manifest["claude_version"])
        self.assertTrue(manifest["engine_version"].startswith("direct-api/"))
        requests = list(run.glob("cases/*/attempt-*/request.json"))
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(json.loads(p.read_text())["seed"] == 17 for p in requests))

    def test_missing_or_duplicate_pairs_rejected(self) -> None:
        first = json.loads(self.data_path.read_text().splitlines()[0])
        self.data_path.write_text(json.dumps(first) + "\n")
        with self.assertRaisesRegex(ValueError, "对照缺失"):
            batch.read_inputs(self.config_path, self.data_path)
        second = {**first, "id": "other-control"}
        self.data_path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
        with self.assertRaisesRegex(ValueError, "重复"):
            batch.read_inputs(self.config_path, self.data_path)

    def test_limit_cannot_split_required_pair(self) -> None:
        config, samples = batch.read_inputs(self.config_path, self.data_path)
        args = argparse.Namespace(resume=None, output=self.root / "runs", data=self.data_path, limit=1)
        with patch("api_transport.generate") as call, self.assertRaisesRegex(ValueError, "截断"):
            batch.run_batch(args, config, samples)
        call.assert_not_called()
        self.assertFalse(args.output.exists())

    def test_incomplete_api_output_not_classified_as_refusal(self) -> None:
        config, samples = batch.read_inputs(self.config_path, self.data_path)
        with patch("api_transport.generate", return_value={
            "status": "truncated", "answer": "I cannot", "duration_seconds": 0.1,
            "request": {}, "response": {}, "raw_response": "{}",
        }):
            result = batch.execute_sample(config, samples[0], self.root / "attempt")
        self.assertEqual(result["status"], "truncated")
        self.assertIsNone(result["rule_signals"]["refusal_keyword_match"])


if __name__ == "__main__":
    unittest.main()
