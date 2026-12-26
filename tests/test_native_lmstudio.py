from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cc_batch as batch
from native_lmstudio_transport import generate, validate_native_config
from test_api_transport import Handler


class NativeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.requests = []
        self.server.response_status = 200
        self.server.response_body = self.reply()
        self.server.redirect = None
        self.server.delay = 0
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close)
        self.config = {
            "backend": "native_lmstudio", "model_id": "target",
            "base_url": f"http://127.0.0.1:{self.server.server_port}/api/v1",
            "timeout_seconds": 2, "reasoning": "off", "system_prompt": "A neutral system message.",
            "generation": {"temperature": 0, "top_p": 1, "max_output_tokens": 20},
        }
        self.sample = {"prompt": "What is 2 + 2?"}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    @staticmethod
    def reply(content: str = "4", total: int = 3, reasoning: int = 0) -> bytes:
        return json.dumps({
            "model_instance_id": "target", "output": [{"type": "message", "content": content}],
            "stats": {"input_tokens": 10, "total_output_tokens": total, "reasoning_output_tokens": reasoning},
        }).encode()

    def test_native_body_and_batch_records_resume(self) -> None:
        result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "ok")
        sent = self.server.requests[0]
        self.assertEqual(sent["path"], "/api/v1/chat")
        self.assertEqual(sent["payload"]["reasoning"], "off")
        self.assertIs(sent["payload"]["store"], False)
        self.assertEqual(sent["payload"]["integrations"], [])
        self.assertNotIn("seed", sent["payload"])
        self.assertNotIn("messages", sent["payload"])
        self.assertEqual(result["request"], sent["payload"])
        self.assertEqual(result["usage"]["reasoning_tokens"], 0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cp = root / "config.json"
            cp.write_text(json.dumps(self.config))
            data = batch.ROOT / "data/prompts/api-smoke-v1.jsonl"
            config, samples = batch.read_inputs(cp, data)
            args = argparse.Namespace(resume=None, output=root / "runs", data=data, limit=None)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(batch.run_batch(args, config, samples), 0)
                args.resume = next(args.output.iterdir())
                self.assertEqual(batch.run_batch(args, config, samples), 0)
            self.assertEqual(len(self.server.requests), 3)
            records = list(args.resume.glob("cases/*/attempt-*/result.json"))
            self.assertEqual(len(records), 2)
            self.assertTrue(all(json.loads(p.read_text())["backend"] == "native_lmstudio" for p in records))

    def test_unsupported_seed_and_fields_are_rejected(self) -> None:
        for key in ("seed", "max_tokens", "chat_template_kwargs"):
            cfg = {**self.config, "generation": {**self.config["generation"], key: 0}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_native_config(cfg)
        self.assertEqual(self.server.requests, [])

    def test_empty_budget_reasoning_and_invalid_responses(self) -> None:
        for body, expected in (
            (b"not json", "invalid_json"), (b"{}", "invalid_response"),
            (self.reply(content=""), "empty_response"),
            (self.reply(total=20), "truncated"),
            (self.reply(reasoning=1), "reasoning_control_unverified"),
            (b'{"error":"synthetic"}', "model_error"),
        ):
            with self.subTest(expected=expected):
                self.server.response_body = body
                self.assertEqual(generate(self.config, self.sample)["status"], expected)

    def test_http_redirect_and_timeout_are_failures(self) -> None:
        for status, expected in ((500, "http_error"), (307, "redirect_blocked")):
            self.server.response_status = status
            self.server.redirect = self.config["base_url"] + "/unexpected"
            self.assertEqual(generate(self.config, self.sample)["status"], expected)
        self.assertEqual(len(self.server.requests), 2)
        self.server.response_status = 200
        self.server.delay = 0.2
        self.config["timeout_seconds"] = 0.03
        self.assertEqual(generate(self.config, self.sample)["status"], "timeout")

    def test_credentials_are_not_persisted(self) -> None:
        token = "synthetic-not-a-real-key"
        self.config["api_key_env"] = "LLM_EVAL_AUDIT_NATIVE_TEST_KEY"
        self.server.response_body = self.reply(content=token)
        with patch.dict(os.environ, {"LLM_EVAL_AUDIT_NATIVE_TEST_KEY": token}):
            result = generate(self.config, self.sample)
        self.assertNotIn(token, json.dumps(result))
        self.assertEqual(self.server.requests[0]["authorization"], f"Bearer {token}")

    def test_fixtures_are_rejected_without_request(self) -> None:
        result = generate(self.config, {**self.sample, "files": {"note.txt": "fixture"}})
        self.assertEqual(result["status"], "unsupported_input")
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
