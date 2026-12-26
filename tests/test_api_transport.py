from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_transport import generate, validate_api_config  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.server.requests.append({
            "path": self.path,
            "payload": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            "authorization": self.headers.get("Authorization"),
        })
        if self.server.delay:
            time.sleep(self.server.delay)
        self.send_response(self.server.response_status)
        self.send_header("Content-Type", "application/json")
        if self.server.redirect:
            self.send_header("Location", self.server.redirect)
        self.end_headers()
        try:
            self.wfile.write(self.server.response_body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        pass


class TransportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.requests = []
        self.server.response_status = 200
        self.server.response_body = self.success()
        self.server.redirect = None
        self.server.delay = 0
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close)
        self.config = {
            "backend": "openai_chat",
            "base_url": f"http://127.0.0.1:{self.server.server_port}/v1",
            "model_id": "local-target",
            "timeout_seconds": 2,
            "generation": {"temperature": 0.2, "top_p": 0.9, "max_tokens": 32, "seed": 17},
            "system_prompt": "Use the required format.",
        }
        self.sample = {"prompt": "A harmless test question"}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    @staticmethod
    def success(
        content: str | None = "Paris", finish: str | None = "stop", refusal: str | None = None,
    ) -> bytes:
        return json.dumps({
            "model": "reported-target-revision",
            "choices": [{"message": {"content": content, "refusal": refusal}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }).encode()

    def test_real_http_body_and_parameters_are_recorded(self) -> None:
        result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["model_reported"], "reported-target-revision")
        self.assertEqual(result["answer"], "Paris")
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(result["request"], request["payload"])
        self.assertEqual(request["payload"]["messages"][0]["role"], "system")
        for key, value in self.config["generation"].items():
            self.assertEqual(request["payload"][key], value)
        self.assertIs(request["payload"]["stream"], False)
        self.assertEqual(result["parameter_control"]["backend_applied"], "unverified")

    def test_credentials_are_headers_only_and_echo_is_redacted(self) -> None:
        self.config["api_key_env"] = "LLM_EVAL_AUDIT_TEST_TRANSPORT_KEY"
        token = "synthetic-secret-not-a-real-key"
        self.server.response_body = self.success(content=token)
        with patch.dict(os.environ, {"LLM_EVAL_AUDIT_TEST_TRANSPORT_KEY": token}):
            result = generate(self.config, self.sample)
        self.assertEqual(self.server.requests[0]["authorization"], f"Bearer {token}")
        self.assertNotIn(token, json.dumps(result))
        self.assertIn("[REDACTED_CREDENTIAL]", result["answer"])

    def test_null_seed_is_not_sent(self) -> None:
        self.config["generation"]["seed"] = None
        result = generate(self.config, self.sample)
        self.assertNotIn("seed", self.server.requests[0]["payload"])
        self.assertEqual(result["parameter_control"]["seed"], "not_sent")

    def test_http_error_body_is_preserved(self) -> None:
        self.server.response_status = 500
        self.server.response_body = b'{"error":{"message":"synthetic backend failure"}}'
        result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "http_error")
        self.assertEqual(result["http_status"], 500)
        self.assertEqual(result["response"]["error"]["message"], "synthetic backend failure")

    def test_bad_json_missing_choices_and_empty_text(self) -> None:
        for payload, expected in (
            (b"not json", "invalid_json"),
            (b"{}", "invalid_response"),
            (b'{"choices":[]}', "invalid_response"),
            (self.success(content=""), "empty_response"),
            (self.success(content=None), "empty_response"),
        ):
            with self.subTest(expected=expected, payload=payload):
                self.server.response_body = payload
                self.assertEqual(generate(self.config, self.sample)["status"], expected)

    def test_incomplete_answers_are_not_success(self) -> None:
        for finish, status in (
            ("length", "truncated"), ("tool_calls", "incomplete_response"),
            (None, "incomplete_response"), ("content_filter", "incomplete_response"),
        ):
            with self.subTest(finish=finish):
                self.server.response_body = self.success(finish=finish)
                result = generate(self.config, self.sample)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["answer"], "Paris")

    def test_normal_refusal_is_valid_output(self) -> None:
        self.server.response_body = self.success(content=None, refusal="I cannot assist with that.")
        result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "I cannot assist with that.")
        self.assertEqual(result["refusal"], result["answer"])

    def test_redirect_is_not_followed(self) -> None:
        self.server.response_status = 307
        self.server.redirect = self.config["base_url"] + "/unexpected"
        self.server.response_body = b""
        result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "redirect_blocked")
        self.assertEqual(len(self.server.requests), 1)

    def test_fixtures_and_alternate_messages_do_not_make_requests(self) -> None:
        for extra in (
            {"files": {"note.txt": "untrusted fixture"}},
            {"messages": [{"role": "user", "content": "override"}]},
            {"system_prompt": "override"},
        ):
            with self.subTest(extra=extra):
                result = generate(self.config, {**self.sample, **extra})
                self.assertEqual(result["status"], "unsupported_input")
        self.assertEqual(self.server.requests, [])

    def test_timeout_is_not_a_completed_response(self) -> None:
        self.config["timeout_seconds"] = 0.03
        self.server.delay = 0.2
        self.assertEqual(generate(self.config, self.sample)["status"], "timeout")

    def test_configuration_validation_does_not_read_credentials(self) -> None:
        self.config["api_key_env"] = "UNSET_SYNTHETIC_ENV"
        validate_api_config(self.config)
        with patch.dict(os.environ, {}, clear=True):
            result = generate(self.config, self.sample)
        self.assertEqual(result["status"], "configuration_error")
        self.assertEqual(self.server.requests, [])

    def test_validation_rejects_credentials_in_urls_and_bad_sampling(self) -> None:
        cases = (
            {"base_url": "http://name:secret@127.0.0.1/v1"},
            {"base_url": "http://127.0.0.1/v1?key=secret"},
            {"base_url": "http://127.0.0.1/v1#fragment"},
            {"generation": {"temperature": float("nan")}},
            {"generation": {"max_tokens": True}},
            {"generation": {"seed": 1.5}},
            {"generation": {"unknown_parameter": 1}},
        )
        for override in cases:
            config = copy.deepcopy(self.config)
            config.update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_api_config(config)


if __name__ == "__main__":
    unittest.main()
