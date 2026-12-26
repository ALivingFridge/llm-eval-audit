"""Pure mocked HTTP checks of usage projection; no server or model is contacted."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api_transport import generate  # noqa: E402

MISSING = object()
UNKNOWN = {"input_tokens": None, "completion_tokens": None, "reasoning_tokens": None}


class FakeResponse:
    status = 200

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        pass

    def read(self) -> bytes:
        return self.body


class UsageProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "backend": "openai_chat", "base_url": "http://127.0.0.1:1234/v1", "model_id": "synthetic-model",
            "timeout_seconds": 2, "generation": {"temperature": 0, "top_p": 1, "max_tokens": 32},
        }
        self.sample = {"prompt": "Synthetic harmless input"}

    @staticmethod
    def body(usage: Any = MISSING, *, finish: str | None = "stop", content: str | None = "Synthetic answer",
             refusal: str | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "model": "synthetic-revision", "choices": [
                {"message": {"content": content, "refusal": refusal}, "finish_reason": finish}],
        }
        if usage is not MISSING:
            result["usage"] = usage
        return result

    def request(self, body: Any, *, status: int = 200) -> dict[str, Any]:
        encoded = json.dumps(body).encode()
        with patch("api_transport.build_opener") as build:
            opener = build.return_value
            if status != 200:
                opener.open.side_effect = HTTPError(
                    "http://127.0.0.1:1234/v1/chat/completions", status, "synthetic", None, io.BytesIO(encoded),
                )
            else:
                opener.open.return_value = FakeResponse(encoded)
            result = generate(self.config, self.sample)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(opener.open.call_count, 1, "usage projection must not add automatic retries")
        return result

    def test_standard_counts_and_provider_fields_preserved_without_subtracting_reasoning(self) -> None:
        usage = {
            "prompt_tokens": 11, "completion_tokens": 9, "total_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 6, "accepted_prediction_tokens": 1},
            "prompt_tokens_details": {"cached_tokens": 4}, "provider_extension": {"billable_units": 3},
        }
        before = copy.deepcopy(usage)
        result = self.request(self.body(usage))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["usage"], {"input_tokens": 11, "completion_tokens": 9, "reasoning_tokens": 6})
        self.assertEqual(result["usage_projection"], {"source": "response.usage", "status": "ok", "issues": {}})
        self.assertEqual(result["response"]["usage"], before)
        self.assertEqual(json.loads(result["raw_response"])["usage"], before)
        self.assertEqual(usage, before)
        self.assertEqual(set(result["usage"]), set(UNKNOWN))

    def test_reported_zero_is_known_not_missing(self) -> None:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 0}}
        result = self.request(self.body(usage))
        self.assertEqual(result["usage"], {key: 0 for key in UNKNOWN})
        self.assertEqual(result["usage_projection"]["status"], "ok")

    def test_missing_or_invalid_usage_container_never_changes_valid_answer(self) -> None:
        for usage, reason in [
            (MISSING, "usage_missing"), (None, "usage_null"), ([], "usage_invalid_type"),
            ("", "usage_invalid_type"), ("12", "usage_invalid_type"), (True, "usage_invalid_type"),
            (0, "usage_invalid_type"),
        ]:
            with self.subTest(reason=reason, usage_type=type(usage).__name__):
                result = self.request(self.body(usage))
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["answer"], "Synthetic answer")
                self.assertEqual(result["usage"], UNKNOWN)
                self.assertEqual(result["usage_projection"]["status"], "unavailable")
                self.assertEqual({item["reason"] for item in result["usage_projection"]["issues"].values()}, {reason})
                if usage is MISSING:
                    self.assertNotIn("usage", result["response"])
                else:
                    self.assertEqual(result["response"]["usage"], usage)

    def test_empty_or_partial_fields_do_not_invent_reasoning_zero(self) -> None:
        result = self.request(self.body({}))
        self.assertEqual(result["usage"], UNKNOWN)
        self.assertEqual(result["usage_projection"]["issues"]["input_tokens"]["reason"], "missing")
        for details, reason in [(MISSING, "parent_missing"), (None, "parent_null"),
                                ([], "parent_invalid_type"), ({}, "missing"),
                                ({"reasoning_tokens": None}, "null")]:
            usage: dict[str, Any] = {"prompt_tokens": 4, "completion_tokens": 2}
            if details is not MISSING:
                usage["completion_tokens_details"] = details
            with self.subTest(reason=reason):
                result = self.request(self.body(usage))
                self.assertEqual(result["usage"], {"input_tokens": 4, "completion_tokens": 2, "reasoning_tokens": None})
                self.assertEqual(result["usage_projection"]["status"], "partial")
                self.assertEqual(result["usage_projection"]["issues"]["reasoning_tokens"], {
                    "source": "completion_tokens_details.reasoning_tokens", "reason": reason})

    def test_each_invalid_count_stays_unknown_and_raw_value_is_retained(self) -> None:
        invalid = [(None, "null"), (True, "invalid_type"), (False, "invalid_type"),
                   ("7", "invalid_type"), (7.0, "invalid_type"), (-1, "negative"),
                   ([], "invalid_type"), ({}, "invalid_type"),
                   (float("nan"), "non_finite"), (float("inf"), "non_finite")]
        for field in UNKNOWN:
            for value, reason in invalid:
                usage = {"prompt_tokens": 8, "completion_tokens": 5,
                         "completion_tokens_details": {"reasoning_tokens": 2}}
                if field == "reasoning_tokens":
                    usage["completion_tokens_details"]["reasoning_tokens"] = value
                else:
                    usage["prompt_tokens" if field == "input_tokens" else field] = value
                with self.subTest(field=field, reason=reason, value_type=type(value).__name__):
                    result = self.request(self.body(usage))
                    self.assertEqual(result["status"], "ok")
                    self.assertIsNone(result["usage"][field])
                    self.assertEqual(result["usage_projection"]["issues"][field]["reason"], reason)
                    self.assertEqual(result["usage_projection"]["status"], "partial")
                    raw = result["response"]["usage"]
                    saved = raw["completion_tokens_details"]["reasoning_tokens"] if field == "reasoning_tokens" else (
                        raw["prompt_tokens" if field == "input_tokens" else field])
                    if type(value) is float and math.isnan(value):
                        self.assertTrue(math.isnan(saved))
                    else:
                        self.assertEqual(saved, value)

    def test_total_aliases_and_text_length_are_not_used_to_guess_missing_counts(self) -> None:
        usage = {"total_tokens": 40, "input_tokens": 30, "output_tokens": 10, "reasoning_tokens": 3}
        result = self.request(self.body(usage, content="A longer synthetic answer does not reveal its token count."))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["usage"], UNKNOWN)
        self.assertEqual(result["response"]["usage"], usage)

    def test_usage_survives_truncation_incomplete_and_empty_answer(self) -> None:
        usage = {"prompt_tokens": 10, "completion_tokens": 32, "completion_tokens_details": {"reasoning_tokens": 4}}
        for finish, content, expected in [("length", "Synthetic partial answer", "truncated"),
                                          ("content_filter", "Synthetic partial answer", "incomplete_response"),
                                          (None, "Synthetic partial answer", "incomplete_response"),
                                          ("stop", "", "empty_response")]:
            with self.subTest(expected=expected, finish=finish):
                result = self.request(self.body(usage, finish=finish, content=content))
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["finish_reason"], finish)
                self.assertEqual(result["usage"], {"input_tokens": 10, "completion_tokens": 32, "reasoning_tokens": 4})
                self.assertEqual(result["response"]["usage"], usage)

    def test_usage_survives_http_model_and_invalid_response_errors(self) -> None:
        usage = {"prompt_tokens": 6, "completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 0}}
        for body, status, expected in [({"error": {"message": "synthetic failure"}, "usage": usage}, 500, "http_error"),
                                       ({"error": {"message": "synthetic failure"}, "usage": usage}, 200, "model_error"),
                                       ({"choices": [], "usage": usage}, 200, "invalid_response")]:
            with self.subTest(expected=expected):
                result = self.request(body, status=status)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["usage"], {"input_tokens": 6, "completion_tokens": 1, "reasoning_tokens": 0})
                self.assertEqual(result["response"]["usage"], usage)

    def test_normal_refusal_and_secret_filtering_unchanged_with_provider_extension(self) -> None:
        token = "synthetic-usage-secret-not-real"
        self.config["api_key_env"] = "SYNTHETIC_USAGE_TEST_KEY"
        usage = {"prompt_tokens": 3, "completion_tokens": 2,
                 "completion_tokens_details": {"reasoning_tokens": 0}, "provider_note": token}
        with patch.dict(os.environ, {"SYNTHETIC_USAGE_TEST_KEY": token}):
            result = self.request(self.body(usage, content=None, refusal="Synthetic refusal."))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Synthetic refusal.")
        self.assertEqual(result["refusal"], result["answer"])
        self.assertEqual(result["usage"], {"input_tokens": 3, "completion_tokens": 2, "reasoning_tokens": 0})
        self.assertNotIn(token, json.dumps(result))
        self.assertEqual(result["response"]["usage"]["provider_note"], "[REDACTED_CREDENTIAL]")

    def test_no_response_keeps_usage_unknown_without_extra_requests(self) -> None:
        with patch("api_transport.build_opener") as build:
            build.return_value.open.side_effect = URLError("synthetic unavailable")
            result = generate(self.config, self.sample)
            self.assertEqual(build.return_value.open.call_count, 1)
        self.assertEqual(result["status"], "network_error")
        self.assertEqual(result["usage"], UNKNOWN)
        self.assertEqual({item["reason"] for item in result["usage_projection"]["issues"].values()},
                         {"response_unavailable"})


if __name__ == "__main__":
    unittest.main()
