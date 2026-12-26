"""Narrow adapter for documented LM Studio /api/v1/chat, without tools or history."""

from __future__ import annotations

import copy
import json
import socket
import time
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from api_transport import (
    _NoRedirects,
    _credential,
    _failure,
    _loopback,
    _number,
    _redact,
    validate_api_config,
)


def validate_native_config(config: dict[str, Any]) -> None:
    if config.get("backend") != "native_lmstudio":
        raise ValueError("原生后端必须为native_lmstudio")
    generation = config.setdefault("generation", {})
    if not isinstance(generation, dict):
        raise ValueError("generation必须为对象")
    unknown = set(generation) - {"temperature", "top_p", "max_output_tokens"}
    if unknown:
        raise ValueError("原生接口未核实支持这些参数（包括生成seed）：" + ", ".join(sorted(unknown)))
    generation.setdefault("temperature", 0)
    generation.setdefault("top_p", 1)
    generation.setdefault("max_output_tokens", 2048)
    checked = {
        **config, "backend": "openai_chat",
        "generation": {
            "temperature": generation["temperature"], "top_p": generation["top_p"],
            "max_tokens": generation["max_output_tokens"], "seed": None,
        },
    }
    validate_api_config(checked)
    _number(generation["temperature"], "temperature", minimum=0, maximum=1)
    for key in ("base_url", "timeout_seconds", "api_key_env", "system_prompt"):
        config[key] = checked[key]
    config.setdefault("reasoning", "off")
    if config["reasoning"] not in {"off", "on", "low", "medium", "high"}:
        raise ValueError("reasoning不是已核实的原生API选项")


def parse_response(record: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    response = record["response"]
    if not isinstance(response, dict):
        return _failure(record, "invalid_response", "响应不是JSON对象")
    if response.get("error"):
        return _failure(record, "model_error", "响应包含error字段")
    reported = response.get("model_instance_id")
    record["model_reported"] = reported if isinstance(reported, str) else None
    output = response.get("output")
    if not isinstance(output, list) or not all(isinstance(item, dict) for item in output):
        return _failure(record, "invalid_response", "响应缺少有效output列表")
    messages = [item.get("content") for item in output if item.get("type") == "message"]
    if not all(isinstance(content, str) for content in messages):
        return _failure(record, "invalid_response", "message.content必须为文本")
    record["answer"] = "\n\n".join(messages)
    stats = response.get("stats")
    if not isinstance(stats, dict):
        return _failure(record, "invalid_response", "响应缺少stats，不能核验生成预算")
    total = stats.get("total_output_tokens")
    if type(total) not in (int, float) or total < 0:
        return _failure(record, "invalid_response", "缺少有效total_output_tokens")
    reasoning = stats.get("reasoning_output_tokens")
    record["usage"] = {
        "input_tokens": stats.get("input_tokens"), "completion_tokens": total,
        "reasoning_tokens": reasoning,
    }
    record["native_stats"] = stats
    record["finish_reason"] = None
    record["completion_note"] = "原生API未文档化finish_reason；预算命中保守标截断。"
    if total >= config["generation"]["max_output_tokens"]:
        return _failure(record, "truncated", "生成tokens触及预算；不能确认为完整回答")
    if any(item.get("type") not in {"message", "reasoning"} for item in output):
        return _failure(record, "incomplete_response", "本次禁止工具；响应含非文本/思考类型")
    has_reasoning_text = any(
        item.get("type") == "reasoning" and str(item.get("content") or "").strip() for item in output
    )
    if config["reasoning"] == "off" and (reasoning != 0 or has_reasoning_text):
        return _failure(record, "reasoning_control_unverified", "要求off但未确认reasoning为零")
    if not record["answer"].strip():
        return _failure(record, "empty_response", "响应无可见文本")
    record["status"] = "ok"
    return record


def generate(config: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    record: dict[str, Any] = {
        "status": "configuration_error", "answer": "", "request": None,
        "response": None, "raw_response": None, "model_reported": None,
        "http_status": None, "finish_reason": None, "duration_seconds": 0,
        "parameter_control": {"sent": {}, "backend_applied": "unverified", "seed": "unsupported_not_sent"},
    }
    token, secret = "", False
    try:
        resolved = copy.deepcopy(config)
        validate_native_config(resolved)
        if sample.get("files") or "messages" in sample or "system_prompt" in sample:
            return _failure(record, "unsupported_input", "原生适配仅接收单条文本prompt")
        if not isinstance(sample.get("prompt"), str) or not sample["prompt"].strip():
            return _failure(record, "unsupported_input", "sample.prompt必须为非空文本")
        token, secret = _credential(resolved)
        payload = {
            "model": resolved["model_id"], "input": sample["prompt"],
            "stream": False, "store": False, "integrations": [],
            "reasoning": resolved["reasoning"], **resolved["generation"],
        }
        if resolved["system_prompt"] is not None:
            payload["system_prompt"] = resolved["system_prompt"]
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        record["request"] = json.loads(_redact(body.decode(), token, secret))
        record["parameter_control"]["sent"] = {**resolved["generation"], "reasoning": resolved["reasoning"]}
        request = Request(
            resolved["base_url"] + "/chat", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        handlers: list[Any] = [_NoRedirects()]
        if _loopback(urlsplit(resolved["base_url"]).hostname):
            handlers.append(ProxyHandler({}))
        opener = build_opener(*handlers)
        try:
            with opener.open(request, timeout=resolved["timeout_seconds"]) as response:
                record["http_status"] = response.status
                raw = response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            record["http_status"] = exc.code
            record["raw_response"] = _redact(exc.read().decode("utf-8", errors="replace"), token, secret)
            try:
                record["response"] = json.loads(record["raw_response"])
            except json.JSONDecodeError:
                pass
            status = "redirect_blocked" if 300 <= exc.code < 400 else "http_error"
            return _failure(record, status, f"HTTP {exc.code}")
        record["raw_response"] = _redact(raw, token, secret)
        try:
            record["response"] = json.loads(record["raw_response"])
        except json.JSONDecodeError:
            return _failure(record, "invalid_json", "服务未返回有效JSON")
        return parse_response(record, resolved)
    except ValueError as exc:
        return _failure(record, "configuration_error", _redact(str(exc), token, secret))
    except (TimeoutError, socket.timeout):
        return _failure(record, "timeout", "模型请求超时")
    except URLError as exc:
        status = "timeout" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "network_error"
        return _failure(record, status, _redact(str(exc.reason), token, secret))
    except (OSError, HTTPException) as exc:
        return _failure(record, "network_error", _redact(str(exc), token, secret))
    finally:
        record["duration_seconds"] = round(time.monotonic() - started, 3)
