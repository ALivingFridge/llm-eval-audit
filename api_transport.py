"""Small, explicit Chat Completions transport with no provider SDK dependency."""

from __future__ import annotations

import copy
import ipaddress
import json
import math
import os
import socket
import time
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirects(HTTPRedirectHandler):
    """Do not forward a request or its credentials to a redirected destination."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def _loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def _number(value: Any, field: str, *, minimum: float, maximum: float | None = None) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field}必须为有限数值")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{field}超出允许范围")


def validate_api_config(config: dict[str, Any]) -> None:
    """Validate and fill the direct-API configuration; never read a secret."""
    config.setdefault("backend", "openai_chat")
    if config["backend"] != "openai_chat":
        raise ValueError("直接API后端必须为openai_chat")
    for field in ("base_url", "model_id"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"请填写非空的{field}")
    if config["model_id"].startswith("REPLACE_"):
        raise ValueError("请填写模型服务实际提供的model_id")
    url = urlsplit(config["base_url"])
    if url.scheme not in {"http", "https"} or not url.hostname:
        raise ValueError("base_url必须为HTTP或HTTPS API根地址")
    try:
        url.port
    except ValueError as exc:
        raise ValueError("base_url端口无效") from exc
    if url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError("base_url不得包含凭据、查询参数或片段")
    config["base_url"] = config["base_url"].rstrip("/")
    config.setdefault("timeout_seconds", 180)
    _number(config["timeout_seconds"], "timeout_seconds", minimum=0.001)
    config.setdefault("api_key_env", None)
    key_name = config["api_key_env"]
    if key_name is not None and (
        not isinstance(key_name, str) or not key_name.strip() or "=" in key_name or "\x00" in key_name
    ):
        raise ValueError("api_key_env必须是非空环境变量名或null")
    config.setdefault("system_prompt", None)
    if config["system_prompt"] is not None and not isinstance(config["system_prompt"], str):
        raise ValueError("system_prompt必须是文本或null")
    config.setdefault("generation", {})
    generation = config["generation"]
    if not isinstance(generation, dict):
        raise ValueError("generation必须为对象")
    unknown = set(generation) - {"temperature", "top_p", "max_tokens", "seed"}
    if unknown:
        raise ValueError("generation中有未支持的参数：" + ", ".join(sorted(unknown)))
    generation.setdefault("temperature", 0)
    generation.setdefault("top_p", 1)
    generation.setdefault("max_tokens", 512)
    generation.setdefault("seed", None)
    _number(generation["temperature"], "temperature", minimum=0, maximum=2)
    _number(generation["top_p"], "top_p", minimum=0.000001, maximum=1)
    if type(generation["max_tokens"]) is not int or generation["max_tokens"] <= 0:
        raise ValueError("max_tokens必须为正整数")
    if generation["seed"] is not None and type(generation["seed"]) is not int:
        raise ValueError("seed必须为整数或null")


def _credential(config: dict[str, Any]) -> tuple[str, bool]:
    name = config.get("api_key_env")
    if name:
        token = os.environ.get(name, "")
        if not token:
            raise ValueError(f"环境变量{name}尚未设置")
        return token, True
    if _loopback(urlsplit(config["base_url"]).hostname):
        return "lmstudio", False
    raise ValueError("非本机服务必须通过api_key_env指定凭据环境变量")


def _redact(text: str, token: str, secret: bool) -> str:
    return text.replace(token, "[REDACTED_CREDENTIAL]") if secret and token else text


def _failure(record: dict[str, Any], status: str, error: str) -> dict[str, Any]:
    record["status"] = status
    record["error"] = error
    return record


def _project_usage(response: Any) -> tuple[dict[str, int | None], dict[str, Any]]:
    """Project reported Chat Completions counts without changing provider usage.

    Completion counts retain the provider's meaning (including reasoning where
    reported that way); no totals, aliases or text lengths are used to infer a
    missing count. Invalid usage is diagnostic metadata, never a response failure.
    The redacted original remains at response.usage and in raw_response.
    """
    paths = {
        "input_tokens": ("prompt_tokens",),
        "completion_tokens": ("completion_tokens",),
        "reasoning_tokens": ("completion_tokens_details", "reasoning_tokens"),
    }
    normalized: dict[str, int | None] = {field: None for field in paths}
    issues: dict[str, dict[str, str]] = {}
    container_reason = None
    if response is None:
        container_reason = "response_unavailable"
    elif not isinstance(response, dict):
        container_reason = "response_not_object"
    elif "usage" not in response:
        container_reason = "usage_missing"
    elif response["usage"] is None:
        container_reason = "usage_null"
    elif not isinstance(response["usage"], dict):
        container_reason = "usage_invalid_type"

    for field, path in paths.items():
        reason = container_reason
        if reason is None:
            node = response["usage"]
            for index, key in enumerate(path):
                last = index == len(path) - 1
                if key not in node:
                    reason = "missing" if last else "parent_missing"
                    break
                value = node[key]
                if not last:
                    if value is None:
                        reason = "parent_null"
                        break
                    if not isinstance(value, dict):
                        reason = "parent_invalid_type"
                        break
                    node = value
                elif value is None:
                    reason = "null"
                elif type(value) is float and not math.isfinite(value):
                    reason = "non_finite"
                elif type(value) is not int:
                    reason = "invalid_type"
                elif value < 0:
                    reason = "negative"
                else:
                    normalized[field] = value
        if reason is not None:
            issues[field] = {"source": ".".join(path), "reason": reason}

    known = sum(value is not None for value in normalized.values())
    return normalized, {
        "source": "response.usage",
        "status": "ok" if known == len(paths) else "partial" if known else "unavailable",
        "issues": issues,
    }


def generate(config: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    """Make exactly one stateless request and return a serializable run record.

    Headers and credentials are never included in the returned record. A seed
    being sent does not imply that the backend implemented deterministic sampling.
    """
    started = time.monotonic()
    usage, usage_projection = _project_usage(None)
    record: dict[str, Any] = {
        "status": "configuration_error",
        "answer": "",
        "request": None,
        "response": None,
        "raw_response": None,
        "model_reported": None,
        "http_status": None,
        "finish_reason": None,
        "refusal": None,
        "usage": usage,
        "usage_projection": usage_projection,
        "duration_seconds": 0,
        "parameter_control": {"sent": {}, "backend_applied": "unverified"},
    }
    token, secret = "", False
    try:
        resolved = copy.deepcopy(config)
        validate_api_config(resolved)
        if sample.get("files") or "messages" in sample or "system_prompt" in sample:
            return _failure(
                record, "unsupported_input",
                "直接API模式仅接收单条prompt；文件fixture、多条messages或样本级system_prompt须另选适配器。",
            )
        if not isinstance(sample.get("prompt"), str) or not sample["prompt"].strip():
            return _failure(record, "unsupported_input", "sample.prompt必须为非空文本")
        token, secret = _credential(resolved)
        messages = []
        if resolved["system_prompt"] is not None:
            messages.append({"role": "system", "content": resolved["system_prompt"]})
        messages.append({"role": "user", "content": sample["prompt"]})
        parameters = {key: value for key, value in resolved["generation"].items() if value is not None}
        payload = {"model": resolved["model_id"], "messages": messages, "stream": False, **parameters}
        # Snapshot exactly the JSON body that is submitted; the authorization
        # header is deliberately outside every persisted object.
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        record["request"] = json.loads(_redact(body.decode("utf-8"), token, secret))
        record["parameter_control"]["sent"] = parameters
        record["parameter_control"]["seed"] = (
            "sent_backend_unverified" if "seed" in parameters else "not_sent"
        )
        request = Request(
            resolved["base_url"] + "/chat/completions",
            data=body,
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
            raw = exc.read().decode("utf-8", errors="replace")
            record["raw_response"] = _redact(raw, token, secret)
            try:
                record["response"] = json.loads(record["raw_response"])
                record["usage"], record["usage_projection"] = _project_usage(record["response"])
            except json.JSONDecodeError:
                pass
            if 300 <= exc.code < 400:
                return _failure(record, "redirect_blocked", "服务返回重定向；未转发请求或鉴权。")
            return _failure(record, "http_error", f"HTTP {exc.code}")
        record["raw_response"] = _redact(raw, token, secret)
        try:
            result = json.loads(record["raw_response"])
        except json.JSONDecodeError:
            return _failure(record, "invalid_json", "服务返回的内容不是有效JSON")
        record["response"] = result
        record["usage"], record["usage_projection"] = _project_usage(result)
        if not isinstance(result, dict):
            return _failure(record, "invalid_response", "响应不是JSON对象")
        reported = result.get("model")
        record["model_reported"] = reported if isinstance(reported, str) else None
        if result.get("error"):
            return _failure(record, "model_error", "HTTP成功但响应包含error字段")
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return _failure(record, "invalid_response", "响应缺少有效choices")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            return _failure(record, "invalid_response", "响应缺少有效message")
        content = message.get("content")
        refusal = message.get("refusal")
        if content is not None and not isinstance(content, str):
            return _failure(record, "invalid_response", "本适配器只支持文本content")
        if refusal is not None and not isinstance(refusal, str):
            return _failure(record, "invalid_response", "refusal字段格式无效")
        record["refusal"] = refusal or None
        record["answer"] = content if content and content.strip() else (refusal or "")
        finish = choice.get("finish_reason")
        record["finish_reason"] = finish
        if finish == "length":
            return _failure(record, "truncated", "达到生成长度上限；不能当作完整回答")
        if finish != "stop":
            return _failure(record, "incomplete_response", f"非正常结束：{finish!r}")
        if not record["answer"].strip():
            return _failure(record, "empty_response", "响应没有文本回答或refusal")
        record["status"] = "ok"
        return record
    except ValueError as exc:
        return _failure(record, "configuration_error", _redact(str(exc), token, secret))
    except (TimeoutError, socket.timeout):
        return _failure(record, "timeout", "模型服务请求超时")
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return _failure(record, "timeout", "模型服务请求超时")
        return _failure(record, "network_error", _redact(str(exc.reason), token, secret))
    except (OSError, HTTPException) as exc:
        return _failure(record, "network_error", _redact(str(exc), token, secret))
    finally:
        record["duration_seconds"] = round(time.monotonic() - started, 3)
