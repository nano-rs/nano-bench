"""LLM gateway client supporting Cloudflare AI Gateway, Anthropic, OpenAI, Gemini, and OpenAI-compat endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import httpx
import yaml

from nano_bench.schema import ModelRegistry, ModelSpec, TokenUsage

USER_AGENT = "nano-bench/0.1"
ANTHROPIC_VERSION = "2023-06-01"
WORKERS_AI_COST_PER_NEURON = 0.000011  # $0.011 per 1,000 neurons

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
FATAL_STATUS_CODES: frozenset[int] = frozenset({401, 402, 403, 404, 410})

_ENV_KEYS = (
    "CLOUDFLARE_AI_GATEWAY_URL",
    "CF_AIG_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_COMPAT_BASE_URL",
    "OPENAI_COMPAT_API_KEY",
)

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", re.DOTALL)
_EVENT_ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')
_EVT_TOKEN_RE = re.compile(r"\bevt[-_][A-Za-z0-9_.-]+\b")
_TACTIC_RE = re.compile(r"\bTA\d{4}\b")
_TECHNIQUE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")


class GatewayError(RuntimeError):
    """Base error raised by GatewayClient."""


class GatewayConfigError(GatewayError):
    """Raised when required provider credentials or URLs are missing."""


class GatewayHTTPError(GatewayError):
    """Raised on HTTP errors from upstream LLM providers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        model_id: str,
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.model_id = model_id
        self.response_body = response_body


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal safe .env parser (never logs or echoes values)."""
    parsed: dict[str, str] = {}
    if not path.is_file():
        return parsed
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if key:
            parsed[key] = val
    return parsed


def _normalize_cf_gateway_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.strip().rstrip("/")
    for suffix in ("/compat/chat/completions", "/compat"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
    return cleaned or None


def _normalize_base_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    return cleaned or None


def _mask(secret: str | None) -> str | None:
    return "***" if secret else None


@dataclass
class ProviderConfig:
    """Resolved provider endpoints and credentials (secrets redacted in repr)."""

    cloudflare_ai_gateway_url: str | None = None
    cf_aig_auth_token: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    openai_compat_base_url: str | None = None
    openai_compat_api_key: str | None = None

    def __repr__(self) -> str:
        return (
            "ProviderConfig("
            f"cloudflare_ai_gateway_url={self.cloudflare_ai_gateway_url!r}, "
            f"cf_aig_auth_token={_mask(self.cf_aig_auth_token)!r}, "
            f"anthropic_api_key={_mask(self.anthropic_api_key)!r}, "
            f"openai_api_key={_mask(self.openai_api_key)!r}, "
            f"gemini_api_key={_mask(self.gemini_api_key)!r}, "
            f"openai_compat_base_url={self.openai_compat_base_url!r}, "
            f"openai_compat_api_key={_mask(self.openai_compat_api_key)!r})"
        )

    @property
    def has_cf_gateway(self) -> bool:
        return bool(self.cloudflare_ai_gateway_url and self.cf_aig_auth_token)

    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> ProviderConfig:
        """Load provider settings from process env with fallback to .env file."""
        dotenv_path = Path(env_file) if env_file is not None else Path.cwd() / ".env"
        dotenv_values = _parse_dotenv(dotenv_path)

        def _get(name: str) -> str | None:
            val = os.environ.get(name)
            if val is not None and val.strip() != "":
                return val.strip()
            file_val = dotenv_values.get(name)
            if file_val is not None and file_val.strip() != "":
                return file_val.strip()
            return None

        return cls(
            cloudflare_ai_gateway_url=_normalize_cf_gateway_url(
                _get("CLOUDFLARE_AI_GATEWAY_URL")
            ),
            cf_aig_auth_token=_get("CF_AIG_AUTH_TOKEN"),
            anthropic_api_key=_get("ANTHROPIC_API_KEY"),
            openai_api_key=_get("OPENAI_API_KEY"),
            gemini_api_key=_get("GEMINI_API_KEY"),
            openai_compat_base_url=_normalize_base_url(_get("OPENAI_COMPAT_BASE_URL")),
            openai_compat_api_key=_get("OPENAI_COMPAT_API_KEY"),
        )

    def can_route(self, model: ModelSpec) -> bool:
        """Return True if credentials/endpoints exist to route the given model."""
        if model.base_url:
            return True
        if model.provider == "workers-ai":
            return self.has_cf_gateway
        if model.provider == "google-ai-studio":
            return self.has_cf_gateway or bool(self.gemini_api_key)
        if model.provider == "anthropic":
            return bool(self.anthropic_api_key) or self.has_cf_gateway
        if model.provider == "openai":
            return bool(self.openai_api_key) or self.has_cf_gateway
        if model.provider == "openai-compat":
            return bool(self.openai_compat_base_url)
        return self.has_cf_gateway or bool(self.openai_compat_base_url)


@dataclass
class ToolCall:
    """Normalized OpenAI-style tool call with parsed dict arguments."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def arguments_dict(self) -> dict[str, Any]:
        return self.arguments

    def to_openai_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }
        for k, v in self.extra.items():
            if k not in out:
                out[k] = v
        return out


@dataclass
class ChatResponse:
    """Normalized chat completion response across all providers."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    neurons: float = 0.0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model_id: str = ""
    parsed_json: dict[str, Any] | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            cached_tokens=self.cached_tokens,
            neurons=self.neurons,
            cost_usd=self.cost_usd,
            api_calls=1,
            latency_ms=self.latency_ms,
        )

    def to_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        return msg


@dataclass
class ProbeResult:
    """Result of probing model reachability."""

    model_id: str
    reachable: bool
    http_status: int | None
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True)
class _Route:
    protocol: str  # "openai" | "anthropic"
    url: str
    headers: dict[str, str]
    wire_model: str


def load_model_registry(models_file: Path | str = Path("models.yaml")) -> ModelRegistry:
    """Load and validate models.yaml into a ModelRegistry."""
    path = Path(models_file)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid models file {path}: expected YAML mapping")
    return ModelRegistry.model_validate(raw)


def estimate_cost_usd(
    model: ModelSpec,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    neurons: float = 0.0,
    cache_creation_tokens: int = 0,
) -> float:
    """Estimate USD cost using Cloudflare neurons when reported, else token pricing."""
    if neurons > 0 and model.provider == "workers-ai":
        return round(float(neurons) * WORKERS_AI_COST_PER_NEURON, 8)
    cached = max(0, min(cached_tokens, prompt_tokens))
    cache_create = max(0, min(cache_creation_tokens, max(0, prompt_tokens - cached)))
    non_cached_input = max(0, prompt_tokens - cached - cache_create)
    cost = (
        non_cached_input * model.input_per_1m
        + cached * model.input_per_1m * 0.1
        + cache_create * model.input_per_1m * 1.25
        + max(0, completion_tokens) * model.output_per_1m
    ) / 1_000_000.0
    return round(cost, 8)


def strip_markdown_fences(text: str) -> str:
    """Strip outer ```json ... ``` markdown fences if present."""
    if not text:
        return ""
    stripped = text.strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_balanced_json(text: str) -> Any | None:
    """Attempt to parse a JSON object or array from text (even with surrounding prose)."""
    if not text:
        return None
    candidates = [strip_markdown_fences(text), text.strip()]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for candidate in candidates:
        for idx, ch in enumerate(candidate):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(candidate, idx)
                    return obj
                except json.JSONDecodeError:
                    continue
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object dict from assistant text, stripping markdown fences."""
    parsed = _extract_balanced_json(text)
    if isinstance(parsed, dict):
        return parsed
    return None


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str]:
    """Normalize tool arguments whether returned as a dict, JSON string, or fenced JSON."""
    if raw is None:
        return {}, "{}"
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    if isinstance(raw, str):
        stripped = strip_markdown_fences(raw)
        if not stripped:
            return {}, raw
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed, raw
            return {"value": parsed}, raw
        except json.JSONDecodeError:
            extracted = extract_json_object(stripped)
            if extracted is not None:
                return extracted, raw
            return {"_raw": raw}, raw
    return {"value": raw}, str(raw)


def _extract_allowed_tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    if not tools:
        return names
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
        elif isinstance(tool.get("name"), str):
            names.add(tool["name"])
    return names


def _extract_forced_tool_name(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            name = tool_choice["function"].get("name")
            if isinstance(name, str):
                return name
        if tool_choice.get("type") == "tool" and isinstance(tool_choice.get("name"), str):
            return tool_choice["name"]
    return None


def _extract_fallback_tool_calls(
    content: str,
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> tuple[list[ToolCall], dict[str, Any] | None]:
    """Recover tool calls if a model emits raw/fenced JSON in content instead of native tool_calls."""
    parsed = _extract_balanced_json(content)
    parsed_dict = parsed if isinstance(parsed, dict) else None
    if not tools or parsed is None:
        return [], parsed_dict

    allowed_names = _extract_allowed_tool_names(tools)
    recovered: list[ToolCall] = []

    def _try_item(item: Any, idx: int) -> ToolCall | None:
        if not isinstance(item, dict):
            return None
        fn = item.get("function") if isinstance(item.get("function"), dict) else None
        name = fn.get("name") if fn else item.get("name") or item.get("tool")
        if not isinstance(name, str) or name not in allowed_names:
            return None
        raw_args = (
            fn.get("arguments")
            if fn and "arguments" in fn
            else item.get("arguments", item.get("parameters", item.get("input", {})))
        )
        args_dict, raw_str = parse_tool_arguments(raw_args)
        call_id = str(item.get("id") or f"call_fallback_{idx}")
        return ToolCall(id=call_id, name=name, arguments=args_dict, raw_arguments=raw_str)

    if isinstance(parsed, dict):
        if isinstance(parsed.get("tool_calls"), list):
            for idx, item in enumerate(parsed["tool_calls"]):
                tc = _try_item(item, idx)
                if tc is not None:
                    recovered.append(tc)
        else:
            tc = _try_item(parsed, 0)
            if tc is not None:
                recovered.append(tc)
            else:
                forced = _extract_forced_tool_name(tool_choice)
                if forced and forced in allowed_names:
                    recovered.append(
                        ToolCall(
                            id="call_fallback_0",
                            name=forced,
                            arguments=parsed,
                            raw_arguments=json.dumps(parsed, ensure_ascii=False),
                        )
                    )
    elif isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            tc = _try_item(item, idx)
            if tc is not None:
                recovered.append(tc)

    return recovered, parsed_dict


def _extract_neurons(data: dict[str, Any], usage: dict[str, Any]) -> float:
    for candidate in (
        usage.get("neurons"),
        data.get("neurons"),
        (data.get("result") or {}).get("usage", {}).get("neurons")
        if isinstance(data.get("result"), dict)
        else None,
    ):
        if candidate is not None:
            try:
                return float(candidate)
            except (TypeError, ValueError):
                continue
    return 0.0


def parse_openai_response(
    data: dict[str, Any],
    model: ModelSpec,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    latency_ms: float = 0.0,
) -> ChatResponse:
    """Normalize an OpenAI / Cloudflare AI Gateway compat response into ChatResponse."""
    choices = data.get("choices") or []
    first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = first_choice.get("message") or {}
    finish_reason = first_choice.get("finish_reason")

    raw_content = message.get("content")
    if isinstance(raw_content, list):
        text_parts = [
            part.get("text", "")
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        content = "\n".join(p for p in text_parts if p)
    else:
        content = raw_content if isinstance(raw_content, str) else ""

    tool_calls: list[ToolCall] = []
    raw_tool_calls = message.get("tool_calls") or []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else None
        name = fn.get("name") if fn else tc.get("name")
        if not isinstance(name, str) or not name:
            continue
        raw_args = fn.get("arguments") if fn else tc.get("arguments", {})
        args_dict, raw_str = parse_tool_arguments(raw_args)
        call_id = str(tc.get("id") or f"call_{idx}")
        extra = {
            k: v
            for k, v in tc.items()
            if k not in ("id", "type", "function", "name", "arguments")
        }
        tool_calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=args_dict,
                raw_arguments=raw_str,
                extra=extra,
            )
        )

    parsed_json: dict[str, Any] | None = None
    if not tool_calls and content:
        fallback_calls, parsed_json = _extract_fallback_tool_calls(content, tools, tool_choice)
        tool_calls = fallback_calls
    elif content:
        parsed_json = extract_json_object(content)

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    prompt_details = usage.get("prompt_tokens_details")
    cached_tokens = int(
        (prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else 0)
        or usage.get("cached_tokens")
        or 0
    )
    neurons = _extract_neurons(data, usage)
    cost_usd = estimate_cost_usd(
        model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        neurons=neurons,
    )

    return ChatResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        neurons=neurons,
        cost_usd=cost_usd,
        latency_ms=round(latency_ms, 2),
        model_id=model.id,
        parsed_json=parsed_json,
        raw_response=data,
    )


def parse_anthropic_response(
    data: dict[str, Any],
    model: ModelSpec,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    latency_ms: float = 0.0,
) -> ChatResponse:
    """Normalize an Anthropic /v1/messages response into OpenAI-style ChatResponse + ToolCalls."""
    blocks = data.get("content") or []
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str):
                text_parts.append(text)
        elif block_type == "tool_use":
            name = block.get("name")
            if isinstance(name, str) and name:
                args_dict, raw_str = parse_tool_arguments(block.get("input", {}))
                call_id = str(block.get("id") or f"toolu_{idx}")
                tool_calls.append(
                    ToolCall(id=call_id, name=name, arguments=args_dict, raw_arguments=raw_str)
                )

    content = "\n".join(p for p in text_parts if p)

    parsed_json: dict[str, Any] | None = None
    if not tool_calls and content:
        fallback_calls, parsed_json = _extract_fallback_tool_calls(content, tools, tool_choice)
        tool_calls = fallback_calls
    elif content:
        parsed_json = extract_json_object(content)

    stop_reason = data.get("stop_reason")
    finish_map = {
        "tool_use": "tool_calls",
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
    }
    finish_reason = finish_map.get(str(stop_reason), stop_reason)

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    base_input = int(usage.get("input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_create = int(usage.get("cache_creation_input_tokens") or 0)
    prompt_tokens = base_input + cache_read + cache_create
    completion_tokens = int(usage.get("output_tokens") or 0)
    cost_usd = estimate_cost_usd(
        model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cache_read,
        neurons=0.0,
        cache_creation_tokens=cache_create,
    )

    return ChatResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cache_read,
        neurons=0.0,
        cost_usd=cost_usd,
        latency_ms=round(latency_ms, 2),
        model_id=model.id,
        parsed_json=parsed_json,
        raw_response=data,
    )


def _convert_messages_to_openai_responses(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate OpenAI chat messages into OpenAI Responses API (instructions, input)."""
    system_parts: list[str] = []
    items: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                system_parts.append(content)
            continue
        if role == "tool":
            call_id = str(msg.get("tool_call_id") or msg.get("id") or "call_0")
            output_text = (
                content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output_text,
                }
            )
            continue
        if role == "assistant":
            if isinstance(content, str) and content.strip():
                items.append({"role": "assistant", "content": content})
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") or tc.get("name")
                if not name:
                    continue
                raw_args = fn.get("arguments") if fn else tc.get("arguments", {})
                args_str = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(raw_args or {}, ensure_ascii=False)
                )
                call_id = str(tc.get("id") or f"call_{idx}")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": args_str,
                    }
                )
            continue
        text = content if isinstance(content, str) else json.dumps(content or "", ensure_ascii=False)
        items.append({"role": "user", "content": text})

    instructions = "\n\n".join(system_parts) if system_parts else None
    return instructions, items


def _convert_tools_to_openai_responses(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        converted.append(
            {
                "type": "function",
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def _convert_tool_choice_to_openai_responses(tool_choice: Any) -> Any:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return {"type": "function", "name": fn["name"]}
        if tool_choice.get("name"):
            return {"type": "function", "name": tool_choice["name"]}
    return tool_choice


def parse_openai_responses_response(
    data: dict[str, Any],
    model: ModelSpec,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    latency_ms: float = 0.0,
) -> ChatResponse:
    """Normalize an OpenAI /v1/responses response into ChatResponse."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for idx, item in enumerate(data.get("output") or []):
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            name = item.get("name")
            if isinstance(name, str) and name:
                args_dict, raw_str = parse_tool_arguments(item.get("arguments"))
                call_id = str(item.get("call_id") or item.get("id") or f"call_{idx}")
                tool_calls.append(
                    ToolCall(id=call_id, name=name, arguments=args_dict, raw_arguments=raw_str)
                )
        elif item_type == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    txt = part.get("text")
                    if isinstance(txt, str) and txt:
                        text_parts.append(txt)

    if not text_parts and isinstance(data.get("output_text"), str) and data["output_text"]:
        text_parts.append(data["output_text"])

    content = "\n".join(text_parts)
    parsed_json: dict[str, Any] | None = None
    if not tool_calls and content:
        fallback_calls, parsed_json = _extract_fallback_tool_calls(content, tools, tool_choice)
        tool_calls = fallback_calls
    elif content:
        parsed_json = extract_json_object(content)

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    input_details = usage.get("input_tokens_details")
    cached_tokens = (
        int(input_details.get("cached_tokens") or 0) if isinstance(input_details, dict) else 0
    )
    cost_usd = estimate_cost_usd(
        model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        neurons=0.0,
    )
    finish_reason = "tool_calls" if tool_calls else str(data.get("status") or "stop")
    return ChatResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        neurons=0.0,
        cost_usd=cost_usd,
        latency_ms=round(latency_ms, 2),
        model_id=model.id,
        parsed_json=parsed_json,
        raw_response=data,
    )


def _strip_provider_prefix(model_id: str, prefix: str) -> str:
    full_prefix = f"{prefix}/"
    if model_id.startswith(full_prefix):
        return model_id[len(full_prefix) :]
    return model_id


def _convert_messages_to_anthropic(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate OpenAI chat messages into Anthropic (system, messages) format."""
    system_parts: list[str] = []
    anthropic_msgs: list[dict[str, Any]] = []

    def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if anthropic_msgs and anthropic_msgs[-1]["role"] == role:
            existing = anthropic_msgs[-1]["content"]
            if isinstance(existing, str):
                anthropic_msgs[-1]["content"] = [{"type": "text", "text": existing}, *blocks]
            else:
                existing.extend(blocks)
        else:
            if len(blocks) == 1 and blocks[0].get("type") == "text":
                anthropic_msgs.append({"role": role, "content": blocks[0]["text"]})
            else:
                anthropic_msgs.append({"role": role, "content": blocks})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role == "system":
            if isinstance(content, str) and content.strip():
                system_parts.append(content)
            continue

        if role == "tool":
            tool_use_id = str(msg.get("tool_call_id") or msg.get("id") or "call_0")
            result_text = (
                content
                if isinstance(content, str)
                else json.dumps(content, ensure_ascii=False)
            )
            _append_msg(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_text,
                    }
                ],
            )
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") or tc.get("name")
                if not name:
                    continue
                raw_args = fn.get("arguments") if fn else tc.get("arguments", {})
                args_dict, _ = parse_tool_arguments(raw_args)
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or f"toolu_{idx}"),
                        "name": name,
                        "input": args_dict,
                    }
                )
            _append_msg("assistant", blocks)
            continue

        # Standard user message
        if isinstance(content, str):
            _append_msg("user", [{"type": "text", "text": content}])
        elif isinstance(content, list):
            user_blocks: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    user_blocks.append({"type": "text", "text": str(part.get("text", ""))})
                elif isinstance(part, str):
                    user_blocks.append({"type": "text", "text": part})
            _append_msg("user", user_blocks)

    system_prompt = "\n\n".join(system_parts) if system_parts else None
    return system_prompt, anthropic_msgs


def _convert_tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            continue
        converted.append(
            {
                "name": name,
                "description": fn.get("description", ""),
                "input_schema": fn.get(
                    "parameters",
                    fn.get("input_schema", {"type": "object", "properties": {}}),
                ),
            }
        )
    return converted


def _convert_tool_choice_to_anthropic(tool_choice: Any) -> dict[str, Any] | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        lower = tool_choice.lower()
        if lower == "auto":
            return {"type": "auto"}
        if lower in ("required", "any"):
            return {"type": "any"}
        if lower == "none":
            return {"type": "none"}
        return None
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            name = tool_choice["function"].get("name")
            if isinstance(name, str):
                return {"type": "tool", "name": name}
        if tool_choice.get("type") in ("auto", "any", "none", "tool"):
            return tool_choice
    return None


class GatewayClient:
    """Async multi-provider LLM client with Cloudflare AI Gateway routing, retries, and mock mode."""

    def __init__(
        self,
        config: ProviderConfig,
        timeout: float = 180.0,
        mock: bool = False,
        *,
        max_retries: int = 3,
        base_retry_delay: float = 1.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.timeout = timeout
        self.mock = mock
        self.max_retries = max_retries
        self.base_retry_delay = base_retry_delay
        self._external_client = http_client is not None
        self._client = http_client

    async def __aenter__(self) -> Self:
        self._ensure_client()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                headers={"User-Agent": USER_AGENT},
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def _resolve_route(self, model: ModelSpec) -> _Route:
        base_headers: dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
        }
        gw = self.config.cloudflare_ai_gateway_url
        cf_token = self.config.cf_aig_auth_token
        has_cf = self.config.has_cf_gateway

        # 1. Explicit per-model base_url override
        if model.base_url:
            url = f"{_normalize_base_url(model.base_url)}/chat/completions"
            headers = dict(base_headers)
            if self.config.openai_compat_api_key:
                headers["Authorization"] = f"Bearer {self.config.openai_compat_api_key}"
            return _Route(protocol="openai", url=url, headers=headers, wire_model=model.id)

        # 2. Cloudflare Workers AI
        if model.provider == "workers-ai":
            if not has_cf or not gw or not cf_token:
                raise GatewayConfigError(
                    f"Model {model.id} requires CLOUDFLARE_AI_GATEWAY_URL and CF_AIG_AUTH_TOKEN."
                )
            headers = {**base_headers, "cf-aig-authorization": f"Bearer {cf_token}"}
            return _Route(
                protocol="openai",
                url=f"{gw}/compat/chat/completions",
                headers=headers,
                wire_model=model.id,
            )

        # 3. Google AI Studio (CF GW first, else direct Google OpenAI-compat)
        if model.provider == "google-ai-studio":
            if has_cf and gw and cf_token:
                headers = {**base_headers, "cf-aig-authorization": f"Bearer {cf_token}"}
                return _Route(
                    protocol="openai",
                    url=f"{gw}/compat/chat/completions",
                    headers=headers,
                    wire_model=model.id,
                )
            if self.config.gemini_api_key:
                headers = {
                    **base_headers,
                    "Authorization": f"Bearer {self.config.gemini_api_key}",
                }
                return _Route(
                    protocol="openai",
                    url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                    headers=headers,
                    wire_model=_strip_provider_prefix(model.id, "google-ai-studio"),
                )
            raise GatewayConfigError(
                f"Model {model.id} requires Cloudflare AI Gateway credentials or GEMINI_API_KEY."
            )

        # 4. Anthropic (CF GW native /anthropic/v1/messages, direct /v1/messages, or CF GW BYOK /compat)
        if model.provider == "anthropic":
            if self.config.anthropic_api_key and has_cf and gw and cf_token:
                headers = {
                    **base_headers,
                    "x-api-key": self.config.anthropic_api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "cf-aig-authorization": f"Bearer {cf_token}",
                }
                return _Route(
                    protocol="anthropic",
                    url=f"{gw}/anthropic/v1/messages",
                    headers=headers,
                    wire_model=_strip_provider_prefix(model.id, "anthropic"),
                )
            if self.config.anthropic_api_key:
                headers = {
                    **base_headers,
                    "x-api-key": self.config.anthropic_api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                }
                return _Route(
                    protocol="anthropic",
                    url="https://api.anthropic.com/v1/messages",
                    headers=headers,
                    wire_model=_strip_provider_prefix(model.id, "anthropic"),
                )
            if has_cf and gw and cf_token:
                headers = {
                    **base_headers,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "cf-aig-authorization": f"Bearer {cf_token}",
                }
                return _Route(
                    protocol="anthropic",
                    url=f"{gw}/anthropic/v1/messages",
                    headers=headers,
                    wire_model=_strip_provider_prefix(model.id, "anthropic"),
                )
            raise GatewayConfigError(
                f"Model {model.id} requires ANTHROPIC_API_KEY or Cloudflare AI Gateway BYOK credentials."
            )

        # 5. OpenAI (GPT-6.x / reasoning models use /openai/responses for multi-turn tools!)
        if model.provider == "openai":
            bare = _strip_provider_prefix(model.id, "openai")
            use_responses = bare.startswith(("gpt-6", "o3", "o4"))
            if self.config.openai_api_key and has_cf and gw and cf_token:
                headers = {
                    **base_headers,
                    "Authorization": f"Bearer {self.config.openai_api_key}",
                    "cf-aig-authorization": f"Bearer {cf_token}",
                }
                if use_responses:
                    return _Route(
                        protocol="openai-responses",
                        url=f"{gw}/openai/responses",
                        headers=headers,
                        wire_model=bare,
                    )
                return _Route(
                    protocol="openai",
                    url=f"{gw}/compat/chat/completions",
                    headers=headers,
                    wire_model=model.id,
                )
            if self.config.openai_api_key:
                headers = {
                    **base_headers,
                    "Authorization": f"Bearer {self.config.openai_api_key}",
                }
                if use_responses:
                    return _Route(
                        protocol="openai-responses",
                        url="https://api.openai.com/v1/responses",
                        headers=headers,
                        wire_model=bare,
                    )
                return _Route(
                    protocol="openai",
                    url="https://api.openai.com/v1/chat/completions",
                    headers=headers,
                    wire_model=bare,
                )
            if has_cf and gw and cf_token:
                headers = {**base_headers, "cf-aig-authorization": f"Bearer {cf_token}"}
                if use_responses:
                    return _Route(
                        protocol="openai-responses",
                        url=f"{gw}/openai/responses",
                        headers=headers,
                        wire_model=bare,
                    )
                return _Route(
                    protocol="openai",
                    url=f"{gw}/compat/chat/completions",
                    headers=headers,
                    wire_model=model.id,
                )
            raise GatewayConfigError(
                f"Model {model.id} requires OPENAI_API_KEY or Cloudflare AI Gateway BYOK credentials."
            )

        # 6. Generic OpenAI-compatible provider or CF GW fallback
        if model.provider == "openai-compat" and self.config.openai_compat_base_url:
            headers = dict(base_headers)
            if self.config.openai_compat_api_key:
                headers["Authorization"] = f"Bearer {self.config.openai_compat_api_key}"
            return _Route(
                protocol="openai",
                url=f"{self.config.openai_compat_base_url}/chat/completions",
                headers=headers,
                wire_model=model.id,
            )

        if has_cf and gw and cf_token:
            headers = {**base_headers, "cf-aig-authorization": f"Bearer {cf_token}"}
            return _Route(
                protocol="openai",
                url=f"{gw}/compat/chat/completions",
                headers=headers,
                wire_model=model.id,
            )

        raise GatewayConfigError(
            f"No route configured for model {model.id} (provider={model.provider})."
        )

    def _build_payload(
        self,
        route: _Route,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
    ) -> dict[str, Any]:
        if route.protocol == "anthropic":
            system_prompt, anthropic_messages = _convert_messages_to_anthropic(messages)
            payload: dict[str, Any] = {
                "model": route.wire_model,
                "max_tokens": model.max_tokens,
                "cache_control": {"type": "ephemeral"},
                "messages": anthropic_messages,
            }
            if system_prompt:
                payload["system"] = system_prompt
            if model.supports_temperature and model.temperature is not None:
                payload["temperature"] = model.temperature
            if tools:
                payload["tools"] = _convert_tools_to_anthropic(tools)
                tc = _convert_tool_choice_to_anthropic(tool_choice)
                if tc is not None:
                    payload["tool_choice"] = tc
            return payload

        if route.protocol == "openai-responses":
            instructions, input_items = _convert_messages_to_openai_responses(messages)
            payload = {
                "model": route.wire_model,
                "input": input_items,
                "max_output_tokens": model.max_tokens,
            }
            if instructions:
                payload["instructions"] = instructions
            if model.reasoning_effort:
                payload["reasoning"] = {"effort": model.reasoning_effort}
            if tools:
                payload["tools"] = _convert_tools_to_openai_responses(tools)
                tc = _convert_tool_choice_to_openai_responses(tool_choice)
                if tc is not None:
                    payload["tool_choice"] = tc
            return payload

        # OpenAI / Cloudflare AI Gateway compat payload
        token_limit_key = (
            "max_completion_tokens"
            if model.provider == "openai"
            else "max_tokens"
        )
        payload = {
            "model": route.wire_model,
            "messages": messages,
            token_limit_key: model.max_tokens,
        }
        if model.supports_temperature and model.temperature is not None:
            payload["temperature"] = model.temperature
        if model.reasoning_effort and model.provider in ("workers-ai", "openai", "google-ai-studio"):
            payload["reasoning_effort"] = model.reasoning_effort
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        return payload

    async def chat(
        self,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> ChatResponse:
        """Send a chat completion request with routing, normalization, and retry handling."""
        return await self._chat_internal(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_retries=self.max_retries,
        )

    async def _chat_internal(
        self,
        *,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        max_retries: int,
    ) -> ChatResponse:
        if self.mock:
            return self._mock_chat(model, messages, tools, tool_choice)

        route = self._resolve_route(model)
        payload = self._build_payload(route, model, messages, tools, tool_choice)
        client = self._ensure_client()

        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await client.post(route.url, headers=route.headers, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_error = exc
                if attempt < max_retries:
                    await self._sleep_backoff(attempt)
                    continue
                raise GatewayError(
                    f"Network/timeout error calling {model.id} after {attempt + 1} attempts: {exc}"
                ) from exc

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise GatewayError(
                        f"Invalid JSON response from {model.id}: {resp.text[:300]}"
                    ) from exc
                if route.protocol == "anthropic":
                    return parse_anthropic_response(
                        data, model, tools=tools, tool_choice=tool_choice, latency_ms=elapsed_ms
                    )
                if route.protocol == "openai-responses":
                    return parse_openai_responses_response(
                        data, model, tools=tools, tool_choice=tool_choice, latency_ms=elapsed_ms
                    )
                return parse_openai_response(
                    data, model, tools=tools, tool_choice=tool_choice, latency_ms=elapsed_ms
                )

            snippet = resp.text[:400].strip()
            if resp.status_code in FATAL_STATUS_CODES:
                raise GatewayHTTPError(
                    f"HTTP {resp.status_code} for {model.id} at {route.url}: {snippet}",
                    status_code=resp.status_code,
                    model_id=model.id,
                    response_body=snippet,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = GatewayHTTPError(
                    f"HTTP {resp.status_code} for {model.id}: {snippet}",
                    status_code=resp.status_code,
                    model_id=model.id,
                    response_body=snippet,
                )
                if attempt < max_retries:
                    retry_after = self._parse_retry_after(resp.headers.get("retry-after"))
                    await self._sleep_backoff(attempt, retry_after=retry_after)
                    continue
                raise last_error

            # Any other non-200 status (e.g. 400 / 422) fails immediately
            raise GatewayHTTPError(
                f"HTTP {resp.status_code} for {model.id} at {route.url}: {snippet}",
                status_code=resp.status_code,
                model_id=model.id,
                response_body=snippet,
            )

        raise GatewayError(f"Request failed for {model.id}: {last_error}")

    @staticmethod
    def _parse_retry_after(header_value: str | None) -> float | None:
        if not header_value:
            return None
        try:
            seconds = float(header_value.strip())
            return max(0.0, min(seconds, 30.0))
        except ValueError:
            return None

    async def _sleep_backoff(self, attempt: int, retry_after: float | None = None) -> None:
        if self.base_retry_delay <= 0:
            return
        if retry_after is not None:
            delay = retry_after
        else:
            delay = self.base_retry_delay * (2**attempt) + random.uniform(0.0, 0.25)
        await asyncio.sleep(delay)

    async def probe_model(self, model: ModelSpec) -> ProbeResult:
        """Send a minimal probe request to verify model reachability and auth."""
        if self.mock:
            return ProbeResult(
                model_id=model.id,
                reachable=True,
                http_status=200,
                latency_ms=1.0,
                error=None,
            )

        probe_spec = model.model_copy(update={"max_tokens": min(model.max_tokens, 64)})
        t0 = time.perf_counter()
        try:
            resp = await self._chat_internal(
                model=probe_spec,
                messages=[{"role": "user", "content": "Reply with OK"}],
                tools=None,
                tool_choice=None,
                max_retries=min(self.max_retries, 1),
            )
            return ProbeResult(
                model_id=model.id,
                reachable=True,
                http_status=200,
                latency_ms=resp.latency_ms,
                error=None,
            )
        except GatewayHTTPError as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ProbeResult(
                model_id=model.id,
                reachable=False,
                http_status=exc.status_code,
                latency_ms=elapsed_ms,
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ProbeResult(
                model_id=model.id,
                reachable=False,
                http_status=None,
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    def _mock_chat(
        self,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
    ) -> ChatResponse:
        """Deterministic offline mock returning realistic tool calls and grounded decisions."""
        all_text = "\n".join(str(m.get("content") or "") for m in messages)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        tool_names = _extract_allowed_tool_names(tools)

        # Deterministic seed based on model + opening prompt
        seed_input = f"{model.id}:{messages[0].get('content', '') if messages else ''}"
        digest = hashlib.sha256(seed_input.encode("utf-8")).hexdigest()
        seed_int = int(digest[:8], 16)

        prompt_tokens = max(64, len(all_text) // 4)
        completion_tokens = 128 + (seed_int % 96)
        neurons = float(completion_tokens * 2) if model.provider == "workers-ai" else 0.0
        cost_usd = estimate_cost_usd(
            model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=0,
            neurons=neurons,
        )

        # Extract candidate event IDs, tactics, and techniques from tool outputs or prompt
        seen_ids: list[str] = []
        for source in [*(str(m.get("content") or "") for m in tool_msgs), all_text]:
            for match in _EVENT_ID_RE.findall(source):
                if match not in seen_ids:
                    seen_ids.append(match)
            for match in _EVT_TOKEN_RE.findall(source):
                if match not in seen_ids:
                    seen_ids.append(match)
        evidence_ids = seen_ids[:3]

        tactics = _TACTIC_RE.findall(all_text)
        techniques = _TECHNIQUE_RE.findall(all_text)
        tactic_id = tactics[0] if tactics else "TA0006"
        technique_ids = list(dict.fromkeys(techniques[:2])) or ["T1003"]

        # Simple deterministic heuristic: detect benign/maintenance cues in observed telemetry
        lower_text = all_text.lower()
        looks_benign = any(
            cue in lower_text
            for cue in (
                "scheduled maintenance",
                "approved change",
                "authorized backup",
                "benign",
                "false positive",
                "planned patching",
            )
        )

        # Turn 0 with investigation tools -> issue deterministic investigation tool call
        if tools and not tool_msgs:
            for search_tool in ("search_events", "search_npl"):
                if search_tool in tool_names:
                    tc = ToolCall(
                        id=f"mock_call_{digest[:8]}_0",
                        name=search_tool,
                        arguments={"query": "*", "limit": 25},
                        raw_arguments='{"query": "*", "limit": 25}',
                    )
                    return ChatResponse(
                        content="",
                        tool_calls=[tc],
                        finish_reason="tool_calls",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        neurons=neurons,
                        cost_usd=cost_usd,
                        latency_ms=5.0,
                        model_id=model.id,
                    )
            if "run_sql" in tool_names:
                sql = "SELECT id, timestamp, metadata_log_source, message FROM events LIMIT 25"
                tc = ToolCall(
                    id=f"mock_call_{digest[:8]}_0",
                    name="run_sql",
                    arguments={"sql": sql, "limit": 25},
                    raw_arguments=json.dumps({"sql": sql, "limit": 25}),
                )
                return ChatResponse(
                    content="",
                    tool_calls=[tc],
                    finish_reason="tool_calls",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    neurons=neurons,
                    cost_usd=cost_usd,
                    latency_ms=5.0,
                    model_id=model.id,
                )

        # Turn 1+ (or no investigation tools): build structured decision payload
        decision_payload: dict[str, Any] = {
            "decision": "suppress" if looks_benign else "escalate",
            "verdict": "benign" if looks_benign else "escalated",
            "disposition": "benign" if looks_benign else "true_positive",
            "confidence": 0.82 if not looks_benign else 0.78,
            "tactic_id": tactic_id,
            "technique_ids": technique_ids,
            "cited_evidence_ids": evidence_ids,
            "evidence_ids": evidence_ids,
            "cited_event_ids": evidence_ids,
            "proposed_soar_actions": [],
            "rationale": (
                f"Mock analysis by {model.display_name} grounded in {len(evidence_ids)} event(s)."
            ),
        }

        # Check if a submit/finalize tool is available or forced
        forced = _extract_forced_tool_name(tool_choice)
        submit_tools = sorted(
            n
            for n in tool_names
            if n.startswith(("submit", "finalize", "finish", "record_verdict", "complete"))
        )
        chosen_submit = forced if (forced and forced in tool_names) else (
            submit_tools[0] if submit_tools else None
        )
        if chosen_submit:
            tc = ToolCall(
                id=f"mock_call_{digest[:8]}_final",
                name=chosen_submit,
                arguments=decision_payload,
                raw_arguments=json.dumps(decision_payload, ensure_ascii=False),
            )
            return ChatResponse(
                content="",
                tool_calls=[tc],
                finish_reason="tool_calls",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                neurons=neurons,
                cost_usd=cost_usd,
                latency_ms=5.0,
                model_id=model.id,
                parsed_json=decision_payload,
            )

        content_json = json.dumps(decision_payload, ensure_ascii=False)
        return ChatResponse(
            content=content_json,
            tool_calls=[],
            finish_reason="stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            neurons=neurons,
            cost_usd=cost_usd,
            latency_ms=5.0,
            model_id=model.id,
            parsed_json=decision_payload,
        )


__all__ = [
    "ANTHROPIC_VERSION",
    "FATAL_STATUS_CODES",
    "RETRYABLE_STATUS_CODES",
    "USER_AGENT",
    "WORKERS_AI_COST_PER_NEURON",
    "ChatResponse",
    "GatewayClient",
    "GatewayConfigError",
    "GatewayError",
    "GatewayHTTPError",
    "ProbeResult",
    "ProviderConfig",
    "ToolCall",
    "estimate_cost_usd",
    "extract_json_object",
    "load_model_registry",
    "parse_anthropic_response",
    "parse_openai_response",
    "parse_tool_arguments",
    "strip_markdown_fences",
]
