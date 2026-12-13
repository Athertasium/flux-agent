"""NVIDIA API client (OpenAI-compatible chat completions) behind the loop's Anthropic-shaped interface.

The loop speaks Anthropic Messages: system blocks, tools with input_schema, tool_use / tool_result
content blocks. This adapter translates each request to chat-completions format and each reply back,
so the loop, the tools and the offline tests stay unchanged.

Keys come from the environment, else from .env.local in the project root. Each request tries, in order:
NVIDIA_API_KEY, NVIDIA_API_KEY_2, NVIDIA_API_KEY_3 ..., then OPENROUTER_API_KEY (the same model's free
":free" variant, unless OPENROUTER_MODEL names another). A rate limit, server error, auth error or unknown-model reply moves on to
the next NVIDIA key at once; when every NVIDIA key has failed, the client waits (growing backoff) and goes
round the NVIDIA keys again. OpenRouter is the last resort, used only after those rounds run out.
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import requests

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_FREE_SUFFIX = ":free"  # free variant of the same model (lower rate limits, no charge)
ENV_FILE = Path(__file__).resolve().parent.parent / ".env.local"
FALLBACK_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
TIMEOUT_SECONDS = 300
FALLBACK_STATUS = {401, 402, 403, 404, 408, 429, 500, 502, 503, 504}  # try the next key
PRIMARY_ROUNDS = 5  # passes over the NVIDIA keys, waiting between passes, before the last resort
LAST_RESORT_ROUNDS = 2  # passes over OpenRouter before giving up
BACKOFF_SECONDS = (5, 10, 20, 40)  # wait after each failed pass, plus up to 2s jitter
MAX_EXTRA_NVIDIA_KEYS = 9
log = logging.getLogger(__name__)


def env_value(name: str, env_file: Path = ENV_FILE) -> str:
    """name from the environment, else from env_file (KEY=value lines, spaces and quotes allowed); '' if absent."""
    value = os.environ.get(name, "").strip()
    if value or not env_file.exists():
        return value
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        key, sep, raw = line.partition("=")
        if sep and key.strip().removeprefix("export ").strip() == name:
            value = raw.strip().strip('"').strip("'")
            if value:
                return value
    return ""


def load_api_key(env_file: Path = ENV_FILE) -> str:
    key = env_value("NVIDIA_API_KEY", env_file)
    if not key:
        raise RuntimeError(f"NVIDIA_API_KEY is not set in the environment or in {env_file}.")
    return key


NVIDIA_MODEL = env_value("NVIDIA_MODEL") or FALLBACK_MODEL


@dataclass(frozen=True)
class Endpoint:
    name: str  # env variable the key came from, safe to log
    url: str
    key: str
    model: str = ""  # '' = use the model the caller asked for
    suffix: str = ""  # appended to the caller's model when model is '' (OpenRouter's ':free' variants)
    last_resort: bool = False  # tried only after every primary key has failed for PRIMARY_ROUNDS passes

    def model_for(self, requested: str) -> str:
        if self.model:
            return self.model
        return requested if requested.endswith(self.suffix) else requested + self.suffix

    def __repr__(self) -> str:  # never print the key
        return f"Endpoint({self.name}, {self.url})"


def endpoints_from_env(env_file: Path = ENV_FILE) -> tuple[Endpoint, ...]:
    names = ["NVIDIA_API_KEY"] + [f"NVIDIA_API_KEY_{i}" for i in range(2, 2 + MAX_EXTRA_NVIDIA_KEYS)]
    eps = [Endpoint(n, INVOKE_URL, k) for n in names if (k := env_value(n, env_file))]
    if router := env_value("OPENROUTER_API_KEY", env_file):
        eps.append(Endpoint("OPENROUTER_API_KEY", OPENROUTER_URL, router, env_value("OPENROUTER_MODEL", env_file),
                            suffix=OPENROUTER_FREE_SUFFIX, last_resort=True))
    if not eps:
        raise RuntimeError(f"No NVIDIA_API_KEY (or OPENROUTER_API_KEY) in the environment or in {env_file}.")
    return tuple(eps)


# --- request translation: Anthropic shape -> chat completions ---------------------
def _field(block: Any, name: str, default: Any = None) -> Any:
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}} for t in tools]


def _assistant(blocks: list[Any]) -> dict[str, Any]:
    texts = [_field(b, "text", "") for b in blocks if _field(b, "type") == "text"]
    calls = [{"id": _field(b, "id"), "type": "function",
              "function": {"name": _field(b, "name"), "arguments": json.dumps(_field(b, "input", {}))}}
             for b in blocks if _field(b, "type") == "tool_use"]
    msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(t for t in texts if t) or None}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _user(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    out = []
    for b in content:
        if _field(b, "type") == "tool_result":
            text = _field(b, "content", "")
            out.append({"role": "tool", "tool_call_id": _field(b, "tool_use_id"),
                        "content": f"ERROR: {text}" if _field(b, "is_error") else text})
        else:
            out.append({"role": "user", "content": _field(b, "text", "")})
    return out


def to_openai_messages(system: list[dict[str, Any]] | str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sys_text = system if isinstance(system, str) else "\n\n".join(b["text"] for b in system)
    out: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
    for m in messages:
        out.extend([_assistant(m["content"])] if m["role"] == "assistant" else _user(m["content"]))
    return out


# --- response translation: chat completions -> Anthropic shape ----------------------
def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}  # the loop then returns "bad arguments" / a rejected submission to the model
    return parsed if isinstance(parsed, dict) else {}


def from_openai_response(body: dict[str, Any]) -> SimpleNamespace:
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    blocks = [SimpleNamespace(type="text", text=msg["content"])] if msg.get("content") else []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        blocks.append(SimpleNamespace(type="tool_use", id=tc.get("id") or f"call_{i}", name=fn.get("name", ""),
                                      input=_arguments(fn.get("arguments"))))
    u = body.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    usage = SimpleNamespace(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                            cache_read_input_tokens=cached, cache_creation_input_tokens=0)
    return SimpleNamespace(content=blocks, usage=usage)


class NvidiaClient:
    """ModelClient for NVIDIA (with key fallback). create() takes the same kwargs as Anthropic's messages.create."""

    def __init__(self, api_key: str | None = None, reasoning_effort: str | None = None,
                 endpoints: tuple[Endpoint, ...] | None = None) -> None:
        self.endpoints = endpoints or ((Endpoint("api_key", INVOKE_URL, api_key),) if api_key else endpoints_from_env())
        self._reasoning_effort = reasoning_effort

    def create(self, *, model: str, max_tokens: int, system: Any, tools: list[dict[str, Any]],
               messages: list[dict[str, Any]]) -> SimpleNamespace:
        payload: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "stream": False,
                                   "messages": to_openai_messages(system, messages),
                                   "tools": to_openai_tools(tools), "tool_choice": "auto"}
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        return from_openai_response(self._post(payload))

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        failures: dict[str, str] = {}  # latest problem per key, in key order
        primary = tuple(e for e in self.endpoints if not e.last_resort)
        last = tuple(e for e in self.endpoints if e.last_resort)
        for tier, rounds in ((primary, PRIMARY_ROUNDS), (last, LAST_RESORT_ROUNDS)):
            for round_no in range(1, rounds + 1 if tier else 1):
                for ep in tier:
                    body, problem = self._try(ep, payload)
                    if body is not None:
                        return body
                    failures[ep.name] = problem
                    log.warning("%s failed (%s), pass %d/%d", ep.name, problem, round_no, rounds)
                if round_no < rounds:
                    time.sleep(BACKOFF_SECONDS[min(round_no, len(BACKOFF_SECONDS)) - 1] + random.uniform(0, 2))
            if tier is primary and last:
                log.warning("all NVIDIA keys failed %d passes; falling back to %s", rounds, last[0].name)
        raise RuntimeError("All model API keys failed: " + " | ".join(f"{k}: {v}" for k, v in failures.items()))

    @staticmethod
    def _try(ep: Endpoint, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """(body, '') on success; (None, reason) when the next key should be tried. Raises on a bad request."""
        headers = {"Authorization": f"Bearer {ep.key}", "Accept": "application/json"}
        try:
            resp = requests.post(ep.url, headers=headers, json={**payload, "model": ep.model_for(payload["model"])},
                                 timeout=TIMEOUT_SECONDS)
        except requests.RequestException as exc:  # timeouts, dropped connections
            return None, type(exc).__name__
        if resp.ok:
            body = resp.json()
            return (body, "") if body.get("choices") else (None, f"no choices: {str(body.get('error'))[:200]}")
        if resp.status_code in FALLBACK_STATUS:
            return None, f"HTTP {resp.status_code} {resp.text[:200]}"
        raise RuntimeError(f"{ep.name} rejected the request: HTTP {resp.status_code} {resp.text[:300]}")
