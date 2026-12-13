"""NVIDIA adapter: request/response translation and key loading, all offline."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from agent import nvidia_client as nv
from agent.loop import TOOLS
from agent.prompts import system_blocks


@pytest.mark.unit
def test_tools_translate_to_functions() -> None:
    out = nv.to_openai_tools(TOOLS)
    assert [t["function"]["name"] for t in out] == [t["name"] for t in TOOLS]
    assert out[0]["type"] == "function" and out[0]["function"]["parameters"] == TOOLS[0]["input_schema"]


@pytest.mark.unit
def test_conversation_translates_to_chat_messages() -> None:
    tu = SimpleNamespace(type="tool_use", id="c1", name="get_journal", input={"je_id": "JE-1"})
    messages = [
        {"role": "user", "content": "Account 6100 ..."},
        {"role": "assistant", "content": [SimpleNamespace(type="text", text="Looking."), tu]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "no journal",
                                      "is_error": True}]},
        {"role": "assistant", "content": [SimpleNamespace(type="text", text="Hmm.")]},
        {"role": "user", "content": "Use the tools"},
    ]
    out = nv.to_openai_messages(system_blocks(), messages)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert "cache_control" not in out[0] and out[0]["content"].startswith("You are a senior accountant")
    call = out[2]["tool_calls"][0]
    assert call["id"] == "c1" and json.loads(call["function"]["arguments"]) == {"je_id": "JE-1"}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "ERROR: no journal"}
    assert "tool_calls" not in out[4]


@pytest.mark.unit
def test_response_translates_to_blocks_and_usage() -> None:
    body = {"choices": [{"message": {"content": "Checking.", "tool_calls": [
        {"id": "x", "function": {"name": "get_rule_signals", "arguments": '{"account_code": "6100"}'}},
        {"id": "y", "function": {"name": "get_journal", "arguments": "{not json"}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 20}}}
    resp = nv.from_openai_response(body)
    assert [b.type for b in resp.content] == ["text", "tool_use", "tool_use"]
    assert resp.content[1].input == {"account_code": "6100"} and resp.content[2].input == {}
    assert (resp.usage.input_tokens, resp.usage.output_tokens, resp.usage.cache_read_input_tokens) == (50, 7, 20)


@pytest.mark.unit
def test_create_posts_chat_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: int) -> SimpleNamespace:
        sent.update(url=url, headers=headers, payload=json)
        return SimpleNamespace(ok=True, json=lambda: {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(nv.requests, "post", fake_post)
    resp = nv.NvidiaClient(api_key="k").create(model="m", max_tokens=10, system=system_blocks(), tools=TOOLS,
                                               messages=[{"role": "user", "content": "hi"}])
    assert resp.content[0].text == "ok" and sent["headers"]["Authorization"] == "Bearer k"
    assert sent["payload"]["model"] == "m" and len(sent["payload"]["tools"]) == len(TOOLS)


@pytest.mark.unit
def test_create_retries_rate_limits_then_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(nv.time, "sleep", lambda _: None)
    monkeypatch.setattr(nv.requests, "post",
                        lambda *a, **k: calls.append(1) or SimpleNamespace(ok=False, status_code=429, text="slow"))
    with pytest.raises(RuntimeError, match="429"):
        nv.NvidiaClient(api_key="k").create(model="m", max_tokens=1, system="s", tools=[], messages=[])
    assert len(calls) == nv.PRIMARY_ROUNDS


@pytest.mark.unit
def test_key_loading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env.local"
    env.write_text('OTHER=1\nNVIDIA_API_KEY = "nvapi-test"\n', encoding="utf-8")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert nv.load_api_key(env) == "nvapi-test"
    monkeypatch.setenv("NVIDIA_API_KEY", "from-env")
    assert nv.load_api_key(env) == "from-env"
    monkeypatch.delenv("NVIDIA_API_KEY")
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        nv.load_api_key(tmp_path / "missing")


@pytest.mark.unit
def test_create_retries_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = iter([nv.requests.Timeout("slow"), SimpleNamespace(ok=True, json=lambda: {"choices": [{"message": {}}]})])

    def flaky(*a: Any, **k: Any) -> Any:
        r = next(attempts)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(nv.time, "sleep", lambda _: None)
    monkeypatch.setattr(nv.requests, "post", flaky)
    assert nv.NvidiaClient(api_key="k").create(model="m", max_tokens=1, system="s", tools=[], messages=[]).content == []


def _eps(*names: str) -> tuple[nv.Endpoint, ...]:
    return tuple(nv.Endpoint(n, f"https://{n}/chat", f"key-{n}", "router-model" if n == "router" else "",
                             last_resort=n == "router") for n in names)


def _scripted_post(replies: dict[str, list[Any]], seen: list[tuple[str, str]]) -> Callable[..., Any]:
    def post(url: str, headers: dict, json: dict, timeout: int) -> Any:
        host = url.split("/")[2]
        seen.append((host, json["model"]))
        r = replies[host].pop(0)
        if isinstance(r, Exception):
            raise r
        if isinstance(r, int):
            return SimpleNamespace(ok=False, status_code=r, text="nope")
        return SimpleNamespace(ok=True, json=lambda: {"choices": [{"message": {"content": r}}]})
    return post


@pytest.mark.unit
def test_nvidia_keys_get_every_pass_before_the_last_resort(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    waits: list[float] = []
    monkeypatch.setattr(nv.time, "sleep", waits.append)
    n = nv.PRIMARY_ROUNDS
    monkeypatch.setattr(nv.requests, "post", _scripted_post(
        {"k1": [429] * n, "k2": [nv.requests.ConnectionError("x")] * n, "router": ["from router"]}, seen))
    resp = nv.NvidiaClient(endpoints=_eps("k1", "router", "k2")).create(
        model="nvidia/ultra", max_tokens=1, system="s", tools=[], messages=[])
    assert resp.content[0].text == "from router"
    assert seen == [("k1", "nvidia/ultra"), ("k2", "nvidia/ultra")] * n + [("router", "router-model")]
    assert len(waits) == n - 1 and all(b <= w <= b + 2 for b, w in zip(nv.BACKOFF_SECONDS, waits))


@pytest.mark.unit
def test_second_nvidia_key_after_a_wait_beats_the_last_resort(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(nv.time, "sleep", lambda _: None)
    monkeypatch.setattr(nv.requests, "post", _scripted_post({"k1": [429, "k1 later"], "k2": [429], "router": []}, seen))
    resp = nv.NvidiaClient(endpoints=_eps("k1", "k2", "router")).create(
        model="m", max_tokens=1, system="s", tools=[], messages=[])
    assert resp.content[0].text == "k1 later" and [h for h, _ in seen] == ["k1", "k2", "k1"]


@pytest.mark.unit
def test_primary_key_is_tried_first_on_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(nv.requests, "post", _scripted_post({"k1": [503, "second"], "k2": ["first"]}, seen))
    client = nv.NvidiaClient(endpoints=_eps("k1", "k2"))
    texts = [client.create(model="m", max_tokens=1, system="s", tools=[], messages=[]).content[0].text
             for _ in range(2)]
    assert texts == ["first", "second"] and [h for h, _ in seen] == ["k1", "k2", "k1"]


@pytest.mark.unit
def test_bad_request_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(nv.requests, "post", _scripted_post({"k1": [400], "k2": ["unused"]}, seen))
    with pytest.raises(RuntimeError, match="k1 rejected the request: HTTP 400"):
        nv.NvidiaClient(endpoints=_eps("k1", "k2")).create(model="m", max_tokens=1, system="s", tools=[], messages=[])
    assert len(seen) == 1


@pytest.mark.unit
def test_all_keys_failing_raises_after_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(nv.time, "sleep", lambda _: None)
    monkeypatch.setattr(nv.requests, "post", _scripted_post(
        {"k1": [429] * 9, "k2": [502] * 9, "router": [429] * 9}, seen))
    with pytest.raises(RuntimeError, match="All model API keys failed: k1: HTTP 429.*k2: HTTP 502.*router: HTTP 429"):
        nv.NvidiaClient(endpoints=_eps("k1", "k2", "router")).create(
            model="m", max_tokens=1, system="s", tools=[], messages=[])
    assert len(seen) == 2 * nv.PRIMARY_ROUNDS + nv.LAST_RESORT_ROUNDS


@pytest.mark.unit
def test_endpoints_from_env_order_and_no_key_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env.local"
    env.write_text("NVIDIA_API_KEY=a\nNVIDIA_API_KEY_2=b\nOPENROUTER_API_KEY=sk-or-secret\n", encoding="utf-8")
    for n in ("NVIDIA_API_KEY", "NVIDIA_API_KEY_2", "NVIDIA_API_KEY_3", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"):
        monkeypatch.delenv(n, raising=False)
    eps = nv.endpoints_from_env(env)
    assert [e.name for e in eps] == ["NVIDIA_API_KEY", "NVIDIA_API_KEY_2", "OPENROUTER_API_KEY"]
    assert eps[2].url == nv.OPENROUTER_URL and eps[2].model_for("nvidia/ultra") == "nvidia/ultra:free"
    assert eps[0].model_for("nvidia/ultra") == "nvidia/ultra" and eps[2].model == ""
    assert [e.last_resort for e in eps] == [False, False, True] and eps[2].key == "sk-or-secret" and "sk-or-secret" not in repr(eps[2])
    with pytest.raises(RuntimeError, match="No NVIDIA_API_KEY"):
        nv.endpoints_from_env(tmp_path / "missing")


@pytest.mark.unit
def test_openrouter_model_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env.local"
    env.write_text("OPENROUTER_API_KEY=k\nOPENROUTER_MODEL=vendor/other\n", encoding="utf-8")
    for n in ("NVIDIA_API_KEY", "NVIDIA_API_KEY_2", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"):
        monkeypatch.delenv(n, raising=False)
    (ep,) = nv.endpoints_from_env(env)
    assert ep.model_for("nvidia/ultra") == "vendor/other"
    assert nv.Endpoint("r", "u", "k", suffix=":free").model_for("m:free") == "m:free"
