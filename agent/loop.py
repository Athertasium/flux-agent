"""Tool-use loop for one flagged account."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.nvidia_client import NVIDIA_MODEL
from agent.prompts import opening_message, system_blocks
from agent.submission import SUBMIT_TOOL, AccountReview, SubmissionError, parse_submission
from agent.tools import READ_TOOLS, ToolBox, ToolError
from core.flux import FluxRow, Thresholds

DEFAULT_MODEL = NVIDIA_MODEL
ANTHROPIC_MODEL = "claude-opus-5-5"
MAX_TURNS = 10
MAX_TOKENS = 4_096
TOOLS = READ_TOOLS + [SUBMIT_TOOL]
NUDGE = "Use the tools to check the evidence, then call submit_account_review."


class ModelClient(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class AnthropicClient:
    """Thin wrapper so the loop can be tested with a scripted fake."""

    def __init__(self) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Export it in your shell before running the agent.")
        import anthropic  # imported lazily: offline tests never need it

        self._client = anthropic.Anthropic()

    def create(self, **kwargs: Any) -> Any:
        return self._client.messages.create(**kwargs)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    calls: int = 0

    def plus(self, u: Any) -> "Usage":
        def get(name: str) -> int:
            return int(getattr(u, name, 0) or 0)
        return Usage(self.input_tokens + get("input_tokens"), self.output_tokens + get("output_tokens"),
                     self.cache_read_input_tokens + get("cache_read_input_tokens"),
                     self.cache_creation_input_tokens + get("cache_creation_input_tokens"), self.calls + 1)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def as_tuple(self) -> tuple[int, ...]:
        return (self.input_tokens, self.output_tokens, self.cache_read_input_tokens,
                self.cache_creation_input_tokens, self.calls)


@dataclass(frozen=True)
class AccountRun:
    account: str
    review: AccountReview | None
    turns: int
    usage: Usage
    tool_calls: tuple[str, ...] = field(default_factory=tuple)
    error: str | None = None


def _result(tool_use_id: str, payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": text, "is_error": is_error}


def review_account(client: ModelClient, model: str, box: ToolBox, row: FluxRow, t: Thresholds,
                   max_turns: int = MAX_TURNS) -> AccountRun:
    bridge = box.get_account_bridge(row.code)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": opening_message(row, bridge, (box.ix.prev, box.ix.curr), t)}]
    usage, calls = Usage(), []
    for turn in range(1, max_turns + 1):
        resp = client.create(model=model, max_tokens=MAX_TOKENS, system=system_blocks(), tools=TOOLS,
                             messages=messages)
        usage = usage.plus(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": NUDGE})
            continue
        results, review = [], None
        for tu in uses:
            calls.append(tu.name)
            if tu.name == SUBMIT_TOOL["name"]:
                try:
                    review = parse_submission(box.ix, row.code, tu.input)
                    results.append(_result(tu.id, "Review accepted."))
                except SubmissionError as exc:
                    results.append(_result(tu.id, "Rejected, fix and resubmit: " + "; ".join(exc.problems), True))
                continue
            try:
                results.append(_result(tu.id, box.dispatch(tu.name, dict(tu.input))))
            except ToolError as exc:
                results.append(_result(tu.id, str(exc), True))
        if review is not None:
            return AccountRun(row.code, review, turn, usage, tuple(calls))
        messages.append({"role": "user", "content": results})
    return AccountRun(row.code, None, max_turns, usage, tuple(calls),
                      error=f"no accepted submission within {max_turns} turns")
