"""LLM judge for the CFO memo (milestone 6). It reads the answer key, so it lives in evaluation/.

Each criterion is scored 1-5; the target is an overall mean of at least 4.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agent.loop import ModelClient, Usage

CRITERIA = ("correct_cause", "concise", "actionable", "cfo_tone")
MAX_ATTEMPTS = 3
MAX_TOKENS = 8_192  # reasoning models spend much of this before calling the tool
SYSTEM = """You grade a month-end flux memo written for a CFO, against the answer key of what really happened
in the books. Score each criterion from 1 (poor) to 5 (could go to the CFO unchanged). Be strict.

- correct_cause: each significant movement is put down to its true cause; planted booking errors are named
  as errors with the right journal, and real business changes are not called errors.
- concise: short, no repetition or filler; the headline says the most important things first.
- actionable: clear what to correct, what to approve and what to look into next.
- cfo_tone: plain, factual and confident; no jargon dumps, no hedging, no speculation.

The memo's numbers were checked by code already; do not grade arithmetic."""

JUDGE_TOOL: dict[str, Any] = {
    "name": "submit_scores",
    "description": "Submit the grade: an integer 1-5 per criterion and a short rationale.",
    "input_schema": {
        "type": "object", "additionalProperties": False, "required": [*CRITERIA, "rationale"],
        "properties": {**{c: {"type": "integer", "minimum": 1, "maximum": 5} for c in CRITERIA},
                       "rationale": {"type": "string"}}},
}


@dataclass(frozen=True)
class JudgeScore:
    scores: tuple[tuple[str, int], ...]
    rationale: str
    usage: Usage

    @property
    def overall(self) -> float:
        return sum(v for _, v in self.scores) / len(self.scores)


def answer_summary(key: dict[str, Any]) -> dict[str, Any]:
    """What the judge needs from the answer key: the true causes, not the whole file."""
    return {
        "booking_errors": [{"type": e["type"], "journals": e["je_ids"], "accounts": e["accounts"],
                            "what_happened": e["description"], "visible_in_flux": e["in_flux_scope"]}
                           for e in key["errors"]],
        "business_changes": [{"what_happened": b["description"], "accounts": b["accounts"]}
                             for b in key["business_changes"]],
        "flagged_accounts": {f["account_code"]: f["expected_label"] for f in key["flux_flags"]},
    }


def _parse(args: dict[str, Any]) -> tuple[tuple[tuple[str, int], ...], list[str]]:
    scores, problems = [], []
    for c in CRITERIA:
        v = args.get(c)
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            problems.append(f"{c} must be an integer from 1 to 5")
        else:
            scores.append((c, v))
    return tuple(scores), problems


def judge_memo(client: ModelClient, model: str, memo: str, key: dict[str, Any]) -> JudgeScore:
    truth = json.dumps(answer_summary(key), ensure_ascii=False, indent=1)
    messages: list[dict[str, Any]] = [{"role": "user", "content": f"Answer key:\n{truth}\n\nMemo:\n{memo}"}]
    usage = Usage()
    for _ in range(MAX_ATTEMPTS):
        resp = client.create(model=model, max_tokens=MAX_TOKENS, system=[{"type": "text", "text": SYSTEM}],
                             tools=[JUDGE_TOOL], messages=messages)
        usage = usage.plus(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})
        tu = next((b for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
        if tu is None:
            messages.append({"role": "user", "content": "Call submit_scores."})
            continue
        scores, problems = _parse(dict(tu.input))
        if not problems:
            return JudgeScore(scores, str(tu.input.get("rationale", "")), usage)
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                                                      "content": "; ".join(problems)}]})
    raise RuntimeError(f"judge gave no valid scores in {MAX_ATTEMPTS} attempts")
