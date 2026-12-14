"""The model writes the memo's prose from the fact sheet; code checks every number and asks for a redraft.

Usage:  python -m memo.write data/seed42_medium [--method rules|agent] [--model NAME]

Writes out/<folder>/memo.md. After MAX_ATTEMPTS drafts, sentences that still carry an ungrounded number are
dropped, so the memo that leaves this module is 100% grounded; the first draft's rate is reported too.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

from agent.loop import ModelClient, Usage
from memo.assemble import MemoProse, render
from memo.facts import MemoInputs, fact_sheet, facts_of
from memo.grounding import Facts, extract_numbers, strip_ungrounded, ungrounded

MAX_ATTEMPTS = 3
MAX_TOKENS = 8_192
SYSTEM = """You write the month-end flux memo for the CFO of an Indian company. Code has already computed every
figure and will render all tables; you write only the prose, from the fact sheet you are given.

Numbers: use only numbers that appear in the fact sheet, copied exactly as written there (the full form
₹4,20,000 or the short form ₹4.20L). Never add, subtract, average or re-round figures, and never invent
counts. Attach each number to what the fact sheet says it is: an error's amount is the correction's
"amount", a previous or current balance is not a change, a driver's contribution belongs to that driver.
A sentence needs no number to be useful: "rent doubled after the new lease" is fine.

Direction: say "rose" or "fell" exactly as the account's "movement" says. Do not reason from the sign of a
figure: liabilities and revenue are negative in the books.

Write:
- headline: exactly 3 bullets for the CFO: (1) the biggest real business movements, (2) the booking errors
  and what correcting them does to profit, (3) what still needs attention, from "accounts_needing_review"
  and "accounts_still_unexplained_after_corrections" (say so plainly if both are empty).
- comments: one per flagged account, at most 25 words, the cause in plain words from the label and top
  drivers. For a booking error, say what went wrong using the correction's "what_the_fix_does".
  Knock-on accounts move because of activity elsewhere: name that activity, nothing more.
- review_note: 1-2 sentences on "accounts_needing_review" only, or that there are none.
- residual_note: 1-2 sentences on "accounts_still_unexplained_after_corrections" only, or that none remain.
  Business-change and knock-on accounts are explained, never unexplained, even if still flagged.
Plain, factual CFO tone. No speculation beyond the fact sheet."""

MEMO_TOOL: dict[str, Any] = {
    "name": "submit_memo",
    "description": "Submit the memo prose. Numbers must be copied exactly from the fact sheet.",
    "input_schema": {
        "type": "object", "additionalProperties": False,
        "required": ["headline", "comments", "review_note", "residual_note"],
        "properties": {
            "headline": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
            "comments": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["account_code", "comment"],
                "properties": {"account_code": {"type": "string"}, "comment": {"type": "string"}}}},
            "review_note": {"type": "string"},
            "residual_note": {"type": "string"}}},
}


@dataclass(frozen=True)
class MemoResult:
    markdown: str
    prose: MemoProse
    attempts: int
    first_draft_numbers: int  # numbers in the model's first draft
    first_draft_ungrounded: tuple[str, ...]
    stripped: tuple[str, ...]  # ungrounded numbers whose sentences were dropped after the last attempt
    usage: Usage

    @property
    def first_draft_grounding(self) -> float | None:
        n = self.first_draft_numbers
        return None if n == 0 else 1 - len(self.first_draft_ungrounded) / n


def texts(prose: MemoProse) -> Iterator[tuple[str, str]]:
    for i, h in enumerate(prose.headline, 1):
        yield f"headline {i}", h
    for code, c in prose.comments.items():
        yield f"comment on {code}", c
    yield "review_note", prose.review_note
    yield "residual_note", prose.residual_note


def parse_prose(args: dict[str, Any], codes: set[str]) -> tuple[MemoProse, list[str]]:
    problems = []
    headline = tuple(str(h) for h in args.get("headline") or [] if str(h).strip())
    if len(headline) != 3:
        problems.append(f"headline needs exactly 3 non-empty bullets, got {len(headline)}")
    comments = {str(c.get("account_code")): str(c.get("comment", "")) for c in args.get("comments") or []}
    unknown = sorted(set(comments) - codes)
    if unknown:
        problems.append(f"comments for accounts that are not flagged: {unknown}")
    prose = MemoProse(headline, {k: v for k, v in comments.items() if k in codes},
                      str(args.get("review_note", "")), str(args.get("residual_note", "")))
    return prose, problems


def grounding_problems(prose: MemoProse, facts: Facts) -> list[str]:
    return [f"{where}: {m.raw}" for where, text in texts(prose) for m in ungrounded(text, facts)]


def strip(prose: MemoProse, facts: Facts) -> MemoProse:
    return replace(prose, headline=tuple(s for h in prose.headline if (s := strip_ungrounded(h, facts))),
                   comments={k: strip_ungrounded(v, facts) for k, v in prose.comments.items()},
                   review_note=strip_ungrounded(prose.review_note, facts),
                   residual_note=strip_ungrounded(prose.residual_note, facts))


def _submission(resp: Any) -> Any | None:
    return next((b for b in resp.content if getattr(b, "type", "") == "tool_use"
                 and b.name == MEMO_TOOL["name"]), None)


def _redraft(tool_use_id: str, problems: list[str]) -> dict[str, Any]:
    text = ("Rejected, fix and resubmit the whole memo. " + "; ".join(problems) +
            ". Numbers not in the fact sheet must be copied from it exactly or left out.")
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": text,
                                         "is_error": True}]}


def write_memo(client: ModelClient, model: str, inputs: MemoInputs,
               max_attempts: int = MAX_ATTEMPTS) -> MemoResult:
    facts, codes = facts_of(inputs), {a.row.code for a in inputs.accounts}
    sheet = json.dumps(fact_sheet(inputs), ensure_ascii=False, indent=1)
    messages: list[dict[str, Any]] = [{"role": "user", "content": f"Fact sheet:\n{sheet}\n\nWrite the memo."}]
    usage, prose, first = Usage(), MemoProse(), None
    for attempt in range(1, max_attempts + 1):
        resp = client.create(model=model, max_tokens=MAX_TOKENS, system=[{"type": "text", "text": SYSTEM}],
                             tools=[MEMO_TOOL], messages=messages)
        usage = usage.plus(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})
        tu = _submission(resp)
        if tu is None:
            messages.append({"role": "user", "content": "Call submit_memo with the memo."})
            continue
        prose, problems = parse_prose(dict(tu.input), codes)
        bad = grounding_problems(prose, facts)
        if first is None:
            first = (sum(len(extract_numbers(t)) for _, t in texts(prose)), tuple(b.split(": ", 1)[1] for b in bad))
        if not problems and not bad:
            return MemoResult(render(inputs, prose), prose, attempt, *first, (), usage)
        messages.append(_redraft(tu.id, problems + [f"ungrounded number in {b}" for b in bad]))
    left = tuple(b.split(": ", 1)[1] for b in grounding_problems(prose, facts))
    final = strip(prose, facts)
    return MemoResult(render(inputs, final), final, max_attempts, *(first or (0, ())), left, usage)


def main() -> None:
    from agent.investigate import PROVIDERS, investigate
    from baselines import rules
    from core.loader import load_close
    from memo.facts import build_inputs

    parser = argparse.ArgumentParser(description="Write the CFO flux memo for a close folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--method", choices=("rules", "agent"), default="rules",
                        help="who investigates the accounts (the memo is always written by the model)")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nvidia")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    make_client, default_model = PROVIDERS[args.provider]
    client, model = make_client(), args.model or default_model
    data = load_close(args.folder)
    report = rules.investigate(data) if args.method == "rules" else investigate(data, client=client, model=model)
    result = write_memo(client, model, build_inputs(data, report))
    target = args.out / args.folder.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "memo.md").write_text(result.markdown, encoding="utf-8")
    print(result.markdown)
    print(f"Drafts: {result.attempts}; first draft ungrounded: {list(result.first_draft_ungrounded) or 'none'}; "
          f"dropped: {list(result.stripped) or 'none'}. Usage: {result.usage}\nWrote {target / 'memo.md'}")


if __name__ == "__main__":
    main()
