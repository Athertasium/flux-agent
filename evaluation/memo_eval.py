"""Score the CFO memo over many datasets: numeric grounding and the LLM judge (milestone 6).

Usage:  python -m evaluation.memo_eval --seeds 2 [--investigator rules|oracle] [--difficulties ...] [--model NAME]

The accounts are investigated by the rules baseline (end to end, but its misses show up as wrong causes) or by
the oracle (a perfect investigation from the answer key, so the score is the memo's alone). Either way the run
costs only the memo and judge calls. Writes evaluation/results/memo/<investigator>/memo.md (+ .json) and memos/.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from agent.loop import DEFAULT_MODEL, ModelClient
from agent.nvidia_client import NvidiaClient
from baselines import rules
from core.loader import load_close
from datagen.generate import generate, write
from evaluation.judge import CRITERIA, judge_memo
from evaluation.oracle import oracle_report
from memo.facts import build_inputs, facts_of
from memo.grounding import extract_numbers, ungrounded
from memo.write import write_memo


@dataclass(frozen=True)
class MemoScore:
    dataset: str
    drafts: int
    first_draft_numbers: int
    first_draft_ungrounded: int
    dropped: int
    final_numbers: int
    final_ungrounded: int
    scores: dict[str, int]
    overall: float
    rationale: str
    error: str = ""


def score_one(client: ModelClient, model: str, seed: int, difficulty: str, out: Path,
              investigator: str = "rules") -> MemoScore:
    name = f"{difficulty}_seed{seed}"
    with tempfile.TemporaryDirectory() as tmp:
        folder = write(generate(seed, difficulty), Path(tmp))
        key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
        data = load_close(folder)
        report = oracle_report(key) if investigator == "oracle" else rules.investigate(data)
        inputs = build_inputs(data, report)
    try:
        memo = write_memo(client, model, inputs)
    except RuntimeError as exc:
        return MemoScore(name, 0, 0, 0, 0, 0, 0, {}, 0.0, "", error=f"memo: {exc}")
    (out / "memos").mkdir(parents=True, exist_ok=True)
    (out / "memos" / f"{name}.md").write_text(memo.markdown, encoding="utf-8")
    try:
        grade = judge_memo(client, model, memo.markdown, key)
    except RuntimeError as exc:
        return MemoScore(name, 0, 0, 0, 0, 0, 0, {}, 0.0, "", error=f"judge: {exc}")
    return MemoScore(name, memo.attempts, memo.first_draft_numbers, len(memo.first_draft_ungrounded),
                     len(memo.stripped), len(extract_numbers(memo.markdown)),
                     len(ungrounded(memo.markdown, facts_of(inputs))), dict(grade.scores), grade.overall,
                     grade.rationale)


def _pct(num: int, den: int) -> str:
    return "-" if den == 0 else f"{num / den:.1%}"


def to_markdown(rows: Sequence[MemoScore]) -> str:
    ok = [r for r in rows if not r.error]
    first_n = sum(r.first_draft_numbers for r in ok)
    lines = [f"# Memo eval: {len(rows)} datasets ({len(rows) - len(ok)} failed)", "",
             "| Dataset | Drafts | First-draft grounding | Final grounding | Sentences dropped | "
             + " | ".join(CRITERIA) + " | Overall |", "|---|---:|---:|---:|---:|" + "---:|" * (len(CRITERIA) + 1)]
    for r in rows:
        if r.error:
            lines.append(f"| {r.dataset} | failed: {r.error[:80]} |")
            continue
        lines.append(f"| {r.dataset} | {r.drafts} | {_pct(r.first_draft_numbers - r.first_draft_ungrounded,
                                                          r.first_draft_numbers)} | "
                     f"{_pct(r.final_numbers - r.final_ungrounded, r.final_numbers)} | {r.dropped} | "
                     + " | ".join(str(r.scores[c]) for c in CRITERIA) + f" | {r.overall:.2f} |")
    if ok:
        mean = {c: sum(r.scores[c] for r in ok) / len(ok) for c in CRITERIA}
        lines.append(f"| **all** | {sum(r.drafts for r in ok) / len(ok):.1f} | "
                     f"{_pct(first_n - sum(r.first_draft_ungrounded for r in ok), first_n)} | "
                     f"{_pct(sum(r.final_numbers - r.final_ungrounded for r in ok), sum(r.final_numbers for r in ok))}"
                     f" | {sum(r.dropped for r in ok)} | " + " | ".join(f"{mean[c]:.2f}" for c in CRITERIA)
                     + f" | **{sum(r.overall for r in ok) / len(ok):.2f}** |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounding and judge scores for the CFO memo.")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--difficulties", default="easy,medium,hard")
    parser.add_argument("--investigator", choices=("rules", "oracle"), default="rules")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=None, help="default: evaluation/results/memo/<investigator>")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = args.out or Path("evaluation/results/memo") / args.investigator
    client: Any = NvidiaClient()
    rows = []
    for d in args.difficulties.split(","):
        for s in range(args.seeds):
            rows.append(score_one(client, args.model, s, d, out, args.investigator))
            print(f"{rows[-1].dataset}: {rows[-1].error or f'overall {rows[-1].overall:.2f}'}", flush=True)
    report = to_markdown(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memo.md").write_text(report, encoding="utf-8")
    (out / "memo.json").write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
