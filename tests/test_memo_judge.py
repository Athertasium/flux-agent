"""Milestone 6: the memo judge and the memo eval run, with a scripted model."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.loader import load_close
from corrections.validate import check_report
from datagen.generate import generate, write
from detectors.index import build_index
from evaluation.judge import CRITERIA, answer_summary, judge_memo
from evaluation.metrics import summarise
from evaluation.oracle import oracle_report
from evaluation.score import score
from memo.facts import build_inputs
from evaluation.memo_eval import score_one, to_markdown

KEY = {"errors": [{"type": "duplicate", "je_ids": ["JE-1"], "accounts": ["6300"], "description": "bill twice",
                   "in_flux_scope": True}],
       "business_changes": [{"description": "Diwali sales", "accounts": ["4000"]}],
       "flux_flags": [{"account_code": "6300", "expected_label": "booking_error"}]}


def _reply(name: str, args: dict) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name=name, input=args)
    return SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=1, output_tokens=1))


class Scripted:
    """Answers whichever tool it is offered: the memo tool with plain prose, the judge with the next grade."""

    def __init__(self, *grades: dict) -> None:
        self.grades, self.calls = list(grades), 0

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls += 1
        self.sent_max_tokens = kwargs["max_tokens"]
        tool = kwargs["tools"][0]["name"]
        if tool == "submit_memo":
            return _reply(tool, {"headline": ["Sales up.", "One duplicate bill.", "Nothing else."], "comments": [],
                                 "review_note": "", "residual_note": ""})
        return _reply(tool, self.grades.pop(0) if len(self.grades) > 1 else self.grades[0])


GOOD = {**{c: 4 for c in CRITERIA}, "correct_cause": 5, "rationale": "Names the duplicate."}


@pytest.mark.unit
def test_judge_scores_and_mean() -> None:
    grade = judge_memo(Scripted(GOOD), "m", "memo", KEY)
    assert dict(grade.scores)["correct_cause"] == 5 and grade.overall == 4.25 and grade.usage.calls == 1


@pytest.mark.unit
def test_judge_out_of_range_is_retried_then_fails() -> None:
    bad = {**GOOD, "concise": 6}
    client = Scripted(bad, GOOD)
    assert judge_memo(client, "m", "memo", KEY).overall == 4.25 and client.calls == 2
    assert client.sent_max_tokens >= 8_192
    with pytest.raises(RuntimeError):
        judge_memo(Scripted(bad), "m", "memo", KEY)


@pytest.mark.unit
def test_answer_summary_gives_the_true_causes() -> None:
    s = answer_summary(KEY)
    assert s["booking_errors"][0]["what_happened"] == "bill twice"
    assert s["business_changes"][0]["what_happened"] == "Diwali sales" and s["flagged_accounts"] == {
        "6300": "booking_error"}


@pytest.mark.integration
def test_memo_eval_scores_a_dataset_end_to_end(tmp_path: Path) -> None:
    row = score_one(Scripted(GOOD), "m", 0, "easy", tmp_path)
    assert not row.error and row.drafts == 1 and row.final_numbers > 0 and row.final_ungrounded == 0
    assert row.overall == 4.25 and (tmp_path / "memos" / "easy_seed0.md").exists()
    md = to_markdown([row])
    assert "| easy_seed0 | 1 |" in md and "**4.25**" in md


@pytest.mark.integration
@pytest.mark.parametrize(("seed", "difficulty"), [(0, "easy"), (1, "hard")])
def test_oracle_report_is_perfect_and_its_fixes_validate(tmp_path: Path, seed: int, difficulty: str) -> None:
    folder = write(generate(seed, difficulty), tmp_path)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    data, report = load_close(folder), oracle_report(key)
    m = summarise([score(report, key)])
    assert (m["recall_in_scope"], m["precision"], m["label_accuracy"], m["misstatement_removed"]) == (1, 1, 1, 1)
    assert all(c.ok for c in check_report(build_index(data), report))
    inputs = build_inputs(data, report)
    assert len(inputs.findings) == len(report.findings)


@pytest.mark.integration
def test_memo_eval_can_use_the_oracle(tmp_path: Path) -> None:
    row = score_one(Scripted(GOOD), "m", 1, "hard", tmp_path, investigator="oracle")
    assert not row.error and row.final_ungrounded == 0
