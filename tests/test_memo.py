"""Milestone 6: the memo's numbers all come from code."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from baselines import rules
from core.loader import CloseData, load_close
from datagen.generate import generate, write
from memo.assemble import MemoProse, render
from memo.facts import MemoInputs, build_inputs, fact_sheet, facts_of, money
from memo.grounding import ungrounded
from memo.write import MAX_ATTEMPTS, parse_prose, write_memo


@pytest.fixture(scope="module")
def close(tmp_path_factory: pytest.TempPathFactory) -> CloseData:
    return load_close(write(generate(42, "medium"), tmp_path_factory.mktemp("m6")))


@pytest.fixture(scope="module")
def inputs(close: CloseData) -> MemoInputs:
    return build_inputs(close, rules.investigate(close))


@pytest.mark.integration
def test_code_written_memo_is_fully_grounded(inputs: MemoInputs) -> None:
    md = render(inputs, MemoProse())
    assert ungrounded(md, facts_of(inputs)) == ()
    for section in ("## Headline", "## Significant movements", "## Booking errors", "## Items needing review",
                    "## Residual"):
        assert section in md
    assert all(a.row.code in md for a in inputs.accounts)


@pytest.mark.integration
def test_fact_sheet_numbers_all_ground(inputs: MemoInputs) -> None:
    assert ungrounded(str(fact_sheet(inputs)), facts_of(inputs)) == ()


@pytest.mark.integration
def test_profit_impact_is_minus_the_pl_side_of_the_corrections(close: CloseData, inputs: MemoInputs) -> None:
    pl = {r.code for r in close.tb_curr if r.statement == "PL"}
    expected = -sum(ln.net for f in inputs.findings for ln in f.proposed_entry if ln.account in pl)
    assert inputs.profit_impact == expected and inputs.findings
    assert inputs.counts["flagged_accounts"] == len(inputs.accounts) == 25


@pytest.mark.integration
def test_model_prose_lands_in_its_sections(inputs: MemoInputs) -> None:
    code = inputs.accounts[0].row.code
    md = render(inputs, MemoProse(headline=("one", "two", "three"), comments={code: "Rent doubled | new lease"},
                                  review_note="Check the bonus provision.", residual_note="Nothing else."))
    assert "- one\n- two\n- three" in md and "Rent doubled / new lease" in md
    assert "Check the bonus provision." in md and "Nothing else." in md


class Scripted:
    """Fake model that returns one prepared memo per call and keeps what it was sent."""

    def __init__(self, *drafts: dict) -> None:
        self.drafts, self.sent = list(drafts), []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.sent.append(kwargs["messages"][-1])
        args = self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        block = SimpleNamespace(type="tool_use", id=f"t{len(self.sent)}", name="submit_memo", input=args)
        return SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def _draft(inputs: MemoInputs, comment: str = "Real growth.", headline: tuple = ("a", "b", "c")) -> dict:
    a = inputs.accounts[0]
    return {"headline": list(headline), "comments": [{"account_code": a.row.code, "comment": comment}],
            "review_note": "Two items.", "residual_note": "None left."}


@pytest.mark.integration
def test_grounded_first_draft_is_accepted(inputs: MemoInputs) -> None:
    good = f"Moved {money(inputs.accounts[0].row.delta).split(' (')[0]} on new volume."
    result = write_memo(Scripted(_draft(inputs, good)), "m", inputs)
    assert result.attempts == 1 and good in result.markdown and result.first_draft_grounding == 1.0
    assert result.usage.calls == 1 and ungrounded(result.markdown, facts_of(inputs)) == ()


@pytest.mark.integration
def test_ungrounded_number_is_sent_back_for_a_redraft(inputs: MemoInputs) -> None:
    client = Scripted(_draft(inputs, "Up ₹9,99,999 this month."), _draft(inputs, "Up on new volume."))
    result = write_memo(client, "m", inputs)
    assert result.attempts == 2 and result.first_draft_ungrounded == ("₹9,99,999",)
    feedback = client.sent[1]["content"][0]
    assert feedback["is_error"] and "₹9,99,999" in feedback["content"]
    assert "Up on new volume." in result.markdown and result.first_draft_grounding == 0.0


@pytest.mark.integration
def test_after_the_last_attempt_ungrounded_sentences_are_dropped(inputs: MemoInputs) -> None:
    result = write_memo(Scripted(_draft(inputs, "Up ₹9,99,999. Driven by volume.")), "m", inputs)
    assert result.attempts == MAX_ATTEMPTS and result.stripped == ("₹9,99,999",)
    assert "Driven by volume." in result.markdown and "9,99,999" not in result.markdown
    assert ungrounded(result.markdown, facts_of(inputs)) == ()


@pytest.mark.unit
def test_structure_problems_are_reported() -> None:
    prose, problems = parse_prose({"headline": ["only one"], "comments": [{"account_code": "9999", "comment": "x"}]},
                                  {"6100"})
    assert len(problems) == 2 and "9999" in problems[1] and prose.comments == {}


@pytest.mark.integration
def test_fact_sheet_states_direction_and_what_each_fix_does(inputs: MemoInputs) -> None:
    sheet = fact_sheet(inputs)
    by_code = {a["code"]: a for a in sheet["accounts"]}
    assert by_code["2000"]["movement"].startswith("rose")  # payables: credit balance grew
    assert by_code["7100"]["movement"].startswith("fell")
    fixes = {c["journal"]: c["what_the_fix_does"] for c in sheet["corrections"]}
    assert "from 5100 Freight Inward to 7100 Freight Outward" in fixes["JE-004227"]
    assert "1400 Prepaid Expenses" in fixes["JE-004199"]
    assert sheet["accounts_still_unexplained_after_corrections"] == ["6400 Travel & Conveyance"]
