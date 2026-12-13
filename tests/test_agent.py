"""Milestone 4: the agent loop, tools and submission checks, tested offline with scripted fake models."""
from __future__ import annotations

import itertools
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from agent.investigate import final_label, investigate, merge_findings
from agent.loop import DEFAULT_MODEL, AccountRun, AnthropicClient, Usage, review_account
from agent.submission import SubmissionError, parse_submission
from agent.tools import ToolBox, ToolError
from core.findings import EntryLine, Finding
from core.flux import FluxRow, Thresholds, screen
from core.loader import load_close
from datagen.generate import generate, write
from detectors.index import build_index
from evaluation.metrics import summarise
from evaluation.score import score


# --- fake model plumbing -----------------------------------------------------
_ids = itertools.count()


def tool_use(name: str, **inp: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"tu_{next(_ids)}", name=name, input=inp)


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def response(*blocks: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks), usage=SimpleNamespace(input_tokens=100, output_tokens=10,
                                                                       cache_read_input_tokens=80))


class FakeClient:
    """Answers each call with policy(messages); records every request."""

    def __init__(self, policy: Callable[[list[dict]], SimpleNamespace]) -> None:
        self.policy, self.calls, self._lock = policy, [], threading.Lock()

    def create(self, **kwargs: Any) -> SimpleNamespace:
        with self._lock:  # snapshot: the loop keeps appending to the same messages list
            self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.policy(kwargs["messages"])


def account_of(messages: list[dict]) -> str:
    return re.match(r"Account (\S+)", messages[0]["content"]).group(1)


# --- fixtures ----------------------------------------------------------------
@pytest.fixture(scope="module")
def medium(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    folder = write(generate(5, "medium"), tmp_path_factory.mktemp("m4"))
    return folder, json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def box(medium: tuple[Path, dict]) -> ToolBox:
    data = load_close(medium[0])
    return ToolBox(build_index(data), {r.code: r for r in screen(data.tb_prev, data.tb_curr)})


def _err(key: dict, kind: str) -> dict:
    return next(e for e in key["errors"] if e["type"] == kind)


# --- tools -------------------------------------------------------------------
@pytest.mark.unit
def test_tools_return_grounded_data(box: ToolBox, medium: tuple[Path, dict]) -> None:
    key = medium[1]
    rent = _err(key, "wrong_period")
    bridge = box.get_account_bridge("6100")
    assert sum(d["delta"] for d in bridge["drivers"]) == bridge["delta"]
    j = box.get_journal(rent["je_ids"][0])
    assert sum(ln["debit"] - ln["credit"] for ln in j["lines"]) == 0
    hist = box.get_counterparty_history("prestige park leasing llp")  # case-insensitive
    assert hist["vendor_master"]["default_account"] == "6100" and len(hist["bills"]) >= 3
    tx = box.get_transactions("6100", "both", limit=2)
    assert tx["shown"] == 2 and tx["total_lines"] >= 3
    assert any(rent["je_ids"][0] in s["je_ids"] for s in box.get_rule_signals("6100")["signals"])


@pytest.mark.unit
@pytest.mark.parametrize("name,args,message", [
    ("get_account_bridge", {"account_code": "9999"}, "unknown account"),
    ("get_journal", {"je_id": "JE-0"}, "no journal"),
    ("get_transactions", {"account_code": "6100", "period": "last"}, "period must be"),
    ("get_counterparty_history", {"name": "Nobody Ltd"}, "no vendor"),
    ("get_journal", {"je": "x"}, "bad arguments"),
    ("drop_table", {}, "unknown tool"),
])
def test_tool_errors(box: ToolBox, name: str, args: dict, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        box.dispatch(name, args)


# --- submission --------------------------------------------------------------
def _submit(account: str, label: str, errors: list[dict] | None = None) -> dict:
    return {"account_code": account, "label": label, "summary": "s", "drivers": [], "errors": errors or []}


@pytest.mark.unit
def test_submission_builds_fix_in_code(box: ToolBox, medium: tuple[Path, dict]) -> None:
    rent = _err(medium[1], "wrong_period")
    review = parse_submission(box.ix, "6100", _submit("6100", "booking_error", [
        {"type": "wrong_period", "je_id": rent["je_ids"][0], "confidence": 0.9, "reasoning": "Dec rent"}]))
    (f,) = review.findings
    assert set(f.accounts) == set(rent["accounts"]) and f.detector == "agent"
    assert {(ln.account, ln.debit, ln.credit) for ln in f.proposed_entry} == \
        {(r["account_code"], r["debit"], r["credit"]) for r in rent["correct_entry"]}


@pytest.mark.unit
@pytest.mark.parametrize("errors,label,message", [
    ([], "booking_error", "needs at least one entry"),
    ([{"type": "duplicate", "je_id": "JE-0", "confidence": 0.5, "reasoning": ""}], "mixed", "no journal"),
    ([{"type": "misclassification", "je_id": "@rent", "confidence": 0.5, "reasoning": ""}], "mixed",
     "needs reclass_to_account"),
    ([{"type": "transposition", "je_id": "@rent", "confidence": 0.5, "reasoning": ""}], "mixed",
     "needs true_net_amount"),
    ([{"type": "accrual_not_reversed", "je_id": "@rent", "confidence": 0.5, "reasoning": ""}], "mixed",
     "not a 2026-10 journal"),
    ([{"type": "wrong_period", "je_id": "@rent", "confidence": 1.5, "reasoning": ""}], "mixed", "confidence"),
    ([], "suspicious", "label must be"),
])
def test_submission_rejections(box: ToolBox, medium: tuple[Path, dict], errors: list, label: str,
                               message: str) -> None:
    rent_je = _err(medium[1], "wrong_period")["je_ids"][0]
    errors = [{**e, "je_id": rent_je if e["je_id"] == "@rent" else e["je_id"]} for e in errors]
    with pytest.raises(SubmissionError, match=message):
        parse_submission(box.ix, "6100", _submit("6100", label, errors))


# --- loop --------------------------------------------------------------------
@pytest.mark.unit
def test_loop_returns_tool_errors_and_accepts_a_resubmission(box: ToolBox) -> None:
    script = iter([
        response(text("Looking."), tool_use("get_journal", je_id="JE-0")),          # tool error
        response(text("No tools this time.")),                                       # nudged
        response(tool_use("submit_account_review", **_submit("6100", "booking_error"))),  # rejected
        response(tool_use("submit_account_review", **_submit("6100", "business_change"))),  # accepted
    ])
    client = FakeClient(lambda _: next(script))
    run = review_account(client, "m", box, box.flux["6100"], Thresholds())
    assert run.review is not None and run.review.label == "business_change"
    assert run.turns == 4 and run.usage.calls == 4 and run.usage.input_tokens == 400
    second_user = client.calls[1]["messages"][2]["content"]
    assert second_user[0]["is_error"] and "no journal" in second_user[0]["content"]
    assert client.calls[2]["messages"][-1]["content"].startswith("Use the tools")
    rejected = client.calls[3]["messages"][-1]["content"][0]
    assert rejected["is_error"] and "needs at least one entry" in rejected["content"]
    assert client.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.unit
def test_loop_gives_up_after_max_turns(box: ToolBox) -> None:
    client = FakeClient(lambda _: response(tool_use("get_rule_signals", account_code="6100")))
    run = review_account(client, "m", box, box.flux["6100"], Thresholds(), max_turns=3)
    assert run.review is None and "3 turns" in run.error and len(client.calls) == 3


@pytest.mark.unit
def test_unfinished_account_falls_back_to_rules_label(medium: tuple[Path, dict]) -> None:
    client = FakeClient(lambda _: response(text("thinking...")))
    report = investigate(load_close(medium[0]), client=client, accounts=["6100"])
    (a,) = report.assessments
    assert a.label == "booking_error" and "rules label used" in a.note
    assert report.notes and dict(report.usage)["calls"] == 10


@pytest.mark.unit
def test_merge_keeps_most_confident_duplicate_report() -> None:
    entry = (EntryLine("1500", debit=1), EntryLine("6610", credit=1))
    low, high = (Finding("misclassification", ("J",), ("6610",), 1, c, "", entry, "agent") for c in (0.6, 0.9))
    runs = [AccountRun(a, SimpleNamespace(findings=(f,)), 1, Usage()) for a, f in (("6610", low), ("1500", high))]
    assert [f.confidence for f in merge_findings(runs)] == [0.9]


@pytest.mark.unit
def test_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicClient()


# --- oracle: a perfect model, end to end ---------------------------------------
def oracle_policy(key: dict) -> Callable[[list[dict]], SimpleNamespace]:
    """Looks once at the rule signals, then submits exactly what the answer key says."""
    labels = {f["account_code"]: f["expected_label"] for f in key["flux_flags"]}

    def as_submission(e: dict) -> dict:
        sub = {"type": e["type"], "je_id": e["je_ids"][0], "confidence": 0.9, "reasoning": e["description"]}
        if e["type"] == "misclassification":
            sub["reclass_to_account"] = next(r["account_code"] for r in e["correct_entry"]
                                             if r["debit"] and r["account_code"] in e["accounts"])
        if e["type"] == "transposition":
            sub["true_net_amount"] = int(re.search(r"instead of ([\d,]+)", e["description"]).group(1).replace(",", ""))
        return sub

    def policy(messages: list[dict]) -> SimpleNamespace:
        account = account_of(messages)
        if len(messages) == 1:
            return response(tool_use("get_rule_signals", account_code=account))
        errors = [as_submission(e) for e in key["errors"] if account in e["accounts"]]
        return response(tool_use("submit_account_review", **_submit(account, labels[account], errors)))
    return policy


@pytest.mark.integration
@pytest.mark.parametrize("seed,difficulty", [(0, "easy"), (5, "medium"), (2, "hard"), (7, "hard")])
def test_oracle_model_scores_perfectly(tmp_path: Path, seed: int, difficulty: str) -> None:
    folder = write(generate(seed, difficulty), tmp_path)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    report = investigate(load_close(folder), client=FakeClient(oracle_policy(key)), workers=4)
    m = summarise([score(report, key)])
    assert (m["recall_in_scope"], m["precision"], m["entry_exact"], m["label_accuracy"]) == (1.0, 1.0, 1.0, 1.0)
    assert not report.notes and report.method == f"agent:{DEFAULT_MODEL}"


@pytest.mark.unit
def test_api_failure_falls_back_to_rules_label(medium: tuple[Path, dict]) -> None:
    def broken(_: list[dict]) -> SimpleNamespace:
        raise RuntimeError("NVIDIA API error 503")
    report = investigate(load_close(medium[0]), client=FakeClient(broken), accounts=["6100"])
    (a,) = report.assessments
    assert a.label == "booking_error" and "model call failed" in a.note and "503" in report.notes[0]


def _dup(amount: int, account: str = "6610") -> Finding:
    entry = (EntryLine("2100", debit=amount), EntryLine(account, credit=amount))
    return Finding("duplicate", ("J1",), (account,), amount, 0.9, "", entry, "agent")


PL_ROW = FluxRow("6610", "Repairs", "PL", 1_000_000, 1_200_000, True)
BS_ROW = FluxRow("1200", "Receivables", "BS", 1_000_000, 1_200_000, True)


@pytest.mark.unit
@pytest.mark.parametrize("agent_label", ["mixed", "booking_error", "business_change", "knock_on"])
def test_code_sets_booking_error_when_errors_explain_the_movement(agent_label: str) -> None:
    assert final_label(PL_ROW, agent_label, [_dup(200_000)], Thresholds()) == "booking_error"


@pytest.mark.unit
@pytest.mark.parametrize(("agent_label", "expected"), [("mixed", "mixed"), ("business_change", "mixed"),
                                                       ("booking_error", "booking_error"),
                                                       ("normal_volatility", "booking_error")])
def test_mixed_needs_a_claimed_change_and_a_rest_that_still_breaches(agent_label: str, expected: str) -> None:
    assert final_label(PL_ROW, agent_label, [_dup(50_000)], Thresholds()) == expected


@pytest.mark.unit
@pytest.mark.parametrize("agent_label", ["business_change", "knock_on", "normal_volatility"])
def test_agent_label_kept_when_no_error_touches_the_account(agent_label: str) -> None:
    other = _dup(200_000, account="6500")
    assert final_label(BS_ROW, agent_label, [other], Thresholds()) == agent_label


@pytest.mark.unit
@pytest.mark.parametrize(("row", "expected"), [(PL_ROW, "business_change"), (BS_ROW, "knock_on")])
def test_error_label_without_an_error_falls_back_by_statement(row: FluxRow, expected: str) -> None:
    assert final_label(row, "mixed", [], Thresholds()) == expected
