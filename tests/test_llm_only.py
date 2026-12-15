"""LLM-only baseline: the whole close in one prompt, tested offline with scripted fake models."""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from baselines.llm_only import METHOD, investigate, parse_close
from baselines.llm_only_prompt import CLOSE_TOOL, opening_message, render_gl
from core.flux import Thresholds, screen
from core.loader import CloseData, load_close
from datagen.generate import generate, write
from detectors.index import build_index
from evaluation.metrics import summarise
from evaluation.score import score

_ids = itertools.count()
Policy = Callable[[list[dict]], SimpleNamespace]


def submit(**inp: Any) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id=f"tu_{next(_ids)}", name=CLOSE_TOOL["name"], input=inp)
    return SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=40_000, output_tokens=900))


def chat(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=40_000, output_tokens=50))


class FakeClient:
    def __init__(self, *replies: SimpleNamespace) -> None:
        self.replies, self.calls = list(replies), []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


def as_error(e: dict) -> dict:
    sub = {"type": e["type"], "je_id": e["je_ids"][0], "confidence": 0.9, "reasoning": e["description"]}
    if e["type"] == "misclassification":
        sub["reclass_to_account"] = next(r["account_code"] for r in e["correct_entry"]
                                         if r["debit"] and r["account_code"] in e["accounts"])
    if e["type"] == "transposition":
        sub["true_net_amount"] = int(re.search(r"instead of ([\d,]+)", e["description"]).group(1).replace(",", ""))
    return sub


def oracle(key: dict) -> dict:
    """Exactly what the answer key says, every error included (out-of-scope ones must be dropped by code)."""
    return {"accounts": [{"account_code": f["account_code"], "label": f["expected_label"], "summary": "key"}
                         for f in key["flux_flags"]],
            "errors": [as_error(e) for e in key["errors"]]}


@pytest.fixture(scope="module")
def close(tmp_path_factory: pytest.TempPathFactory) -> tuple[CloseData, dict]:
    folder = write(generate(5, "medium"), tmp_path_factory.mktemp("llm"))
    return load_close(folder), json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))


def _flagged(data: CloseData) -> set[str]:
    return {r.code for r in screen(data.tb_prev, data.tb_curr) if r.flagged}


# --- prompt ---------------------------------------------------------------------
@pytest.mark.unit
def test_prompt_holds_every_gl_line_and_flagged_account(close: tuple) -> None:
    data = close[0]
    gl = render_gl(data)
    assert len(gl.splitlines()) == len({ln.je_id for ln in data.gl})
    for ln in data.gl:
        line = next(x for x in gl.splitlines() if x.startswith(ln.je_id + " "))
        assert f"{ln.account_code} {ln.net:+d}" in line and ln.narration in line
    flagged = [r for r in screen(data.tb_prev, data.tb_curr) if r.flagged]
    text = opening_message(data, flagged, Thresholds())
    assert all(f"\n{r.code} | " in text for r in flagged) and "_answers" not in text


# --- end to end -----------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.parametrize("seed,difficulty", [(0, "easy"), (5, "medium"), (2, "hard")])
def test_oracle_model_scores_perfectly_in_one_call(tmp_path: Path, seed: int, difficulty: str) -> None:
    folder = write(generate(seed, difficulty), tmp_path)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    client = FakeClient(submit(**oracle(key)))
    report = investigate(load_close(folder), client=client, model="fake")
    m = summarise([score(report, key)])
    assert (m["recall_in_scope"], m["precision"], m["entry_exact"], m["label_accuracy"]) == (1.0, 1.0, 1.0, 1.0)
    assert len(client.calls) == 1 and report.method == f"{METHOD}:fake" and dict(report.usage)["calls"] == 1
    assert client.calls[0]["tools"] == [CLOSE_TOOL]


@pytest.mark.integration
def test_rejected_submission_is_redrafted(close: tuple) -> None:
    data, key = close
    good = oracle(key)
    bad = {"accounts": good["accounts"][1:], "errors": good["errors"] + [{"type": "duplicate", "je_id": "JE-NOPE",
                                                                         "confidence": 0.5, "reasoning": "x"}]}
    client = FakeClient(submit(**bad), submit(**good))
    report = investigate(data, client=client, model="fake")
    out = sum(not e["in_flux_scope"] for e in key["errors"])
    assert len(client.calls) == 2 and report.notes[0] == "accepted after 2 attempts"
    assert report.notes[1:] == ((f"{out} findings outside the flagged accounts dropped",) if out else ())
    retry = client.calls[1]["messages"][-1]["content"][0]
    assert retry["is_error"] and "JE-NOPE" in retry["content"] and "no review for flagged accounts" in retry["content"]


@pytest.mark.integration
def test_after_last_attempt_valid_parts_are_kept(close: tuple) -> None:
    data, key = close
    good = oracle(key)
    partial = {"accounts": good["accounts"][:3], "errors": good["errors"]}
    report = investigate(data, client=FakeClient(submit(**partial)), model="fake")
    by = {a.account: a for a in report.assessments}
    assert set(by) == _flagged(data)
    unlabelled = [a for a in report.assessments if a.note == "not reviewed by the model; rules label used"]
    assert len(unlabelled) == len(by) - 3
    assert report.findings and any("problems left after 3 attempts" in n for n in report.notes)


@pytest.mark.unit
def test_no_submission_at_all_raises(close: tuple) -> None:
    client = FakeClient(chat("I think rent went up."))
    with pytest.raises(RuntimeError, match="did not call submit_close_review"):
        investigate(close[0], client=client, model="fake")
    assert len(client.calls) == 3 and client.calls[1]["messages"][-1]["content"].startswith("Call submit_close")


@pytest.mark.integration
def test_code_overrides_a_label_that_contradicts_the_findings(close: tuple) -> None:
    data, key = close
    good = oracle(key)
    err = next(e for e in key["errors"] if e["in_flux_scope"])
    account = next(a for a in err["accounts"] if a in _flagged(data))
    accounts = [{**a, "label": "normal_volatility"} if a["account_code"] == account else a for a in good["accounts"]]
    report = investigate(data, client=FakeClient(submit(accounts=accounts, errors=good["errors"])), model="fake")
    a = next(x for x in report.assessments if x.account == account)
    assert a.label in ("booking_error", "mixed") and "model said normal_volatility" in a.note


# --- parsing --------------------------------------------------------------------
@pytest.mark.unit
def test_parse_flags_unknown_duplicate_and_bad_labels(close: tuple) -> None:
    data, key = close
    flagged = _flagged(data)
    code = sorted(flagged)[0]
    args = {"accounts": [{"account_code": code, "label": "business_change", "summary": ""},
                         {"account_code": code, "label": "business_change", "summary": ""},
                         {"account_code": "9999", "label": "knock_on", "summary": ""},
                         {"account_code": sorted(flagged)[1], "label": "weird", "summary": ""}],
            "errors": [{"type": "fraud", "je_id": "x", "confidence": 1, "reasoning": ""},
                       {"type": "duplicate", "je_id": "x", "confidence": "high", "reasoning": ""}]}
    sub = parse_close(build_index(data), flagged, args)
    text = " | ".join(sub.problems)
    for expected in ("reviewed twice", "'9999' is not a flagged account", "label must be one of",
                     "type must be one of", "confidence must be between", "no review for flagged accounts"):
        assert expected in text
    assert sub.labels == {code: ("business_change", "")} and sub.findings == ()


@pytest.mark.unit
def test_same_journal_twice_keeps_the_more_confident(close: tuple) -> None:
    data, key = close
    e = next(x for x in key["errors"] if x["in_flux_scope"] and x["type"] == "duplicate")
    lo, hi = {**as_error(e), "confidence": 0.4}, {**as_error(e), "confidence": 0.8}
    sub = parse_close(build_index(data), _flagged(data), {"accounts": [], "errors": [lo, hi]})
    assert [f.confidence for f in sub.findings] == [0.8]
