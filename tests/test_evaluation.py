"""Milestone 3: baseline labelling, scoring, metrics, and the end-to-end harness."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from baselines.rules import assess, investigate
from core.findings import AccountAssessment, CloseReport, EntryLine, Finding
from core.flux import FluxRow, Thresholds
from core.loader import load_close
from datagen.generate import generate, write
from evaluation.metrics import by_difficulty, summarise
from agent.nvidia_client import NVIDIA_MODEL
from evaluation.compare import compare
from evaluation.run import cache_dir, evaluate, to_markdown
from evaluation.score import score

ROOT = Path(__file__).resolve().parents[1]
AGENT_SIDE = ("core", "detectors", "baselines", "agent", "corrections", "memo", "output", "review")


def _finding(je: str, kind: str = "duplicate", account: str = "6100", amount: int = 100) -> Finding:
    return Finding(kind, (je,), (account,), amount, 0.9, "", (EntryLine("2000", debit=amount),
                                                              EntryLine(account, credit=amount)), "t")


def _key(errors: list[dict], flags: list[dict]) -> dict:
    return {"meta": {"seed": 0, "difficulty": "easy"}, "errors": errors, "flux_flags": flags}


def _error(eid: str, je: str, kind: str = "duplicate", account: str = "6100", amount: int = 100,
           in_scope: bool = True) -> dict:
    return {"error_id": eid, "type": kind, "je_ids": [je], "in_flux_scope": in_scope,
            "correct_entry": [{"account_code": "2000", "debit": amount, "credit": 0},
                              {"account_code": account, "debit": 0, "credit": amount}]}


# --- architecture -----------------------------------------------------------
@pytest.mark.unit
def test_agent_side_never_imports_generator_or_answers() -> None:
    for pkg in AGENT_SIDE:
        for path in (ROOT / pkg).glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not any(n.split(".")[0] in ("datagen", "evaluation") for n in names), path
            assert "_answers" not in path.read_text(encoding="utf-8"), path


# --- baseline labels --------------------------------------------------------
@pytest.mark.unit
def test_assess_labels() -> None:
    t = Thresholds()
    rent = FluxRow("6100", "Rent", "PL", 420_000, 840_000, True)
    assert assess(rent, [_finding("J", amount=420_000)], t).label == "booking_error"
    assert assess(rent, [_finding("J", amount=100_000)], t).label == "mixed"  # 3.2L still unexplained
    assert assess(rent, [], t).label == "business_change"
    assert assess(FluxRow("2000", "AP", "BS", -1, -900_000, True), [], t).label == "knock_on"
    assert assess(rent, [_finding("J", amount=420_000)], t).explained_by_errors == 420_000


# --- scoring ----------------------------------------------------------------
@pytest.mark.unit
def test_score_matches_on_journal_and_checks_type_and_entry() -> None:
    key = _key([_error("E1", "J1"), _error("E2", "J2", kind="wrong_period"), _error("E3", "J3", in_scope=False)],
               [{"account_code": "6100", "expected_label": "booking_error"}])
    report = CloseReport("t", (_finding("J1"), _finding("J2"), _finding("J9")),
                         (AccountAssessment("6100", "mixed", 1, 1),))
    s = score(report, key)
    e1, e2, e3 = s.errors
    assert (e1.detected, e1.type_correct, e1.entry_exact) == (True, True, True)
    assert (e2.detected, e2.type_correct) == (True, False)
    assert not e3.detected
    assert [f.matched_error for f in s.findings] == ["E1", "E2", None]
    m = summarise([s])
    assert (m["recall_in_scope"], m["recall_all"], m["precision"], m["false_findings"]) == (1.0, 0.6667, 0.6667, 1)
    assert (m["type_accuracy"], m["label_accuracy"], m["error_vs_not_accuracy"]) == (0.5, 0.0, 1.0)


@pytest.mark.unit
def test_score_requires_every_flagged_account_assessed() -> None:
    key = _key([], [{"account_code": "6100", "expected_label": "business_change"}])
    with pytest.raises(ValueError, match="no assessment"):
        score(CloseReport("t", (), ()), key)


@pytest.mark.unit
def test_empty_metrics_are_none_not_errors() -> None:
    m = summarise([])
    assert m["recall_in_scope"] is None and m["precision"] is None


# --- end to end -------------------------------------------------------------
@pytest.fixture(scope="module")
def baseline_scores() -> list:
    return evaluate(investigate, range(5), ("easy", "medium", "hard"))


@pytest.mark.integration
def test_rules_baseline_floor(baseline_scores: list) -> None:
    """Regression floor for the rules baseline on the planter-A data it was built against."""
    m = summarise(baseline_scores)
    assert m["precision"] >= 0.95
    assert m["recall_in_scope"] >= 0.80
    assert m["entry_exact"] >= 0.95
    assert m["false_alarm_rate"] <= 0.05
    for kind in ("duplicate", "wrong_period", "misclassification", "accrual_not_reversed"):
        assert m["recall_in_scope_by_type"][kind] >= 0.95, kind


@pytest.mark.integration
def test_report_renders(baseline_scores: list) -> None:
    md = to_markdown("rules", by_difficulty(baseline_scores), 1.0)
    assert "| Recall (in scope) |" in md and "| transposition |" in md


@pytest.mark.integration
def test_full_scan_finds_at_least_as_much_as_scoped(tmp_path: Path) -> None:
    folder = write(generate(3, "hard"), tmp_path)
    data = load_close(folder)
    scoped, full = investigate(data), investigate(data, scoped=False)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    assert set(f.je_ids for f in scoped.findings) <= set(f.je_ids for f in full.findings)
    assert summarise([score(full, key)])["recall_all"] >= summarise([score(scoped, key)])["recall_all"]


@pytest.mark.unit
def test_evaluate_caches_scores_for_batches(tmp_path: Path) -> None:
    calls: list[int] = []

    def counting(data):  # rules baseline, counting how often it actually runs
        calls.append(1)
        return investigate(data)

    logs: list[str] = []
    first = evaluate(counting, range(1, 3), ("easy",), cache=tmp_path, log=logs.append)
    again = evaluate(counting, range(1, 3), ("easy",), cache=tmp_path, log=logs.append)
    assert len(calls) == 2 and first == again
    assert [d.seed for d in again] == [1, 2] and sorted(p.name for p in tmp_path.iterdir()) == \
        ["easy_seed1.pkl", "easy_seed2.pkl"]
    assert logs[0].startswith("[1/2] easy seed 1: done") and logs[-1] == "[2/2] easy seed 2: cached"


def test_cache_dir_is_separate_per_method_and_model(tmp_path: Path) -> None:
    rules_dir, agent_dir = cache_dir(tmp_path, "rules"), cache_dir(tmp_path, "agent")
    assert rules_dir.parent == agent_dir.parent == tmp_path and rules_dir != agent_dir
    assert rules_dir.name == "rules" and agent_dir.name == f"agent-{NVIDIA_MODEL.replace('/', '_')}"
    assert cache_dir(tmp_path, "agent-claude").name == "agent-claude"
    assert cache_dir(tmp_path, "llm-only").name == f"llm-only-{NVIDIA_MODEL.replace('/', '_')}" != agent_dir.name


def test_cache_dir_separates_generator_b(tmp_path: Path) -> None:
    assert cache_dir(tmp_path, "rules", "B").name == "rules-B" and cache_dir(tmp_path, "rules").name == "rules"


@pytest.mark.integration
def test_evaluate_runs_on_generator_b_and_compare_shows_the_gap() -> None:
    a = by_difficulty(evaluate(investigate, range(0, 1), ("easy",)))
    b = by_difficulty(evaluate(investigate, range(0, 1), ("easy",), generator="B"))
    report = compare(a, b, "rules")
    assert "| Recall (in scope) |" in report and "B - A" in report and "| transposition |" in report
