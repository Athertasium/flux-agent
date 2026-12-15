"""Score an investigation method over many generated datasets.

Usage:  python -m evaluation.run --method rules --seeds 30 [--difficulties easy,medium,hard]
In batches: add --cache DIR (e.g. evaluation/results/cache; each method gets its own subfolder) and run
one difficulty (or --start/--seeds range) at a time; a final run over everything with the same --cache
reuses the saved scores and writes the combined table.

Each dataset is written to disk and read back through core.loader, so the method sees
exactly what a real run would. Writes evaluation/results/<method>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import pickle
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from agent import investigate as agent
from agent.loop import AnthropicClient
from agent.nvidia_client import NVIDIA_MODEL
from baselines import llm_only, rules
from core.findings import CloseReport
from core.loader import CloseData, load_close
from corrections.validate import check_report
from datagen.generate import generate, write
from detectors.index import build_index
from evaluation.metrics import by_difficulty
from evaluation.score import DatasetScore, score

Method = Callable[[CloseData], CloseReport]
AGENT_WORKERS = 2  # accounts investigated in parallel; more trips the NVIDIA rate limits


def methods(workers: int = AGENT_WORKERS) -> dict[str, Method]:
    return {
        "rules": rules.investigate,
        "rules-fullscan": lambda data: rules.investigate(data, scoped=False),
        "agent": lambda data: agent.investigate(data, workers=workers),  # NVIDIA, model from NVIDIA_MODEL
        "llm-only": llm_only.investigate,  # whole close in one prompt, no tools; NVIDIA_MODEL
        "agent-claude": lambda data: agent.investigate(data, client=AnthropicClient(), model="claude-opus-5-5",
                                                       workers=workers),
        "agent-sonnet": lambda data: agent.investigate(data, client=AnthropicClient(), model="claude-sonnet-5-5",
                                                       workers=workers),
    }


METHODS = methods()


def cache_dir(base: Path, method: str, generator: str = "A") -> Path:
    """Each method gets its own cache folder, so one method never reuses another's scores. The NVIDIA agent and
    LLM-only folders also name the model, so changing NVIDIA_MODEL starts a fresh cache; generator B gets "-B"."""
    name = f"{method}-{NVIDIA_MODEL.replace('/', '_')}" if method in ("agent", "llm-only") else method
    return base / (name if generator == "A" else f"{name}-{generator}")


def _score_one(method: Method, seed: int, difficulty: str, tmp: Path, generator: str = "A") -> DatasetScore:
    folder = write(generate(seed, difficulty, generator), tmp)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    data = load_close(folder)
    report = method(data)
    invalid = sum(not c.ok for c in check_report(build_index(data), report))
    return score(report, key, entries_invalid=invalid)


def evaluate(method: Method, seeds: range, difficulties: tuple[str, ...], cache: Path | None = None,
             log: Callable[[str], None] = lambda _: None, generator: str = "A") -> list[DatasetScore]:
    """Score every (difficulty, seed). With cache, each score is saved as it finishes and reused on later
    runs, so a long run can be split into batches or resumed after a stop."""
    scores, jobs = [], [(d, s) for d in difficulties for s in seeds]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (d, s) in enumerate(jobs, 1):
            hit = cache / f"{d}_seed{s}.pkl" if cache else None
            if hit and hit.exists():
                scores.append(pickle.loads(hit.read_bytes()))
                log(f"[{i}/{len(jobs)}] {d} seed {s}: cached")
                continue
            started = time.perf_counter()
            scores.append(_score_one(method, s, d, Path(tmp), generator))
            if hit:
                hit.parent.mkdir(parents=True, exist_ok=True)
                hit.write_bytes(pickle.dumps(scores[-1]))
            log(f"[{i}/{len(jobs)}] {d} seed {s}: done in {time.perf_counter() - started:.0f}s")
    return scores


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:.1%}" if isinstance(v, float) else str(v)


HEADLINE = (("errors_in_scope", "In-scope errors"), ("recall_in_scope", "Recall (in scope)"),
            ("recall_all", "Recall (all)"), ("precision", "Precision"), ("false_findings", "False findings"),
            ("type_accuracy", "Type correct"), ("entry_exact", "Fix exact"), ("entries_valid", "Fixes valid"),
            ("misstatement_removed", "Misstatement removed"),
            ("label_accuracy", "Account label"), ("error_vs_not_accuracy", "Error vs not"),
            ("false_alarm_rate", "False alarms"), ("missed_error_account_rate", "Missed error accts"))


def to_markdown(method: str, results: dict[str, dict[str, Any]], seconds: float) -> str:
    cols = list(results)
    lines = [f"# {method}: {results['all']['datasets']} datasets ({seconds:.0f}s)", "",
             "| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {label} | " + " | ".join(_fmt(results[c][k]) for c in cols) + " |" for k, label in HEADLINE]
    lines += ["", "**Recall in scope, by error type**", "", "| Type | " + " | ".join(cols) + " |",
              "|---|" + "---|" * len(cols)]
    for t in results["all"]["recall_in_scope_by_type"]:
        lines.append(f"| {t} | " + " | ".join(_fmt(results[c]["recall_in_scope_by_type"][t]) for c in cols) + " |")
    usage = results["all"].get("usage") or {}
    if usage:
        lines += ["", "**Model usage (all datasets):** " + ", ".join(f"{k} {v:,}" for k, v in usage.items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an investigation method against answer keys.")
    parser.add_argument("--method", choices=sorted(METHODS), default="rules")
    parser.add_argument("--seeds", type=int, default=30, help="number of seeds per difficulty")
    parser.add_argument("--workers", type=int, default=AGENT_WORKERS, help="parallel accounts for agent methods")
    parser.add_argument("--start", type=int, default=0, help="first seed (for running seeds in batches)")
    parser.add_argument("--difficulties", default="easy,medium,hard")
    parser.add_argument("--generator", choices=("A", "B"), default="A", help="B is the held-out test set")
    parser.add_argument("--out", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--cache", type=Path, default=None,
                        help="folder for per-dataset scores, kept in a subfolder per method (and model): "
                             "finished datasets are skipped on the next run.")
    args = parser.parse_args()
    started = time.perf_counter()
    cache = cache_dir(args.cache, args.method, args.generator) if args.cache else None
    scores = evaluate(methods(args.workers)[args.method], range(args.start, args.start + args.seeds),
                      tuple(args.difficulties.split(",")), cache, log=lambda m: print(m, flush=True),
                      generator=args.generator)
    results = by_difficulty(scores)
    label = args.method if args.generator == "A" else f"{args.method} (generator {args.generator})"
    report = to_markdown(label, results, time.perf_counter() - started)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.method}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.out / f"{args.method}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
