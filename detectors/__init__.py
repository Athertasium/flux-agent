"""Rule-based error detectors. Each returns Findings with a proposed correcting entry."""
from __future__ import annotations

from core.findings import Finding
from detectors.accruals import detect_unreversed_accruals
from detectors.duplicates import detect_duplicates
from detectors.index import Index
from detectors.misclassification import detect_misclassification
from detectors.transposition import detect_transpositions
from detectors.wrong_period import detect_wrong_period

# When two detectors flag the same journal, the earlier one in this order wins.
PRECEDENCE = ("duplicate", "wrong_period", "accrual_not_reversed", "misclassification", "transposition")


def run_all(ix: Index) -> list[Finding]:
    found = detect_duplicates(ix) + detect_wrong_period(ix) + detect_unreversed_accruals(ix) \
        + detect_misclassification(ix)
    claimed = {je for f in found for je in f.je_ids}
    found += detect_transpositions(ix, skip=claimed)
    best: dict[tuple[str, ...], Finding] = {}
    for f in sorted(found, key=lambda f: (PRECEDENCE.index(f.type), -f.confidence)):
        best.setdefault(f.je_ids, f)
    return sorted(best.values(), key=lambda f: (f.je_ids, f.type))
