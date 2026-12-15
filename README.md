# flux-agent

Month-end flux analysis agent. Results, limitations and design: [WRITEUP.md](WRITEUP.md).

- **M1 (done):** synthetic close dataset with planted errors and an answer key.
- **M2 (done):** input loader with validation, flux screen, variance bridge and evidence pack.
- **M3 (done):** five rule-based detectors, a rules-only baseline and the scoring harness.
- **M4 (done):** investigation agent. It trails the rules on generator A, but on held-out B it gets every
  error type and fix right (rules: 81.5%) and more labels right (89.6% vs 82.4%), at equal recall.
- **M5 (done):** code validates every correcting entry and posts the valid ones to a pro-forma TB.
- **M6 (done):** CFO memo, 100% numerically grounded, with an LLM judge.
- **M7 (done):** held-out error generator B and the A-vs-B report.
- **M8 (done):** `flux-agent` CLI, Excel workbook and reviewer UI.

## Quick start

```
pip install -e .[ui]                                  # or run `python cli.py ...` without installing
python -m datagen.generate --seed 42 --difficulty medium --out data
flux-agent run data/seed42_medium                     # rules, offline
flux-agent review data/seed42_medium                  # accept / reject entries in the browser, then export
```

`run` writes `out/<name>/report.json`, `flux_workbook.xlsx` and `memo.md`. Other inputs and options:

```
flux-agent run --prev tb_oct.csv --curr tb_nov.csv --gl gl.csv --vendors vendors.csv --name nov
flux-agent run data/seed42_medium --method agent --memo     # model investigates and writes the memo prose
flux-agent run data/seed42_medium --report out/seed42_medium/report.json   # re-export, no model calls
flux-agent run data/seed42_medium --pct 0.05 --abs 25000    # other flag thresholds
```

- **Workbook:** Summary | Flux (every account, flagged first, change before and after corrections) | Drivers
  (bridge per flagged account) | Proposed JEs (one row per entry line: validity, problems, review status,
  posted, evidence) | Pro-forma TB (books, adjustments, pro-forma, with a zero-check total row). Cells hold
  numbers code computed, not Excel formulas.
- **Review:** decisions are saved to `out/<name>/decisions.json`, keyed by the journal the entry corrects. An
  entry is posted when code found it valid and the reviewer has not rejected it; an invalid entry can never
  be accepted. `run` reads the same file, so rejected entries stay out of the workbook, pro-forma TB and memo.
- **Partial runs:** a report that skipped some flagged accounts (agent `--accounts`) gets the rules label for
  them, with a note in the report and on the Summary sheet.
- Without `--memo`, the memo has every table but no prose.

## Run the agent

```
$env:ANTHROPIC_API_KEY = "..."                                        # PowerShell
python -m agent.investigate data/seed42_medium --accounts 6100,6500   # a couple of accounts first
python -m evaluation.run --method agent --seeds 2                     # scored, small
python -m evaluation.run --method agent-sonnet --seeds 2              # cheaper model
```

**How it works:**
- **One run per flagged account, in parallel.** Each run starts from the account's bridge and has five read-only tools: account bridge, transactions, journal, vendor history and rule signals. The rule signals are framed as leads to check, not facts. Tools and the system prompt are prompt-cached across accounts.
- **Structured submission.** The model ends with `submit_account_review`: a label, a summary, drivers with journal ids, and errors given as *type + journal* (plus a target account or true amount where needed). It never gives amounts.
- **Code builds every correcting entry** using the same `detectors/fixes.py` builders as the rules. A submission that doesn't fit (unknown journal, a current-month journal named as last month's accrual, a reclass with no target) goes back to the model with the reasons, so it can resubmit.
- **Fallback:** if an account gets no accepted submission within 10 turns, the rules label is used and the report records a note.
- **Usage:** token counts are recorded per run and summed in the evaluation report.

**Offline tests** (`tests/test_agent.py`) cover the tools, submission checks, retry and nudge paths, the turn limit and fallback, and merging. One test runs an "oracle" fake model that submits the answer key through the real loop: it must score 100% on detection, exact fixes and labels on easy, medium and hard datasets.

## Score a method

```
python -m evaluation.run --method rules --seeds 30            # flux-scoped (the product)
python -m evaluation.run --method rules-fullscan --seeds 30   # every journal, for comparison
python -m evaluation.run --method llm-only --seeds 2          # whole close in one prompt, no tools (needs NVIDIA_API_KEY)
```

Generates the datasets, runs the method on them through `core.loader` (exactly the agent's inputs), scores against the answer keys, and writes `evaluation/results/<method>.md` and `.json`. Any method that returns a `core.findings.CloseReport` can be scored this way; the LLM agent in M4 plugs in here.

**Rules baseline, 90 datasets (30 seeds × 3 levels), scoped to flagged accounts:**

| Metric | easy | medium | hard | all |
|---|---|---|---|---|
| Recall, errors in flagged accounts | 87.6% | 92.6% | 83.6% | 87.2% |
| Recall, all planted errors | 80.0% | 77.6% | 69.4% | 74.2% |
| Precision | 100% | 100% | 100% | 100% |
| Correcting entry exact | 100% | 100% | 100% | 100% |
| Account label exact | 87.2% | 88.4% | 88.6% | 88.1% |
| False alarms on non-error accounts | 0% | 0% | 0% | 0% |

Every miss inside a flagged account is a digit transposition (0% caught). 92 of the 120 planted ones are on inventory suppliers whose bills always vary, so nothing in the GL shows the true amount. Loosening the rule to a single past match caught 2.7% and added 19 false findings, so the strict rule stays. Label misses are cases rules cannot separate: knock-on vs a real balance-sheet change, and noise vs a business change.

**Read these numbers with care:** the detectors were written knowing how planter A plants errors, so near-perfect scores on its other error types are expected. The real test is the held-out planter B (M7).

- **Detectors** (`detectors/`): duplicates (same normalised invoice number, or same vendor, same amount ≥ ₹10K within 10 days), wrong period (narration names a later month, or a once-a-month vendor billed twice for the same amount), misclassification (posted away from the vendor's default GL account), unreversed accruals (last month's accrual with no matching reversal), digit transpositions (a swap equals an amount the vendor has billed at least twice). Each finding carries the journal, evidence text, a confidence and a balanced correcting entry.
- **Scoring** (`evaluation/`): a finding matches a planted error when they share a journal id. Reported: recall (in scope and overall), precision, type accuracy, exact-fix rate, account-label accuracy, false-alarm rate and per-type recall.

## Run the flux screen

```
python -m core.evidence data/seed42_medium            # defaults: 10% and ₹50,000
python -m core.evidence data/seed42_medium --pct 0.05 --abs 25000 --top 8
```

Writes `out/seed42_medium/flux_table.csv` (all accounts) and `evidence.json` (flagged accounts, each with a bridge), and prints a summary.

- **Flag rule:** |Δ| ≥ abs AND (|Δ| ≥ pct × |prev| OR prev = 0). P&L accounts compare month activity; balance-sheet accounts compare closing balances. Each flag carries a reason: increase, decrease, new balance, balance cleared or sign flip.
- **Bridge:** splits Δ by counterparty. Lines with no counterparty are grouped by source (`(journal)`, `(payroll)`, `(bank)`), and employee claims are pooled. Each driver shows prev/curr amounts, document counts (1→2 is the wrong-period signal), a kind (new, absent, changed, unchanged; `movement` for BS) and its journal IDs. The top N drivers are kept, the rest roll into "other", and drivers always add back to Δ exactly.
- **Loader:** checks columns, whole-rupee amounts, one-sided lines, posting dates in period, balanced journals, TB arithmetic, GL-to-TB tie-out and opening = prior closing. It reports all problems at once.

## Generate data

```
python -m datagen.generate --seed 42 --difficulty medium --out data
python -m pytest -q
```

Produces `data/seed42_medium/`:

| File | For | Contents |
|---|---|---|
| `gl.csv` | agent | GL lines for Oct + Nov 2026 (`je_id, line_id, posting_date, period, source, account_code, account_name, debit, credit, counterparty, doc_no, doc_date, narration`) |
| `tb_prev.csv`, `tb_curr.csv` | agent | Trial balance at 31-Oct and 30-Nov: opening, period Dr/Cr, closing (debit +, credit −; P&L closing is YTD from 1-Apr) |
| `vendors.csv` | agent | Vendor master with default GL account, GST/TDS rates, terms |
| `_answers/answer_key.json` | **eval only** | Planted errors (JE ids, correcting entry, in-scope flag), real business changes, every flagged account with its expected label |
| `_answers/tb_curr_corrected.csv` | **eval only** | Nov TB after posting every correcting entry |

Never give `_answers/` to the agent.

## What is in a dataset

- **Company:** Indian services + trading SME, about 60 accounts, 26 vendors, 30 customers (names vary by seed). The FY is simulated from 1-Apr so opening balances, accrual reversals, payments and GST/TDS all tie out. About 1,400 GL lines per month.
- **Real November changes (B01–B09):** 6 new hires, Diwali sales +25%, a new customer, a new health policy (prepaid), a SaaS seat expansion, a one-off arbitration fee, Diwali gifting, laptops for the new hires, and the Diwali bonus payout.
- **Planted errors (November only):**

| | easy | medium | hard |
|---|---|---|---|
| Duplicate invoice | ads | + travel (small) | + inventory supplier |
| Wrong period (Dec bill in Nov) | rent | | + SaaS (same account as a real price rise) |
| Misclassification | laptops expensed | + freight outward → inward | + ads → travel (can offset the ads duplicate) |
| Accrual not reversed | consulting | | |
| Digit transposition | 1 | 1 | 2 |
| Narrations | descriptive | terse | mostly vendor name only |

- **Expected label per flagged account:** `booking_error`, `business_change`, `mixed`, `knock_on` (control/working-capital accounts that move because of other activity) or `normal_volatility` (noise; easy mode flags Travel this way in about half of seeds, a built-in false-alarm test).

## Guarantees (tested)

- Every JE balances; GL rolls exactly to both TBs; TB(Oct) closing = TB(Nov) opening.
- The same seed gives an identical dataset; errors use their own RNG stream, so October is identical to the error-free world.
- Posting every correcting entry restores the error-free November P&L exactly.
- No ground truth leaks into the agent's files (no tags or keys, no giveaway words in narrations).

## Layout

```
datagen/  coa, profiles, ledger (JE model + calendar), entries, sales, purchases, payroll,
          month_end, business_changes, clean (assembles baseline), errors_a (planter A),
          answer_key, integrity, generate (CLI)
core/     loader (validated inputs), tb, flux (screen), bridge (variance drivers),
          formatting (₹ lakh/crore), evidence (pack + CLI), findings (output model)
detectors/  index (journal view), fixes (correcting-entry builders), duplicates, wrong_period, misclassification, accruals, transposition
baselines/  rules (rules-only investigator), llm_only + llm_only_prompt (whole close in one prompt, no tools)
agent/      tools, submission, prompts, loop, investigate (CLI)
evaluation/ score, metrics, run (CLI)
corrections/ validate (entry checks), proforma (pro-forma TB, before/after flux)
memo/     facts (fact sheet), assemble (tables), grounding (number check), write (model prose)
output/   close_view (everything shown, computed once), workbook (Excel)
review/   decisions (accept/reject, JSON), app (Streamlit reviewer)
cli.py    flux-agent run | review
tests/    test_datagen.py (M1), test_flux.py (M2), test_detectors.py + test_evaluation.py (M3), test_agent.py (M4),
          test_corrections.py (M5), test_memo*.py (M6), test_datagen_b.py (M7), test_polish.py (M8),
          test_llm_only.py (LLM-only baseline)

Agent-side code (`core/`, `detectors/`, `baselines/`, `agent/`, `corrections/`, `memo/`, `output/`, `review/`) never imports `datagen` or `evaluation`;
a test enforces this.
```
