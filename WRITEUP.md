# flux-agent: write-up

A month-end flux analysis agent for an Indian SME close, built against a synthetic general ledger where every
planted error is known, so each claim below is a measured number rather than a demo impression.

## The problem

At month end a controller compares this month's trial balance with last month's, flags the accounts that moved
"too much" (here: at least ₹50,000 **and** at least 10%), and explains each one: real business change,
booking error, or knock-on from activity elsewhere. Booking errors need a correcting journal entry. The
deliverable is a workbook and a short memo for the CFO.

Two things make this a poor fit for a plain LLM: every number in the output has to be right to the rupee, and
the evidence sits in thousands of GL lines. So the design rule is **code computes every number; a model may
explain numbers, never produce them.**

## What was built

| Stage | What it does | Where |
|---|---|---|
| Test bed | Synthetic Oct + Nov close (~1,400 GL lines/month, 60 accounts), real business changes, five planted error types, answer key. A second, separately written error planter (B) is held out. | `datagen/` |
| Flux screen + bridge | Flags accounts, splits each change by counterparty/source; drivers always add back exactly. | `core/` |
| Detectors + rules baseline | Duplicates, wrong period, misclassification, unreversed accruals, digit transpositions; each finding carries a balanced correcting entry. | `detectors/`, `baselines/` |
| Agent | One model run per flagged account with five read-only tools. It submits a label and *which journal is wrong and how*; code builds the entry. | `agent/` |
| Entry validation + pro-forma TB | Code checks each entry (balances, real accounts, real journal, amount taken from that journal, no double correction) and posts the valid ones. | `corrections/` |
| CFO memo | Code builds a fact sheet and renders every table; the model writes only prose; a grounding check rejects any number not in the fact sheet. | `memo/` |
| Deliverables | `flux-agent` CLI, Excel workbook (Summary, Flux, Drivers, Proposed JEs, Pro-forma TB), reviewer UI where the controller accepts or rejects each entry. | `cli.py`, `output/`, `review/` |

## Results

**Rules baseline**, 30 seeds × 3 difficulties per generator, flux-scoped:

| Metric | Generator A (detectors tuned on it) | Generator B (held out) |
|---|---:|---:|
| Recall, errors in flagged accounts | 87.2% | 84.5% |
| Precision | 100.0% | 98.2% |
| Correct error type / exact fix | 100.0% | 88.4% |
| Proposed entries that pass validation | 100.0% | 100.0% |
| Misstatement removed | 79.8% | 24.7% |
| Account label exact | 88.1% | 83.5% |

The A-vs-B gap is the honest number. Recall barely drops, but on B the rules often find the right journal with
the wrong story (type and fix accuracy fall 12 points), so far less of the misstatement is actually removed.
Validation still passes 100%, which says the validator checks *well-formed*, not *right*.

**Agent vs rules on both generators** (NVIDIA-hosted Nemotron). The same 5 seeds per generator: easy 0–1,
medium 0–1 and hard 0. Generator A has 31 in-scope errors and B has 33:

| Metric | Rules A | Agent A | Rules B | Agent B |
|---|---:|---:|---:|---:|
| Recall in scope | 87.1% | 83.9% | 81.8% | 81.8% |
| Precision | 100% | 100% | 100% | 100% |
| Correct error type / exact fix | 100% | 100% | 81.5% | **100%** |
| Account label exact | 89.9% | 84.9% | 82.4% | **89.6%** |
| Misstatement removed | 90.8% | (not recorded) | 65.0% | 64.6% |
| False alarms on non-error accounts | 0.0% | 1.2% | 0.0% | 0.0% |

**On the data the detectors were tuned on (A), the agent trails the rules.** It missed a duplicate and
labelled fewer accounts correctly. **On held-out data (B), it holds up where the rules break.** The recall is
the same: both find the same 27 errors. But the agent named the right error and built the exact fix for
every one, while the rules got 5 of the 27 wrong. The agent also labelled 7 points more accounts correctly,
with no false alarms.

That is the case for the agent: the rules are brittle when the errors look different from the ones they were
written for, and the agent is not. It does not help with what neither method finds. Misstatement removed is
weighted by rupees and dominated by the errors both methods miss (every transposition, plus one duplicate).
So it stays at about 65% for both, and the rules' mistyped fixes still moved roughly the right amounts.

Milestone 4's bar ("beats rules on precision without losing recall") is not met as written. Precision is
100% for both, leaving no room to win there. The agent's advantage shows up in type, fix and label accuracy,
and only on held-out data. This is a small sample: 5 datasets per generator, and the B differences rest on 5
mistyped findings and a handful of labels. Each run took 11–37 minutes per dataset under the provider's rate
limits.

**LLM-only baseline** (same model, whole close in one prompt, no tools; code still builds the entries). It was
scored on 8 of the planned 10 datasets: all 5 on A, but only easy 0, easy 1 and medium 0 on B, because the run
was stopped after repeated API connection failures. The B columns below use those same 3 datasets for every
method, so they differ from the 5-dataset table above. In-scope errors: 31 on A, 16 on B.

| Metric | Rules A | LLM-only A | Agent A | Rules B (3) | LLM-only B (3) | Agent B (3) |
|---|---:|---:|---:|---:|---:|---:|
| Recall in scope | 87.1% | 80.7% | 83.9% | 81.2% | **50.0%** | 81.2% |
| Precision | 100% | 100% | 100% | 100% | 100% | 100% |
| Correct error type / exact fix | 100% | 100% | 100% | 76.9% | 100% | 100% |
| Error account vs not | 99.2% | 96.6% | 98.3% | 96.0% | 86.8% | 96.0% |
| Account label exact | 89.9% | 65.5% | 84.9% | 82.9% | 61.8% | 89.5% |
| Misstatement removed | 90.8% | 88.3% | (not recorded) | 61.0% | 40.9% | 61.2% |
| Model calls | 0 | 9 | 807 | 0 | 7 | 521 |

- **What it reports is right.** It made no false findings, and every error it found had the right type and exact
  fix, on B as well as A. Of the 3 errors the rules mistyped on these B datasets, it
  got 2 fully right and missed the third.
- **What it lacks is coverage.** On A it found 25 errors to the agent's 26, which is no real difference. On B it
  found 8 of 16 where the rules and the agent found 13. Four of those five extra misses are in one dataset
  (medium 0: 1 of 6 found); on the two easy ones it found 7 of 10 to their 8.
- **That one dataset is unexplained.** It used all 3 submission attempts, and only the last attempt's valid parts
  are kept. The saved scores do not include the report notes, so a model miss cannot be told apart from an
  error it named but submitted in a form the code rejected.
- **The label gap is not a fair test.** Most label misses (37 of 41 on A, 17 of 29 on B) are knock-on accounts
  called business change. The agent's prompt lists which accounts are knock-on (bank, GST, inventory...) and the
  LLM-only prompt does not. Part of the gap may be the prompt, not the missing tools.
- **It is far cheaper:** on A, 0.86M input tokens against the agent's 3.7M, and 4–9 minutes per dataset.

The B result leans towards the agent's tools helping it find more, but with 3 datasets, one of them unexplained,
it does not establish that.

**Memo**, 6 datasets: every memo that leaves the pipeline is 100% numerically grounded (first drafts 95.8–99.4%;
the rest fixed by redraft). LLM-judge score 4.62/5 when fed a perfect investigation, 3.33/5 when fed the rules
baseline's, because the memo faithfully repeats the investigator's mislabels.

## Using it

```
pip install -e .[ui]
python -m datagen.generate --seed 42 --difficulty medium --out data
flux-agent run data/seed42_medium            # rules, offline: out/seed42_medium/{report.json, flux_workbook.xlsx, memo.md}
flux-agent review data/seed42_medium         # accept / reject entries, then export
flux-agent run data/seed42_medium            # re-run: rejected entries stay out of the workbook and memo
```

Real files work the same way: `flux-agent run --prev tb_oct.csv --curr tb_nov.csv --gl gl.csv --vendors
vendors.csv --name nov`. `--method agent` lets the model investigate and `--memo` lets it write the prose
(both need `NVIDIA_API_KEY` or, with `--provider anthropic`, `ANTHROPIC_API_KEY`). `--report` re-exports a
saved run with no model calls.

## Limitations

- **Synthetic data only.** One company shape, one pair of months, error planters written by the same person
  who wrote the detectors (generator B narrows this gap but does not close it).
- **Flux only catches what moves.** About a quarter of planted errors sit in accounts below the thresholds and
  are out of scope by design.
- **Digit transpositions are 0% found** by every method: on vendors whose bills always vary, nothing in the GL
  shows the true amount.
- **The LLM-only comparison is incomplete:** B medium 1 and hard 0 were not scored, and its prompt defines
  knock-on accounts less fully than the agent's, so its label scores are not like for like.
- **The agent sample is five datasets per generator**; differences of a few points are within noise.
- **The reviewer UI is local and single-user**: decisions are a JSON file, with no sign-off trail or auth.

## What I would do next

1. Score the agent on more generator-B seeds, to confirm the type and label gains outside this 5-dataset
   sample.
2. Give the LLM-only prompt the agent's label definitions, save report notes with each score, and re-score it on
   all 10 datasets.
3. Run a faster or cached model so 30-seed agent runs are practical.
4. Feed reviewer decisions back as labelled data for the detectors and the agent prompt.
