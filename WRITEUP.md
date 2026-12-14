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
- **The LLM-only baseline** (whole GL in context, no tools) from the plan was not built.
- **The agent sample is five datasets per generator**; differences of a few points are within noise.
- **The reviewer UI is local and single-user**: decisions are a JSON file, with no sign-off trail or auth.

## What I would do next

1. Score the agent on more generator-B seeds, to confirm the type and label gains outside this 5-dataset
   sample.
2. Build the LLM-only baseline to complete the three-way comparison.
3. Run a faster or cached model so 30-seed agent runs are practical.
4. Feed reviewer decisions back as labelled data for the detectors and the agent prompt.
