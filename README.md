# llm-eval-harness

A small LLM evaluation + observability harness. It answers a fixed set of
questions, scores the answers two different ways, and tells you where your
system is weakest — with latency, tokens, and cost tracked next to every
score.

Built to be the honest counterpart to a RAG project: if CodeRAG answers
questions, this harness proves whether those answers are any good.

## Status (Dec 15, 2026)

**LLM-as-judge evaluation over 100 questions is in progress: 71/100
answers graded and checkpointed on Dec 15, 2026.** The remaining grades
and a hand-check of at least 10 judge verdicts complete on Dec 16, 2026
(evening), and the final report will be published in this repo. No
partial judge scores are quoted until the full 100-question run is
complete and hand-checked — a half-finished mean would not be an honest
result.

Already documented below: keyword-match accuracy of 95.0% (19/20) on
the original 20-question set and 89.0% (89/100) on the 100-question
set, both labelled as keyword-match proxies, not correctness.

## What it does

1. Loads a knowledge base (`data/kb.md`, a fictional coffee company) and an
   eval set of 100 questions (`data/eval_set_v2.jsonl`, 5 categories × 20,
   each with a stored ground-truth answer). The original 20-question set
   (`data/eval_set.jsonl`) is still there — it leads the v2 set unchanged,
   so old and new scores stay comparable.
2. Answers each question with a **model**:
   - `local` (default): TF-IDF retrieval over the KB, extractive answers.
     No API key, no downloads beyond `pip install`.
   - `openrouter`: an OpenRouter chat model with the KB as context, for
     comparing a real LLM against the local baseline.
   Answers are requested in a fixed JSON shape (`{"answer", "source"}`) and
   format compliance is scored separately from correctness.
3. Scores each answer **twice**, and reports both numbers separately:
   - **Keyword match** (the baseline): fraction of expected keywords found
     in the answer. Labelled "keyword-match accuracy" everywhere — it is a
     proxy, not the truth.
   - **LLM-as-judge** (with `--judge`): a second LLM grades each answer
     against the stored ground truth — correct / partially correct /
     incorrect, with a reason. Needs `OPENROUTER_API_KEY`. The two numbers
     are never merged into one "accuracy".
4. Aggregates overall + per-category keyword-match accuracy, judge
   accuracy, format compliance, latency, tokens, cost.
5. Writes `results/report.json`, `results/report.md`, and
   `results/traces.jsonl` (one JSON line per question).

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_eval.py               # local model, 20-question set, no API key
python run_eval.py --dataset data/eval_set_v2.jsonl   # 100-question set
```

Compare against a real LLM (needs an OpenRouter key):

```bash
export OPENROUTER_API_KEY=sk-or-...
python run_eval.py --model openrouter
```

Grade with the LLM-as-judge as well as keyword match (works with either
model; the judge costs roughly a few dollars for 100 questions at
gpt-4o-mini prices):

```bash
export OPENROUTER_API_KEY=sk-or-...
python run_eval.py --dataset data/eval_set_v2.jsonl --judge
```

Useful flags: `--dataset`, `--kb`, `--config`, `--output-dir`, `--judge`.

## How to read the report

`results/report.md` has four parts:

- **Headline metrics** — keyword-match accuracy, judge accuracy (or "not
  run"), format compliance, mean keyword score, avg latency, total tokens
  and estimated cost. Keyword-match accuracy and judge accuracy are
  different numbers: the first counts keyword overlap, the second is a
  second model's verdict against the ground truth.
- **Per-category table** — keyword-match, mean score, judge accuracy and
  format compliance per category. A good overall score can hide a bad
  category.
- **Per-question table** — keyword score, judge verdict and format flag
  for every question.
- **Findings** — names the weakest category by keyword match *and* by
  judge, lists the failed questions and which keywords they missed, and
  calls out the slowest question. When the two weakest categories differ,
  read the judge reasons in the traces: that is where keyword match and
  the judge disagree — an answer right in different words, or wrong while
  containing the right keywords.

`results/report.json` has the same numbers in machine-readable form, so you
can compare runs over time. `results/traces.jsonl` has one line per question
with the question, the full answer, both scores, the judge verdict and
reason, latency, tokens, and cost — that is the observability trail.

## Example report (real run, local model, 100-question set)

From the verified run in `results_v2/` — 100 questions, 89 passed:

```markdown
# Eval Report

- **Questions:** 100
- **Passed:** 89 / 100
- **Keyword-match accuracy:** 89.0%
- **Judge accuracy:** not run (use --judge to grade with the LLM judge)
- **Format compliance:** 100.0% (100 / 100 answers in the required JSON shape)
- **Mean keyword score:** 0.86
- **Avg latency:** 0.00s per question
- **Total tokens:** 1004 in / 6240 out
- **Total estimated cost:** 3.8946 USD
- **Pass threshold:** score >= 0.5

## Per-category accuracy

| Category | Questions | Passed | Keyword-match | Mean score | Judge | Format |
|----------|----------:|-------:|--------------:|-----------:|------:|-------:|
| brewing  | 20 | 17 | 85.0% | 0.85 | — | 100.0% |
| company  | 20 | 16 | 80.0% | 0.80 | — | 100.0% |
| policies | 20 | 20 | 100.0% | 1.00 | — | 100.0% |
| pricing  | 20 | 17 | 85.0% | 0.71 | — | 100.0% |
| products | 20 | 19 | 95.0% | 0.93 | — | 100.0% |
```

Compare with the original 20-question run: 19/20 passed, 95.0%
keyword-match accuracy. The bigger set scores *lower* — and that is the
point. One wrong answer moves the 100-question score by 1%, not 5%, and the
new questions (comparisons, multi-fact lookups, simple arithmetic like
"two bags at $18 each") expose real retrieval failures the small set hid:
11 questions scored 0.00, mostly the retriever picking the wrong chunk.
Pricing has the lowest mean keyword score (0.71) — the arithmetic
questions return the base price but cannot compute the total, which is
exactly the kind of gap an LLM-as-judge grade would confirm — that run
is now in progress (see Status above).

Note the honest details: the "cost" for the local model is what the same
traffic *would* cost at API prices (the local model itself is free), and
token counts are estimated as `characters / 4`. See `STUDY.md` for why those
caveats matter and what a good eval set looks like.

## Tests

```bash
pytest
```

28 tests: the original 8 (scoring, per-category aggregation, cost math,
token estimation, empty-dataset handling, full end-to-end run) plus 20 for
the upgrade — v2 dataset shape (100 questions, 20 per category, ground
truth on every question, original 20 unchanged), structured-output parsing
(valid / fenced / malformed / missing field), local structured answers with
a real KB source, judge verdict mapping (correct 1.0 / partial 0.5 /
incorrect 0.0, unknown verdict counts as incorrect), separate keyword and
judge aggregation, full v2 runs with and without a fake judge, a failing
judge that must not kill the run, and the missing-API-key guard.

## Project structure

```text
llm-eval-harness/
├── run_eval.py            # the harness: load, answer, score, judge, report
├── config.yaml            # pass threshold, prices, OpenRouter + judge settings
├── requirements.txt       # scikit-learn, pyyaml, pytest
├── data/
│   ├── kb.md              # fictional knowledge base (Blue Peak Coffee)
│   ├── eval_set.jsonl     # original 20 questions, 5 categories
│   └── eval_set_v2.jsonl  # 100 questions, 5 categories × 20, ground truths
├── tests/
│   ├── test_harness.py    # 8 original pytest tests
│   └── test_upgrade.py    # 20 upgrade pytest tests (dataset, structured
│   │                      # outputs, judge, end-to-end runs)
├── results/               # generated by each run (gitignored)
│   ├── report.json
│   ├── report.md
│   └── traces.jsonl
├── results_v2/            # verified 100-question local run
├── README.md
└── STUDY.md               # picture-first explainer + interview questions
```

## Extending it

- Finish the judge run: 71/100 graded and checkpointed (Dec 15, 2026);
  remaining grades plus a hand-check of at least 10 verdicts complete
  Dec 16, 2026, then the final report lands in this repo. A judge you
  never verify is just a second opinion you cannot defend.
- Add a third model: point the harness at a RAG system's `/api/ask/`
  endpoint and compare it against local + OpenRouter on the same questions.
- Add retrieval metrics (was the right KB chunk retrieved?) next to answer
  metrics, and raise `top_k` from 1 to 2–3 to see whether the 11 zero-score
  questions were retrieval failures or scoring failures.
