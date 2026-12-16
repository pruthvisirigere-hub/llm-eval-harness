# STUDY.md — Understanding the LLM Eval Harness

Read this before the code. The whole point of this project is the ideas below;
the code is just those ideas written in Python.

## The picture first

You built a question-answering system (CodeRAG). Someone asks a question, the
system answers. Now the obvious next question: **how do you know whether the
answers are any good?**

You cannot answer that by reading five answers and saying "looks fine". That is
vibes, not engineering. An **eval harness** is the tool that replaces vibes
with numbers:

1. You write a fixed set of questions where you already know the right answer
   (the **eval set** — here, `data/eval_set.jsonl`).
2. You run your system on every question and record what it said.
3. You score each answer automatically against what you expected.
4. You aggregate: overall accuracy, accuracy **per category**, latency, tokens,
   cost.
5. You read the report, find the weakest category, and fix that first.

That loop — measure, find the weak spot, fix, measure again — is the entire
job. Everything else in this repo is plumbing for that loop.

## What "evals" actually are

An eval is a test for an AI system, the same way unit tests are tests for
normal code. The difference: normal code is deterministic (same input, same
output), so a test can say "output must equal exactly this". LLM output is
not deterministic, so evals usually check something looser, like "does the
answer contain the key facts?".

This harness scores with **keyword match**: each question lists the facts the
answer must contain (for example `["Summit Blend", "$18"]`), and the score is
the fraction of those keywords that actually appear in the answer. It is
simple, explainable, and honest about what it measures. It is not perfect —
see "Why accuracy alone lies" below.

Two terms you will hear in interviews:

- **Golden dataset / eval set**: the questions + expected answers. Ours has 20
  questions about a fictional coffee company, in 5 categories.
- **Regression**: re-running the same eval set after every change, to prove you
  did not break what used to work. The harness writes
  `results/report.json` every run, so you can compare runs over time.

## Why accuracy alone lies

One number — "92% accurate" — hides almost everything that matters:

1. **It hides where you fail.** 92% overall can mean 100% on easy questions
   and 40% on pricing questions. If pricing is what your users ask about most,
   your system is bad where it counts. That is why this harness reports
   **per-category accuracy** and names the **worst category** in the report.
   Always fix the worst category first.
2. **It hides how you measured.** A 100% score on 3 toy questions (like the
   old CodeRAG README claimed) means nothing. Accuracy is only as credible as
   the eval set behind it. A good eval set is bigger, covers every category,
   and includes hard questions — not just the ones you know you pass.
3. **It hides the cost of being right.** A model can be 95% accurate and
   unusable because it takes 20 seconds per question or costs $2 per answer.
   That is why the harness records **latency, tokens, and cost** next to every
   score. A real eval answer is always three numbers: quality, speed, cost.
4. **Keyword match can be gamed.** An answer can contain all the keywords and
   still be wrong ("Summit Blend costs $18" vs "Summit Blend does NOT cost
   $18" — both contain the keywords). Keyword scoring is a starting point, not
   the truth. Better scorers exist: an LLM judging the answer, or human
   review of a sample. Know the limit and say it out loud — interviewers
   respect that more than pretending the metric is perfect.

## What latency / cost tracing means

Every question in `results/traces.jsonl` has one line with the question, the
answer, the score, the latency in seconds, the token counts, and the cost.
That file is the **observability** part of this project.

- **Latency** is wall-clock time per question. For the local TF-IDF model it
  is milliseconds; for an API model it is seconds. In production you care
  about the average *and* the slowest question (the report calls it out),
  because users remember the slow one.
- **Tokens** are the rough unit API providers bill by. The harness estimates
  tokens as `characters / 4` — a standard rough rule. It is an estimate, not a
  bill; the real count comes from the provider.
- **Cost** is `tokens × price per 1k tokens` from `config.yaml`. For the local
  model the cost is hypothetical — the local model is free, so the report
  shows what the same traffic *would* cost at API prices. That is the number
  you use when deciding "is it worth calling the expensive model for this
  question, or is the cheap one good enough?". That trade-off — quality vs
  cost vs speed — is the real engineering decision behind every LLM product.

## What a good vs bad eval set looks like

Bad eval set:

- 3 questions, all easy, all from one category.
- Expected answers written after seeing the system's output (so they match by
  construction).
- No hard questions, no questions the system should refuse or say "I don't
  know" to.

Good eval set:

- Enough questions per category to make a percentage meaningful (at least 4–5
  per category; ours has 20 per category across 5 categories).
- Questions written from the knowledge base, not from the system's answers.
- A mix of easy lookups ("how much is X?") and questions that need the
  retriever to pick the right chunk.
- Edge cases: a question whose answer is not in the KB at all (the system
  should say it does not know, not invent an answer).

If you extend this project, the single highest-value change used to be
growing the eval set from 20 to 50+ questions and adding a few unanswerable
ones. That upgrade is now done — see "The upgrade" below. The next one is
running the judge for real and verifying it by hand.

## The upgrade: 100 questions, structured outputs, LLM-as-judge

### The picture first

Before this upgrade, the harness tested the model on 20 questions and scored
it by keyword matching — did the answer contain the right words? That gave
95% keyword-match accuracy, which sounded good. But 20 questions is too
small to trust: one wrong answer moves the score by 5%. And keyword matching
cannot tell a right answer worded differently from a wrong answer that
happens to contain the right word.

After the upgrade, the harness tests 100 questions, asks the model to answer
in a fixed JSON shape, and grades every answer twice: once by keyword match
(the old baseline, kept for comparison) and once by a second LLM — the
judge — that reads the answer against the stored ground truth and says
correct, partially correct, or incorrect, with a reason. The bigger set
scores *lower* — 89% keyword-match instead of 95% — and that is the point:
the new questions (comparisons, multi-fact lookups, simple arithmetic like
"two bags at $18 each") exposed 11 real retrieval failures the small set
hid. A lower, honest number beats a higher, meaningless one.

### Phase 1 — Bigger dataset (20 → 100 questions)

- **What changed:** `data/eval_set_v2.jsonl` — 100 questions, 5 categories
  × 20, pricing well covered because it was the weakest category. Every
  question now stores a **ground-truth answer** next to its keywords, and
  the original 20 lead the file unchanged so old and new scores stay
  comparable. One wrong answer now moves the score by 1%, not 5%.
- **What it teaches:** an accuracy number is only as credible as the eval
  set behind it. A good set is big enough per category for a percentage to
  mean something, covers every category, and includes hard questions — not
  just the ones you know you pass.

### Phase 2 — Structured outputs

- **What changed:** the model must answer in a fixed JSON shape,
  `{"answer": "...", "source": "<KB section title>"}`, instead of free
  text. `parse_structured_output()` accepts plain JSON and JSON in a code
  fence; anything else is counted as a format failure. Format compliance
  is scored **separately** from correctness — the local model scores 100%
  because it builds the JSON itself, which proves the format is trivially
  satisfiable here and the real test is correctness, not format.
- **What it teaches:** in production, models rarely answer in free text —
  they fill a format, and "followed the format" is a different question
  from "got it right". Scoring them separately stops one failure hiding
  behind the other.

### Phase 3 — LLM-as-judge

- **What changed:** `judge_answer()` sends each question, its ground
  truth, and the model's answer to a second LLM (same OpenRouter path as
  the `openrouter` model, `--judge` flag, needs `OPENROUTER_API_KEY`) and
  gets back a verdict — correct (1.0), partially correct (0.5), or
  incorrect (0.0) — with a reason. Keyword match keeps running as the
  baseline and both numbers are reported side by side, per category and
  overall. A judge verdict the code does not recognise counts as
  incorrect, never as a pass, and one failed grading call never kills the
  run. The judge itself is not blindly trusted: the next step is to
  hand-check at least 10 graded answers and record how often you agree
  with it.
- **What it teaches:** keyword matching fails in exactly two directions —
  a right answer in different words scores low, and a wrong answer
  containing the right keywords scores high. The judge fixes both, but it
  introduces a new problem: who grades the grader? That is why the
  hand-check matters, and why the keyword baseline stays — two independent
  scorers disagreeing is itself a signal.
- **Status (honest):** the judge code is built and tested with an injected
  fake judge, but it has not run for real yet — there is no OpenRouter API
  key in this environment. No judge numbers are claimed anywhere until a
  real `--judge` run happens.

### The one sentence to say in an interview

"I upgraded my eval harness from 20 keyword-matched questions to a
100-question set with structured outputs and an LLM judge, and I can explain
exactly where keyword matching fails."

## How the pieces map to the code

| Idea | Where it lives |
|---|---|
| Eval set (questions + expected facts) | `data/eval_set.jsonl` (20) and `data/eval_set_v2.jsonl` (100, with ground truths) |
| Knowledge base the model answers from | `data/kb.md` |
| The "model": TF-IDF retrieval, extractive answers | `answer_local()` in `run_eval.py` |
| The "model": OpenRouter API comparison | `answer_openrouter()` in `run_eval.py` |
| Structured outputs (JSON answer + source) | `parse_structured_output()`, `answer_local_structured()`, `answer_openrouter_structured()` |
| LLM-as-judge grading | `judge_answer()`, `call_openrouter_judge()` |
| Scoring (keyword match) | `score_answer()` |
| Token + cost estimates | `estimate_tokens()`, `estimate_cost()` |
| Per-category aggregation, worst category | `aggregate_results()` — keyword and judge metrics kept separate |
| The readable report | `render_report_md()` → `results/report.md` |
| The trace log (observability) | `results/traces.jsonl` |
| Prices, thresholds | `config.yaml` |

## 5 interview questions you should be able to answer about this

1. **"Why did you build an eval harness instead of just testing the model by hand?"**
   Hand-testing five answers is vibes. A harness gives repeatable numbers, so
   every change can be proven better or worse, and regressions get caught.
2. **"Your accuracy is X%. Why should I trust that number?"**
   Talk about the eval set: 100 questions, 5 categories × 20, written from
   the KB before running anything, with a stored ground truth on every
   question. Then say which number you mean — keyword-match accuracy (89%
   on the local model) and judge accuracy are different numbers, reported
   separately. Then be honest: keyword match can be gamed, and the judge
   is a second model whose own grades need a hand-check. The upgrade
   section above is the full version of this answer.
3. **"What was the weakest category, and what did you do about it?"**
   Read it from the report's Findings section. The answer is never "nothing,
   it was fine" — there is always a weakest category, and the fix is either
   better retrieval, a better KB, or better expected keywords.
4. **"Why track latency and cost next to accuracy?"**
   Because accuracy alone does not ship a product. A slower or more expensive
   model has to earn its keep with clearly better quality, and you can only
   judge that trade-off if you measure all three together.
5. **"How would you extend this to evaluate a real RAG system like CodeRAG?"**
   Point the harness at CodeRAG's `/api/ask/` endpoint as a third model,
   grow the eval set to questions over a real codebase, and add retrieval
   metrics (was the right file retrieved?) alongside answer metrics. The
   harness already has the shape for that — only the model function changes.
