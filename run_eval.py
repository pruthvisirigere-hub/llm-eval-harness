"""llm-eval-harness: a small LLM evaluation + observability harness.

What it does
------------
1. Loads a knowledge base (data/kb.md) and an eval set (data/eval_set.jsonl).
2. Answers every question with a "model":
   - ``local`` (default): TF-IDF retrieval over the KB, no API key needed.
   - ``openrouter``: calls an OpenRouter chat model with the KB as context.
     Needs the OPENROUTER_API_KEY environment variable.
   Answers are requested in a fixed JSON shape (answer + source); format
   compliance is scored separately from correctness.
3. Scores each answer twice, and reports both numbers separately:
   - keyword match against the expected keywords (the baseline), and
   - with ``--judge``, an LLM-as-judge grade against the stored
     ground truth (correct / partially correct / incorrect).
4. Records latency, estimated tokens and estimated cost per question.
5. Writes results/report.json, results/report.md and results/traces.jsonl.

Run it:
    python run_eval.py
    python run_eval.py --model openrouter
    python run_eval.py --dataset data/eval_set.jsonl --output-dir results
    python run_eval.py --dataset data/eval_set_v2.jsonl --judge
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_config(path):
    """Load config.yaml. Missing keys fall back to the defaults below."""
    defaults = {
        "retrieval": {"top_k": 1},
        "scoring": {"pass_threshold": 0.5},
        "pricing": {
            "input_price_per_1k": 0.15,
            "output_price_per_1k": 0.60,
            "currency": "USD",
        },
        "openrouter": {
            "model": "openai/gpt-4o-mini",
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
            "max_context_chars": 6000,
        },
        "judge": {
            # The LLM-as-judge uses the same OpenRouter path as the
            # openrouter model. It grades answers against ground truth;
            # it needs the same OPENROUTER_API_KEY.
            "model": "openai/gpt-4o-mini",
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
        },
        "run": {"default_model": "local"},
    }
    with open(path, encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    # Shallow-merge one level deep so a partial config still works.
    for section, values in defaults.items():
        if section in user_config and isinstance(user_config[section], dict):
            merged = dict(values)
            merged.update(user_config[section])
            defaults[section] = merged
    return defaults


def load_kb(path):
    """Split a Markdown KB into chunks, one per ## / ### heading section.

    Returns a list of {"title": str, "text": str}. Text before the first
    heading is dropped, because it has no section to belong to.
    """
    text = Path(path).read_text(encoding="utf-8")
    chunks = []
    current_title = None
    current_lines = []
    for line in text.splitlines():
        match = re.match(r"^(#{2,3})\s+(.*)", line)
        if match:
            if current_title is not None:
                chunks.append(
                    {"title": current_title, "text": "\n".join(current_lines).strip()}
                )
            current_title = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_title is not None:
        chunks.append(
            {"title": current_title, "text": "\n".join(current_lines).strip()}
        )
    return [c for c in chunks if c["text"]]


def load_dataset(path):
    """Load a JSONL eval set. Each line needs question, expected_keywords,
    category. ground_truth is optional (older sets do not have it); when it
    is missing the LLM-as-judge simply skips that question. Blank lines are
    skipped; a bad line raises a clear error."""
    questions = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: not valid JSON: {exc}") from exc
            for field in ("question", "expected_keywords", "category"):
                if field not in item:
                    raise ValueError(
                        f"{path}:{line_number}: missing required field '{field}'"
                    )
            item.setdefault("ground_truth", "")
            questions.append(item)
    return questions


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_retriever(chunks):
    """Fit a TF-IDF vectorizer over the KB chunks. Imported lazily so that
    --help and the OpenRouter path do not pay the sklearn import cost."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix


def answer_local(question, chunks, vectorizer, matrix, top_k=1):
    """Extractive answer: return the most relevant KB chunk(s) for the
    question, highest TF-IDF cosine similarity first."""
    from sklearn.metrics.pairwise import cosine_similarity

    if not chunks:
        return "No knowledge base loaded."
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix)[0]
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    best = ranked[: max(top_k, 1)]
    if scores[best[0]] == 0:
        return "I don't know based on the provided information."
    return "\n\n".join(chunks[i]["text"] for i in best)


def answer_openrouter(question, kb_text, config):
    """Answer via an OpenRouter chat model with the KB pasted as context."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Export it first, e.g.\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )
    settings = config["openrouter"]
    context = kb_text[: settings["max_context_chars"]]
    payload = {
        "model": settings["model"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the information below. "
                    "If the information does not contain the answer, say so.\n\n"
                    + context
                ),
            },
            {"role": "user", "content": question},
        ],
    }
    request = urllib.request.Request(
        settings["base_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------
# The model must answer in a fixed JSON shape:
#     {"answer": "...", "source": "<KB section title>"}
# so scoring is exact instead of fuzzy string-matching, and so we can tell
# apart "the model got it wrong" from "the model would not follow the
# format". Format compliance is scored separately from correctness.

def parse_structured_output(raw_text):
    """Parse a raw model reply into (answer, source, format_ok).

    Accepts plain JSON and JSON wrapped in a ```json code fence. Returns
    format_ok=False (with the raw text kept as the answer) when the reply
    is not valid JSON or has no "answer" field — the run keeps going and
    the failure is counted in the format-compliance rate."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return raw_text, None, False
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return raw_text, None, False
    if not isinstance(data, dict) or "answer" not in data:
        return raw_text, None, False
    return str(data["answer"]), data.get("source"), True


def answer_local_structured(question, chunks, vectorizer, matrix, top_k=1):
    """Local model, structured: the extractive answer wrapped in the JSON
    shape, with the retrieved chunk's title as the source. The local model
    always emits valid JSON by construction, so format_ok is always True —
    that is honest: it proves the *format* is trivially satisfiable here,
    and the real test for the local model is correctness, not format."""
    from sklearn.metrics.pairwise import cosine_similarity

    if not chunks:
        return {"answer": "No knowledge base loaded.", "source": None,
                "format_ok": True}
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix)[0]
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    best = ranked[: max(top_k, 1)]
    if scores[best[0]] == 0:
        return {
            "answer": "I don't know based on the provided information.",
            "source": None,
            "format_ok": True,
        }
    return {
        "answer": "\n\n".join(chunks[i]["text"] for i in best),
        "source": chunks[best[0]]["title"],
        "format_ok": True,
    }


def answer_openrouter_structured(question, kb_text, config):
    """OpenRouter model, structured: the model is asked to reply with JSON
    only. Returns the same dict shape as answer_local_structured; a reply
    that is not valid JSON gets format_ok=False and the raw text as answer."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Export it first, e.g.\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )
    settings = config["openrouter"]
    context = kb_text[: settings["max_context_chars"]]
    payload = {
        "model": settings["model"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the information below. "
                    "If the information does not contain the answer, say so.\n\n"
                    "Reply with JSON only, no other text:\n"
                    '{"answer": "your answer", '
                    '"source": "the section title the answer comes from"}\n\n'
                    + context
                ),
            },
            {"role": "user", "content": question},
        ],
    }
    request = urllib.request.Request(
        settings["base_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = body["choices"][0]["message"]["content"].strip()
    answer, source, format_ok = parse_structured_output(raw)
    return {"answer": answer, "source": source, "format_ok": format_ok}


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------
# A second LLM grades each answer against the stored ground truth:
#   correct            -> 1.0  (states the ground truth)
#   partially_correct  -> 0.5  (partly right, or gives related facts but
#                               not the key fact)
#   incorrect          -> 0.0  (wrong, or missing the key fact)
# Keyword match keeps running as a baseline and both numbers are reported
# separately — they measure different things and must never be merged into
# one "accuracy".

JUDGE_VERDICT_SCORES = {
    "correct": 1.0,
    "partially_correct": 0.5,
    "incorrect": 0.0,
}


def call_openrouter_judge(question, ground_truth, answer, config):
    """One grading call to the OpenRouter judge. Returns the raw JSON dict
    the judge produced. Raises RuntimeError if no API key is set."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. The LLM-as-judge needs it; "
            "export it first, e.g.\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )
    settings = config["judge"]
    payload = {
        "model": settings["model"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are grading an answer against the known correct "
                    "answer. Reply with JSON only, no other text:\n"
                    '{"verdict": "correct" | "partially_correct" | '
                    '"incorrect", "reason": "one short sentence"}\n\n'
                    "correct: the answer states the ground truth.\n"
                    "partially_correct: the answer is partly right, or "
                    "gives related facts but not the key fact.\n"
                    "incorrect: the answer is wrong, or does not contain "
                    "the key fact."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Correct answer: {ground_truth}\n"
                    f"Candidate answer: {answer}"
                ),
            },
        ],
    }
    request = urllib.request.Request(
        settings["base_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = body["choices"][0]["message"]["content"].strip()
    # The judge replies {"verdict": ..., "reason": ...} — parse it directly
    # (parse_structured_output looks for an "answer" key, which the judge
    # does not produce). Tolerate a ```json fence; anything else that is
    # not valid JSON counts as a failed grade, never as a pass.
    text = raw
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        return {"verdict": "incorrect",
                "reason": "Judge reply was not valid JSON."}
    return data


def judge_answer(question, ground_truth, answer, config, judge_call=None):
    """Grade one answer against its ground truth.

    Returns {"verdict", "reason", "score"}. judge_call is injectable for
    tests: it takes (question, ground_truth, answer, config) and returns
    a dict with "verdict" and "reason". Defaults to the OpenRouter judge.
    An unrecognised verdict is treated as incorrect — never silently
    counted as a pass."""
    if judge_call is None:
        judge_call = call_openrouter_judge
    result = judge_call(question, ground_truth, answer, config) or {}
    verdict = str(result.get("verdict", "")).strip().lower()
    reason = str(result.get("reason", "")).strip()
    if verdict not in JUDGE_VERDICT_SCORES:
        return {
            "verdict": "incorrect",
            "reason": reason or f"Unrecognised judge verdict: {verdict!r}.",
            "score": 0.0,
        }
    return {
        "verdict": verdict,
        "reason": reason,
        "score": JUDGE_VERDICT_SCORES[verdict],
    }


# ---------------------------------------------------------------------------
# Scoring, tokens, cost
# ---------------------------------------------------------------------------

def score_answer(answer, expected_keywords):
    """Fraction of expected keywords found in the answer (case-insensitive
    substring match). 1.0 = every keyword present, 0.0 = none present."""
    if not expected_keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords)


def estimate_tokens(text):
    """Rough token estimate: ~4 characters per token. Good enough for cost
    tracking in a harness; do not use it for billing decisions."""
    return max(1, len(text) // 4)


def estimate_cost(input_tokens, output_tokens, pricing):
    """Cost in the configured currency, from per-1k-token prices."""
    return (
        input_tokens * pricing["input_price_per_1k"] / 1000
        + output_tokens * pricing["output_price_per_1k"] / 1000
    )


# ---------------------------------------------------------------------------
# Aggregation + reporting
# ---------------------------------------------------------------------------

def aggregate_results(per_question, config):
    """Roll per-question rows up into overall + per-category metrics."""
    threshold = config["scoring"]["pass_threshold"]
    total = len(per_question)
    passed = sum(1 for row in per_question if row["score"] >= threshold)
    mean_score = (
        sum(row["score"] for row in per_question) / total if total else 0.0
    )
    total_latency = sum(row["latency_seconds"] for row in per_question)
    total_input_tokens = sum(row["input_tokens"] for row in per_question)
    total_output_tokens = sum(row["output_tokens"] for row in per_question)
    total_cost = sum(row["estimated_cost"] for row in per_question)

    by_category = {}
    for row in per_question:
        cat = by_category.setdefault(
            row["category"], {"total": 0, "passed": 0, "score_sum": 0.0,
                              "judge_total": 0, "judge_score_sum": 0.0,
                              "format_ok": 0}
        )
        cat["total"] += 1
        cat["passed"] += 1 if row["score"] >= threshold else 0
        cat["score_sum"] += row["score"]
        if row.get("judge_score") is not None:
            cat["judge_total"] += 1
            cat["judge_score_sum"] += row["judge_score"]
        if row.get("format_ok"):
            cat["format_ok"] += 1
    categories = {
        name: {
            "total": stats["total"],
            "passed": stats["passed"],
            "accuracy": stats["passed"] / stats["total"] if stats["total"] else 0.0,
            "mean_score": stats["score_sum"] / stats["total"]
            if stats["total"]
            else 0.0,
            # Judge accuracy is a different number from keyword-match
            # accuracy: it is the mean judge score (correct=1, partial=0.5,
            # incorrect=0) over the questions that were actually judged.
            "judge_accuracy": (
                stats["judge_score_sum"] / stats["judge_total"]
                if stats["judge_total"]
                else None
            ),
            "judged": stats["judge_total"],
            "format_compliance_rate": (
                stats["format_ok"] / stats["total"] if stats["total"] else None
            ),
        }
        for name, stats in sorted(by_category.items())
    }
    worst_category = None
    if categories:
        worst_category = min(
            categories.items(), key=lambda item: (item[1]["accuracy"], item[1]["mean_score"])
        )[0]
    worst_category_by_judge = None
    judged_categories = {
        name: stats for name, stats in categories.items()
        if stats["judge_accuracy"] is not None
    }
    if judged_categories:
        worst_category_by_judge = min(
            judged_categories.items(),
            key=lambda item: item[1]["judge_accuracy"],
        )[0]

    judge_scores = [r["judge_score"] for r in per_question
                    if r.get("judge_score") is not None]
    format_flags = [r["format_ok"] for r in per_question
                    if "format_ok" in r]

    return {
        "total_questions": total,
        "passed": passed,
        "accuracy": passed / total if total else 0.0,
        # "accuracy" is kept as the keyword-match number for backward
        # compatibility; "keyword_accuracy" is the same number, named
        # honestly. "judge_accuracy" is a separate number — never merge
        # the two into one accuracy.
        "keyword_accuracy": passed / total if total else 0.0,
        "judge_accuracy": (
            sum(judge_scores) / len(judge_scores) if judge_scores else None
        ),
        "judged": len(judge_scores),
        "format_compliance_rate": (
            sum(1 for f in format_flags if f) / len(format_flags)
            if format_flags else None
        ),
        "format_compliant": sum(1 for f in format_flags if f),
        "mean_score": mean_score,
        "avg_latency_seconds": total_latency / total if total else 0.0,
        "total_latency_seconds": total_latency,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_estimated_cost": total_cost,
        "currency": config["pricing"]["currency"],
        "pass_threshold": threshold,
        "categories": categories,
        "worst_category": worst_category,
        "worst_category_by_judge": worst_category_by_judge,
    }


def render_report_md(report, per_question):
    """Human-readable Markdown report: headline metrics, per-category table,
    per-question table, and a findings section naming the worst category."""
    lines = ["# Eval Report", ""]
    lines.append(f"- **Questions:** {report['total_questions']}")
    lines.append(f"- **Passed:** {report['passed']} / {report['total_questions']}")
    # Honest labels: keyword-match accuracy and judge accuracy are different
    # numbers and are never merged into one "accuracy".
    lines.append(f"- **Keyword-match accuracy:** {report['accuracy']:.1%}")
    if report.get("judge_accuracy") is not None:
        lines.append(
            f"- **Judge accuracy:** {report['judge_accuracy']:.1%} "
            f"({report['judged']} / {report['total_questions']} questions judged; "
            f"correct = 1, partially correct = 0.5, incorrect = 0)"
        )
    else:
        lines.append("- **Judge accuracy:** not run (use --judge to grade with the LLM judge)")
    if report.get("format_compliance_rate") is not None:
        lines.append(
            f"- **Format compliance:** "
            f"{report['format_compliance_rate']:.1%} "
            f"({report['format_compliant']} / {report['total_questions']} answers "
            f"in the required JSON shape)"
        )
    lines.append(f"- **Mean keyword score:** {report['mean_score']:.2f}")
    lines.append(
        f"- **Avg latency:** {report['avg_latency_seconds']:.2f}s per question"
    )
    lines.append(
        f"- **Total tokens:** {report['total_input_tokens']} in / "
        f"{report['total_output_tokens']} out"
    )
    lines.append(
        f"- **Total estimated cost:** "
        f"{report['total_estimated_cost']:.4f} {report['currency']}"
    )
    lines.append(f"- **Pass threshold:** score >= {report['pass_threshold']}")
    lines.append("")
    lines.append("## Per-category accuracy")
    lines.append("")
    lines.append(
        "| Category | Questions | Passed | Keyword-match | Mean score | "
        "Judge | Format |"
    )
    lines.append(
        "|----------|----------:|-------:|--------------:|-----------:|"
        "------:|-------:|"
    )
    for name, stats in report["categories"].items():
        judge = (
            f"{stats['judge_accuracy']:.1%}"
            if stats.get("judge_accuracy") is not None
            else "—"
        )
        fmt = (
            f"{stats['format_compliance_rate']:.1%}"
            if stats.get("format_compliance_rate") is not None
            else "—"
        )
        lines.append(
            f"| {name} | {stats['total']} | {stats['passed']} | "
            f"{stats['accuracy']:.1%} | {stats['mean_score']:.2f} | "
            f"{judge} | {fmt} |"
        )
    lines.append("")
    lines.append("## Per-question results")
    lines.append("")
    lines.append("| # | Category | Score | Judge | Format | Latency (s) | Question |")
    lines.append("|---:|----------|------:|------:|:------:|------------:|----------|")
    for i, row in enumerate(per_question, start=1):
        question = row["question"].replace("|", "\\|")
        judge = row.get("judge_verdict") or "—"
        fmt = "ok" if row.get("format_ok") else ("—" if "format_ok" not in row else "BAD")
        lines.append(
            f"| {i} | {row['category']} | {row['score']:.2f} | "
            f"{judge} | {fmt} | "
            f"{row['latency_seconds']:.2f} | {question} |"
        )
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    if report["total_questions"] == 0:
        lines.append("No questions were evaluated (empty dataset).")
    else:
        worst = report["worst_category"]
        stats = report["categories"][worst]
        lines.append(
            f"- **Weakest category (keyword match): {worst}** — "
            f"{stats['passed']}/{stats['total']} "
            f"passed ({stats['accuracy']:.0%}, mean score {stats['mean_score']:.2f}). "
            "Look at the failed questions in this category first: either the "
            "knowledge base is missing the fact, the retriever is picking the "
            "wrong chunk, or the expected keywords are worded differently "
            "from the KB."
        )
        worst_judge = report.get("worst_category_by_judge")
        if worst_judge:
            jstats = report["categories"][worst_judge]
            lines.append(
                f"- **Weakest category (judge): {worst_judge}** — judge "
                f"accuracy {jstats['judge_accuracy']:.0%} over "
                f"{jstats['judged']} judged questions. If this differs from "
                f"the keyword-match weakest category, read the judge reasons "
                f"in the traces: keyword match and the judge disagree exactly "
                f"where an answer is right in different words, or wrong "
                f"while containing the right keywords."
            )
        if report.get("format_compliance_rate") is not None and (
            report["format_compliance_rate"] < 1.0
        ):
            lines.append(
                f"- **Format compliance is {report['format_compliance_rate']:.0%}.** "
                f"Answers that are not valid JSON in the required shape are "
                f"marked BAD in the per-question table — fix the prompt or "
                f"the parser before trusting the scores."
            )
        failed = [r for r in per_question if r["score"] < report["pass_threshold"]]
        if failed:
            lines.append(f"- **{len(failed)} question(s) failed.** The worst ones:")
            for row in sorted(failed, key=lambda r: r["score"])[:5]:
                missing = [
                    kw
                    for kw in row["expected_keywords"]
                    if kw.lower() not in row["answer"].lower()
                ]
                lines.append(
                    f"  - \"{row['question']}\" (score {row['score']:.2f}; "
                    f"missing keywords: {', '.join(missing) or 'none'})"
                )
        else:
            lines.append("- **No failures.** Every question passed the threshold.")
        slowest = max(per_question, key=lambda r: r["latency_seconds"])
        lines.append(
            f"- **Slowest question:** \"{slowest['question']}\" at "
            f"{slowest['latency_seconds']:.2f}s."
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The run itself
# ---------------------------------------------------------------------------

def run_eval(dataset_path, kb_path, config, model="local", output_dir="results",
             judge=False, judge_call=None):
    """Run the full eval. Returns the report dict and writes
    report.json, report.md and traces.jsonl into output_dir.

    Answers are requested in a fixed JSON shape (answer + source); format
    compliance is scored separately from correctness. With judge=True, a
    second LLM grades each answer against its ground truth (needs
    OPENROUTER_API_KEY, or an injected judge_call for tests). Keyword
    match keeps running as the baseline either way, and the two scores are
    reported separately."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    questions = load_dataset(dataset_path)
    chunks = load_kb(kb_path)
    kb_text = Path(kb_path).read_text(encoding="utf-8")

    if judge and judge_call is None and not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. The LLM-as-judge needs it; "
            "export it first, e.g.\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )

    vectorizer = matrix = None
    if model == "local":
        vectorizer, matrix = build_retriever(chunks)

    per_question = []
    traces_path = output / "traces.jsonl"
    with open(traces_path, "w", encoding="utf-8") as trace_file:
        for item in questions:
            question = item["question"]
            started = time.perf_counter()
            if model == "local":
                structured = answer_local_structured(
                    question,
                    chunks,
                    vectorizer,
                    matrix,
                    top_k=config["retrieval"]["top_k"],
                )
                input_tokens = estimate_tokens(question)
            elif model == "openrouter":
                structured = answer_openrouter_structured(question, kb_text, config)
                input_tokens = estimate_tokens(question) + estimate_tokens(
                    kb_text[: config["openrouter"]["max_context_chars"]]
                )
            else:
                raise ValueError(f"Unknown model '{model}'. Use local or openrouter.")
            latency = time.perf_counter() - started

            answer = structured["answer"]
            score = score_answer(answer, item["expected_keywords"])
            output_tokens = estimate_tokens(answer)
            cost = estimate_cost(
                input_tokens, output_tokens, config["pricing"]
            )
            row = {
                "question": question,
                "category": item["category"],
                "expected_keywords": item["expected_keywords"],
                "ground_truth": item.get("ground_truth", ""),
                "answer": answer,
                "source": structured["source"],
                "format_ok": structured["format_ok"],
                "score": round(score, 4),
                "passed": score >= config["scoring"]["pass_threshold"],
                "judge_verdict": None,
                "judge_score": None,
                "judge_reason": None,
                "latency_seconds": round(latency, 4),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost": round(cost, 6),
                "model": model,
            }
            if judge and item.get("ground_truth"):
                try:
                    grading = judge_answer(
                        question, item["ground_truth"], answer, config,
                        judge_call=judge_call,
                    )
                    row["judge_verdict"] = grading["verdict"]
                    row["judge_score"] = grading["score"]
                    row["judge_reason"] = grading["reason"]
                except Exception as exc:  # one bad grade must not kill the run
                    row["judge_verdict"] = "error"
                    row["judge_score"] = None
                    row["judge_reason"] = f"Judge call failed: {exc}"
            per_question.append(row)
            trace_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = aggregate_results(per_question, config)
    report["model"] = model
    report["dataset"] = str(dataset_path)
    report["judge_enabled"] = judge
    (output / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output / "report.md").write_text(
        render_report_md(report, per_question), encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run an LLM eval: answer questions, score them, report."
    )
    parser.add_argument("--dataset", default="data/eval_set.jsonl")
    parser.add_argument("--kb", default="data/kb.md")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--model",
        choices=["local", "openrouter"],
        default=None,
        help="local = TF-IDF retrieval (no API key); openrouter = API model.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Grade every answer with the LLM-as-judge as well as keyword "
        "match. Needs OPENROUTER_API_KEY. Works with either model.",
    )
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    model = args.model or config["run"]["default_model"]
    try:
        report = run_eval(args.dataset, args.kb, config, model, args.output_dir,
                          judge=args.judge)
    except FileNotFoundError as exc:
        print(f"Error: file not found — {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Model:      {model}")
    print(f"Questions:  {report['total_questions']}")
    print(f"Passed:     {report['passed']} / {report['total_questions']}")
    print(f"Keyword-match accuracy: {report['accuracy']:.1%}")
    if report.get("judge_accuracy") is not None:
        print(f"Judge accuracy: {report['judge_accuracy']:.1%} "
              f"({report['judged']} judged)")
    else:
        print("Judge accuracy: not run (use --judge)")
    if report.get("format_compliance_rate") is not None:
        print(f"Format compliance: {report['format_compliance_rate']:.1%}")
    print(f"Mean keyword score: {report['mean_score']:.2f}")
    print(f"Avg latency: {report['avg_latency_seconds']:.2f}s")
    print(
        f"Est. cost:  {report['total_estimated_cost']:.4f} "
        f"{report['currency']}"
    )
    if report["worst_category"]:
        print(f"Weakest:    {report['worst_category']}")
    print(f"Reports:    {args.output_dir}/report.json, {args.output_dir}/report.md")
    print(f"Traces:     {args.output_dir}/traces.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
