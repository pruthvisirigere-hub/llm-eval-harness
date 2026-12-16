#!/usr/bin/env python3
"""Resumable LLM-as-judge run via Muse's custom.openrouter connector.

Grades the local model's 100 answers (data/eval_set_v2.jsonl) with
nvidia/nemotron-3-ultra-550b-a55b:free on OpenRouter. Every grade is
appended to checkpoint.jsonl immediately, so an interruption or the
free-tier daily cap (50 free requests/day, resets 00:00 UTC) never
loses finished grades. Re-run to resume; it skips checkpointed items
and writes report.json/report.md/traces.jsonl/handcheck_10.md when
all 100 are graded (or a partial report if capped again).

Run: .venv/bin/python results_judge/run_judge.py
"""
import json, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
OUT = HARNESS / "results_judge"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(Path.home() / "workspace/custom-connectors/custom.openrouter/bin"))
import run_eval as R
from chat import chat_completion

MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
CHECKPOINT = OUT / "checkpoint.jsonl"
SYSTEM = ("You are grading an answer against the known correct answer. "
          "Reply with JSON only, no other text:\n"
          '{"verdict": "correct" | "partially_correct" | "incorrect", '
          '"reason": "one short sentence"}\n\n'
          "correct: the answer states the ground truth.\n"
          "partially_correct: the answer is partly right, or gives related "
          "facts but not the key fact.\n"
          "incorrect: the answer is wrong, or does not contain the key fact.")

config = R.load_config(str(HARNESS / "config.yaml"))
questions = R.load_dataset(str(HARNESS / "data/eval_set_v2.jsonl"))
chunks = R.load_kb(str(HARNESS / "data/kb.md"))
vectorizer, matrix = R.build_retriever(chunks)
rows = []
for item in questions:
    s = R.answer_local_structured(item["question"], chunks, vectorizer, matrix,
                                  top_k=config["retrieval"]["top_k"])
    score = R.score_answer(s["answer"], item["expected_keywords"])
    rows.append({
        "question": item["question"], "category": item["category"],
        "expected_keywords": item["expected_keywords"],
        "ground_truth": item.get("ground_truth", ""),
        "answer": s["answer"], "source": s["source"], "format_ok": s["format_ok"],
        "score": round(score, 4),
        "passed": score >= config["scoring"]["pass_threshold"],
        "judge_verdict": None, "judge_score": None, "judge_reason": None,
        "latency_seconds": 0.0,
        "input_tokens": R.estimate_tokens(item["question"]),
        "output_tokens": R.estimate_tokens(s["answer"]),
        "estimated_cost": 0.0, "model": "local",
    })

done_idx = set()
if CHECKPOINT.exists():
    for line in CHECKPOINT.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        i = rec["index"]
        rows[i]["judge_verdict"] = rec["verdict"]
        rows[i]["judge_score"] = R.JUDGE_VERDICT_SCORES.get(rec["verdict"])
        rows[i]["judge_reason"] = rec["reason"]
        done_idx.add(i)
print(f"resuming: {len(done_idx)}/100 already graded", flush=True)

def judge_one(i):
    row = rows[i]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content":
             f"Question: {row['question']}\nCorrect answer: {row['ground_truth']}\n"
             f"Candidate answer: {row['answer']}"}]
    for attempt in range(3):
        try:
            body = chat_completion(MODEL, msgs, timeout=180)
            raw = body["choices"][0]["message"]["content"].strip()
            text = raw
            if text.startswith("```"):
                lines = text.splitlines()[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                text = "\n".join(lines).strip()
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", text, flags=re.DOTALL)
                data = json.loads(m.group(0)) if m else None
            if not isinstance(data, dict):
                data = {"verdict": "incorrect",
                        "reason": "Judge reply was not valid JSON."}
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict not in R.JUDGE_VERDICT_SCORES:
                verdict, data = "incorrect", {
                    "reason": f"Unrecognised judge verdict: {verdict!r}."}
            return {"index": i, "verdict": verdict,
                    "reason": str(data.get("reason", "")).strip(),
                    "raw_reply": raw, "model_returned": body.get("model"),
                    "usage": body.get("usage")}
        except Exception as exc:
            if "free-models-per-day" in str(exc):
                return {"index": i, "verdict": "capped", "reason": str(exc)[:200]}
            if any(c in str(exc) for c in ("429", "500", "502", "503")):
                time.sleep(30 * (attempt + 1))
                continue
            return {"index": i, "verdict": "error", "reason": str(exc)[:200]}
    return {"index": i, "verdict": "error", "reason": "retries exhausted"}

todo = [i for i in range(len(rows)) if i not in done_idx]
capped = False
with open(CHECKPOINT, "a") as ck:
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(judge_one, i) for i in todo]):
            rec = fut.result()
            if rec["verdict"] in ("capped", "error"):
                capped = capped or rec["verdict"] == "capped"
                print(f"index {rec['index']}: {rec['verdict']} {rec['reason'][:120]}", flush=True)
                continue
            ck.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ck.flush()
            i = rec["index"]
            rows[i]["judge_verdict"] = rec["verdict"]
            rows[i]["judge_score"] = R.JUDGE_VERDICT_SCORES[rec["verdict"]]
            rows[i]["judge_reason"] = rec["reason"]
            print(f"{sum(1 for r in rows if r['judge_score'] is not None)}/100 graded", flush=True)

report = R.aggregate_results(rows, config)
report.update({"model": "local", "dataset": "data/eval_set_v2.jsonl",
               "judge_enabled": True, "judge_model": MODEL,
               "judge_provider": "OpenRouter (free tier)",
               "complete": report["judged"] == len(rows)})
(OUT / "report.json").write_text(json.dumps(report, indent=2))
(OUT / "report.md").write_text(R.render_report_md(report, rows))
with open(OUT / "traces.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

sample, seen = [], set()
for want in ["incorrect", "partially_correct", "correct"]:
    for r in rows:
        if (r["judge_verdict"] == want and r["question"] not in seen
                and len([s for s in sample if s["judge_verdict"] == want]) < 4):
            sample.append(r); seen.add(r["question"])
lines = ["# Hand-check these 10 judge grades, Pru", "",
         f"Judge model: `{MODEL}` via OpenRouter (free).",
         "For each: do you agree with the verdict? Mark agree/disagree.",
         "If you disagree with 3+ of 10, we don't trust the judge number yet.", ""]
for n, r in enumerate(sample[:10], 1):
    lines += [f"## {n}. [{r['category']}] {r['question']}",
              f"- **Ground truth:** {r['ground_truth']}",
              f"- **Candidate answer:** {r['answer']}",
              f"- **Judge verdict:** {r['judge_verdict']} (score {r['judge_score']})",
              f"- **Judge reason:** {r['judge_reason']}",
              "- **Your call:** agree / disagree —", ""]
(OUT / "handcheck_10.md").write_text("\n".join(lines))
print(json.dumps({k: report[k] for k in
      ["total_questions", "passed", "keyword_accuracy", "judge_accuracy",
       "judged", "format_compliance_rate", "mean_score", "complete"]}, indent=2))
print(Counter(r["judge_verdict"] for r in rows))
print("CAPPED" if capped else "not capped")
