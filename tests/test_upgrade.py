"""Tests for the llm-eval-harness upgrade: 100-question dataset,
structured outputs, and the LLM-as-judge.

Run from the project root:  pytest

The judge tests use an injected fake judge_call, so no API key or network
is needed. A real judge run needs OPENROUTER_API_KEY and is covered by the
--judge CLI path, not by these tests.
"""

import json
import os
import sys
from pathlib import Path

import pytest

# Make run_eval importable when pytest runs from the project root or tests/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_eval  # noqa: E402


@pytest.fixture()
def config():
    return {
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
            "model": "openai/gpt-4o-mini",
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
        },
        "run": {"default_model": "local"},
    }


def project_path(*parts):
    return Path(__file__).resolve().parents[1].joinpath(*parts)


# ---------------------------------------------------------------------------
# 1. Bigger dataset
# ---------------------------------------------------------------------------

def test_v2_dataset_has_100_questions():
    items = run_eval.load_dataset(str(project_path("data", "eval_set_v2.jsonl")))
    assert len(items) == 100
    # One wrong answer no longer swings the score by 5% — it moves it by 1%.
    assert 1 / len(items) == pytest.approx(0.01)


def test_v2_dataset_categories_balanced():
    items = run_eval.load_dataset(str(project_path("data", "eval_set_v2.jsonl")))
    from collections import Counter

    counts = Counter(i["category"] for i in items)
    assert counts == {
        "company": 20,
        "products": 20,
        "pricing": 20,  # pricing was the weakest category — well covered now
        "policies": 20,
        "brewing": 20,
    }


def test_v2_dataset_every_question_has_ground_truth():
    items = run_eval.load_dataset(str(project_path("data", "eval_set_v2.jsonl")))
    for item in items:
        assert item.get("ground_truth"), f"missing ground truth: {item['question']}"
        assert item.get("expected_keywords"), f"missing keywords: {item['question']}"


def test_v2_dataset_keeps_original_20_questions():
    old = run_eval.load_dataset(str(project_path("data", "eval_set.jsonl")))
    new = run_eval.load_dataset(str(project_path("data", "eval_set_v2.jsonl")))
    old_questions = [i["question"] for i in old]
    new_questions = [i["question"] for i in new]
    # The original 20 lead the v2 set, wording and keywords unchanged, so
    # old vs new scores stay comparable.
    assert new_questions[:20] == old_questions
    for old_item, new_item in zip(old, new[:20]):
        assert new_item["expected_keywords"] == old_item["expected_keywords"]
        assert new_item["category"] == old_item["category"]


def test_old_dataset_loads_without_ground_truth():
    items = run_eval.load_dataset(str(project_path("data", "eval_set.jsonl")))
    assert len(items) == 20
    assert all(i["ground_truth"] == "" for i in items)


# ---------------------------------------------------------------------------
# 2. Structured outputs
# ---------------------------------------------------------------------------

def test_parse_structured_output_plain_json():
    answer, source, ok = run_eval.parse_structured_output(
        '{"answer": "Summit Blend costs $18.", "source": "Summit Blend"}'
    )
    assert ok is True
    assert answer == "Summit Blend costs $18."
    assert source == "Summit Blend"


def test_parse_structured_output_code_fence():
    answer, source, ok = run_eval.parse_structured_output(
        '```json\n{"answer": "It costs $18.", "source": "Summit Blend"}\n```'
    )
    assert ok is True
    assert answer == "It costs $18."


def test_parse_structured_output_malformed_is_not_ok():
    _answer, _source, ok = run_eval.parse_structured_output(
        "Summit Blend costs $18, I think."
    )
    assert ok is False


def test_parse_structured_output_missing_answer_is_not_ok():
    _answer, _source, ok = run_eval.parse_structured_output(
        '{"source": "Summit Blend"}'
    )
    assert ok is False


def test_local_structured_answer_has_real_source(config):
    chunks = run_eval.load_kb(str(project_path("data", "kb.md")))
    vectorizer, matrix = run_eval.build_retriever(chunks)
    result = run_eval.answer_local_structured(
        "How much does a 12oz bag of Summit Blend cost?",
        chunks, vectorizer, matrix,
    )
    assert result["format_ok"] is True
    assert "$18" in result["answer"]
    # The source must be a real KB section title, not an invented one.
    assert result["source"] in {c["title"] for c in chunks}


def test_local_structured_answer_abstains_honestly():
    chunks = run_eval.load_kb(str(project_path("data", "kb.md")))
    vectorizer, matrix = run_eval.build_retriever(chunks)
    result = run_eval.answer_local_structured(
        "What is the airspeed velocity of an unladen swallow?",
        chunks, vectorizer, matrix,
    )
    assert result["format_ok"] is True
    assert "don't know" in result["answer"].lower()
    assert result["source"] is None


# ---------------------------------------------------------------------------
# 3. LLM-as-judge (fake judge injected — no API, no network)
# ---------------------------------------------------------------------------

def _fake_judge_factory(verdict, reason="graded by fake judge"):
    def fake_judge(question, ground_truth, answer, config):
        return {"verdict": verdict, "reason": reason}

    return fake_judge


def test_judge_maps_verdicts_to_scores(config):
    question = "How much does Summit Blend cost?"
    ground_truth = "A 12oz bag of Summit Blend costs $18."
    answer = "Summit Blend costs $18 per 12oz bag."
    assert run_eval.judge_answer(
        question, ground_truth, answer, config,
        judge_call=_fake_judge_factory("correct"),
    ) == {"verdict": "correct", "reason": "graded by fake judge", "score": 1.0}
    assert run_eval.judge_answer(
        question, ground_truth, answer, config,
        judge_call=_fake_judge_factory("partially_correct"),
    )["score"] == 0.5
    assert run_eval.judge_answer(
        question, ground_truth, answer, config,
        judge_call=_fake_judge_factory("incorrect"),
    )["score"] == 0.0


def test_judge_unknown_verdict_is_incorrect_not_a_pass(config):
    result = run_eval.judge_answer(
        "Q", "ground truth", "answer", config,
        judge_call=_fake_judge_factory("mostly_right"),
    )
    assert result["verdict"] == "incorrect"
    assert result["score"] == 0.0


def test_judge_reason_is_recorded(config):
    result = run_eval.judge_answer(
        "Q", "ground truth", "answer", config,
        judge_call=_fake_judge_factory("correct", "states the price exactly"),
    )
    assert result["reason"] == "states the price exactly"


# ---------------------------------------------------------------------------
# 4. Aggregation keeps the two scores separate
# ---------------------------------------------------------------------------

def test_aggregate_keeps_keyword_and_judge_separate(config):
    rows = [
        {"category": "pricing", "score": 1.0, "latency_seconds": 0.1,
         "input_tokens": 10, "output_tokens": 20, "estimated_cost": 0.01,
         "judge_score": 0.5, "format_ok": True},
        {"category": "pricing", "score": 0.0, "latency_seconds": 0.2,
         "input_tokens": 10, "output_tokens": 20, "estimated_cost": 0.01,
         "judge_score": 0.0, "format_ok": False},
    ]
    report = run_eval.aggregate_results(rows, config)
    assert report["accuracy"] == 0.5  # keyword-match: 1 of 2 passed
    assert report["keyword_accuracy"] == 0.5
    assert report["judge_accuracy"] == pytest.approx(0.25)  # (0.5 + 0.0) / 2
    assert report["judged"] == 2
    assert report["format_compliance_rate"] == 0.5
    assert report["categories"]["pricing"]["judge_accuracy"] == pytest.approx(0.25)
    assert report["worst_category_by_judge"] == "pricing"


def test_aggregate_without_judge_fields_is_backward_compatible(config):
    rows = [
        {"category": "pricing", "score": 1.0, "latency_seconds": 0.1,
         "input_tokens": 10, "output_tokens": 20, "estimated_cost": 0.01},
    ]
    report = run_eval.aggregate_results(rows, config)
    assert report["accuracy"] == 1.0
    assert report["judge_accuracy"] is None
    assert report["judged"] == 0
    assert report["format_compliance_rate"] is None


# ---------------------------------------------------------------------------
# 5. End-to-end runs
# ---------------------------------------------------------------------------

def test_full_v2_run_local_no_judge(tmp_path, config):
    report = run_eval.run_eval(
        str(project_path("data", "eval_set_v2.jsonl")),
        str(project_path("data", "kb.md")),
        config, model="local",
        output_dir=str(tmp_path / "results"),
    )
    assert report["total_questions"] == 100
    # The local model always emits valid JSON by construction.
    assert report["format_compliance_rate"] == 1.0
    assert report["judge_accuracy"] is None
    assert report["judged"] == 0
    assert 0.0 < report["keyword_accuracy"] <= 1.0
    assert report["categories"]["pricing"]["total"] == 20
    for name in ("report.json", "report.md", "traces.jsonl"):
        assert (tmp_path / "results" / name).exists()
    traces = [
        json.loads(line)
        for line in (tmp_path / "results" / "traces.jsonl").read_text().splitlines()
    ]
    assert len(traces) == 100
    assert all(t["judge_verdict"] is None for t in traces)
    assert all(t["format_ok"] is True for t in traces)
    assert all(t["ground_truth"] for t in traces)
    saved = json.loads((tmp_path / "results" / "report.json").read_text())
    assert saved["total_questions"] == 100
    report_md = (tmp_path / "results" / "report.md").read_text()
    assert "Keyword-match accuracy" in report_md
    assert "Judge accuracy" in report_md


def test_full_v2_run_local_with_fake_judge(tmp_path, config):
    calls = []

    def fake_judge(question, ground_truth, answer, config):
        calls.append(question)
        # Deterministic stand-in: correct unless the model abstained.
        if "don't know" in answer.lower():
            return {"verdict": "incorrect", "reason": "abstained"}
        return {"verdict": "correct", "reason": "states the ground truth"}

    report = run_eval.run_eval(
        str(project_path("data", "eval_set_v2.jsonl")),
        str(project_path("data", "kb.md")),
        config, model="local",
        output_dir=str(tmp_path / "results"),
        judge=True, judge_call=fake_judge,
    )
    assert report["total_questions"] == 100
    assert len(calls) == 100  # every question was judged
    assert report["judged"] == 100
    assert report["judge_accuracy"] is not None
    assert 0.0 <= report["judge_accuracy"] <= 1.0
    # The two scores are reported side by side, never merged.
    assert report["keyword_accuracy"] is not None
    assert report["judge_accuracy"] is not None
    assert report["worst_category_by_judge"] in {
        "company", "products", "pricing", "policies", "brewing",
    }
    traces = [
        json.loads(line)
        for line in (tmp_path / "results" / "traces.jsonl").read_text().splitlines()
    ]
    assert all(t["judge_verdict"] in ("correct", "incorrect") for t in traces)
    assert all(t["judge_reason"] for t in traces)


def test_judge_error_on_one_question_does_not_kill_run(tmp_path, config):
    def flaky_judge(question, ground_truth, answer, config):
        if "founded" in question:
            raise RuntimeError("judge API timed out")
        return {"verdict": "correct", "reason": "ok"}

    report = run_eval.run_eval(
        str(project_path("data", "eval_set_v2.jsonl")),
        str(project_path("data", "kb.md")),
        config, model="local",
        output_dir=str(tmp_path / "results"),
        judge=True, judge_call=flaky_judge,
    )
    assert report["total_questions"] == 100
    # Two questions contain "founded" ("When was ... founded?" and
    # "Who founded ...?"), so two grades fail and 98 succeed.
    assert report["judged"] == 98
    traces = [
        json.loads(line)
        for line in (tmp_path / "results" / "traces.jsonl").read_text().splitlines()
    ]
    failed = [t for t in traces if t["judge_verdict"] == "error"]
    assert len(failed) == 2
    assert "timed out" in failed[0]["judge_reason"]


def test_judge_without_api_key_fails_fast(tmp_path, config, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        run_eval.run_eval(
            str(project_path("data", "eval_set_v2.jsonl")),
            str(project_path("data", "kb.md")),
            config, model="local",
            output_dir=str(tmp_path / "results"),
            judge=True,
        )
