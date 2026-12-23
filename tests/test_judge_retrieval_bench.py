"""Judge verdict parsing, few-shot retrieval and benchmark statistics."""

from lora_pipeline.evaluation.judge import a_goes_first, parse_verdict
from lora_pipeline.evaluation.retrieval import KnnRetriever
from lora_pipeline.llm_client import ChatResult
from lora_pipeline.serving.bench import max_concurrency, summarize


def test_parse_verdict_accepts_wrapped_json():
    text = 'Sure! {"best_category": "Notices", "reasoning": "r", "score_1": 5, "score_2": 2, "preferred": "1"} done'
    v = parse_verdict(text)
    assert v == {"best_category": "Notices", "reasoning": "r", "score_1": 5, "score_2": 2, "preferred": "1"}


def test_parse_verdict_infers_missing_preference():
    v = parse_verdict('{"score_1": 2, "score_2": 4}')
    assert v["preferred"] == "2"
    assert parse_verdict('{"score_1": 3, "score_2": 3, "preferred": "Response 1"}')["preferred"] == "1"


def test_parse_verdict_rejects_bad_output():
    assert parse_verdict("no json here") is None
    assert parse_verdict('{"score_1": 9, "score_2": 1}') is None  # out of range
    assert parse_verdict('{"score_1": "high"}') is None


def test_position_randomisation_is_deterministic_and_balanced():
    flips = [a_goes_first(7, f"id-{i}") for i in range(2000)]
    assert flips == [a_goes_first(7, f"id-{i}") for i in range(2000)]
    assert 0.45 < sum(flips) / len(flips) < 0.55


def test_knn_retriever_returns_most_similar_last():
    train = [
        {"input": "the borrower shall use loan proceeds for working capital", "output": "Use of Proceeds"},
        {"input": "notices shall be delivered by courier to the address below", "output": "Notices"},
        {"input": "this agreement is governed by the laws of delaware", "output": "Governing Law"},
    ]
    demos = KnnRetriever(train).demos("all notices must be delivered by courier", k=2)
    assert len(demos) == 2
    assert demos[-1].label == "Notices"


def test_bench_summary_and_max_concurrency():
    results = [ChatResult("x", latency_s=t, completion_tokens=10) for t in (1.0, 2.0, 3.0, 4.0)]
    results.append(ChatResult("", latency_s=9.0, error="boom"))
    s = summarize(results, wall_s=5.0)
    assert s["n"] == 5 and s["errors"] == 1
    assert s["p50_s"] == 2.5
    assert s["output_tokens_per_s"] == 8.0  # 40 tokens / 5 s
    levels = [
        {"concurrency": 1, "errors": 0, "p95_s": 2.0},
        {"concurrency": 4, "errors": 0, "p95_s": 8.0},
        {"concurrency": 8, "errors": 0, "p95_s": 15.0},
        {"concurrency": 16, "errors": 3, "p95_s": 9.0},
    ]
    assert max_concurrency(levels, slo_s=10.0) == 4


def test_make_batches_respects_count_and_token_budget():
    from lora_pipeline.evaluation.hf_generate import make_batches

    assert make_batches([5, 1, 3, 2, 4], batch_size=2, max_batch_tokens=None) == [[1, 3], [2, 4], [0]]
    # Five short prompts and seven 1,900-token (5-shot) prompts under a 12,000-token budget.
    batches = make_batches([400] * 5 + [1900] * 7, batch_size=16, max_batch_tokens=12_000)
    assert batches == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]
    lengths = [400] * 5 + [1900] * 7
    assert all(len(b) * max(lengths[i] for i in b) <= 12_000 for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(12))
