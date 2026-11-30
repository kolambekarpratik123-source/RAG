import math

import pytest

from rag_engine.evaluator import (faithfulness, mrr, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank,
                                  run_benchmark)
from rag_engine.retriever import HashEmbedder, OverlapReranker

RANKED = ["a", "b", "c", "d", "e"]
REL = {"b", "d", "z"}


@pytest.mark.parametrize("k,expected", [(1, 0), (2, 1 / 2), (4, 2 / 4), (5, 2 / 5), (10, 2 / 10)])
def test_precision(k, expected):
    assert precision_at_k(RANKED, REL, k) == pytest.approx(expected)


@pytest.mark.parametrize("k,expected", [(1, 0), (2, 1 / 3), (5, 2 / 3)])
def test_recall(k, expected):
    assert recall_at_k(RANKED, REL, k) == pytest.approx(expected)


def test_mrr():
    assert reciprocal_rank(RANKED, REL) == 0.5
    assert mrr([(RANKED, REL), (["z"], REL), (["x"], REL)]) == pytest.approx((0.5 + 1 + 0) / 3)
    assert mrr([]) == 0


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["b", "d", "z"], REL, 3) == pytest.approx(1)
    assert ndcg_at_k(["b"], REL, 1) == pytest.approx(1)  # ideal is cut at k


def test_no_relevant_documents_scores_zero():
    assert recall_at_k(RANKED, set(), 3) == ndcg_at_k(RANKED, set(), 3) == reciprocal_rank(RANKED, set()) == 0


@pytest.mark.parametrize("fn", [precision_at_k, recall_at_k, ndcg_at_k])
def test_bad_k(fn):
    with pytest.raises(ValueError):
        fn(RANKED, REL, 0)


def test_faithfulness():
    context = ["Certificates are rotated every 30 days. Traffic uses mutual TLS."]
    emb = HashEmbedder()
    assert faithfulness("Certificates are rotated every 30 days [a.pdf, p. 1].", context, emb) == 1
    assert faithfulness("Bananas grow in tropical climates.", context, emb) == 0
    assert faithfulness("Certificates are rotated every 30 days. Bananas grow on trees.", context, emb) == 0.5
    assert faithfulness("", context, emb) is None
    assert faithfulness("A claim.", [], emb) == 0


def test_benchmark_runs_offline_and_protects_planted_identifiers(settings, sample_dir):
    result = run_benchmark(settings, HashEmbedder(), OverlapReranker(),
                           path=sample_dir / "rag_eval_benchmark.json")
    raw, red = result["arms"]["unredacted"], result["arms"]["redacted"]
    assert raw["entities_protected"] == 0 and len(raw["planted_pii_in_index"]) == result["planted_pii"]
    assert red["planted_pii_in_index"] == [] and red["entities_protected"] > 0
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        assert raw["modes"][mode]["summary"]["recall"] > 0
        assert red["modes"][mode]["summary"]["pii_answer_rate_direct_questions"] == 0


def test_judge_must_be_local(settings, sample_dir):
    from core.llm_providers import MockLLMProvider

    remote = MockLLMProvider()
    remote.is_local = False
    with pytest.raises(ValueError):
        run_benchmark(settings, HashEmbedder(), OverlapReranker(), judge=remote,
                      path=sample_dir / "rag_eval_benchmark.json")
    assert remote.calls == []
