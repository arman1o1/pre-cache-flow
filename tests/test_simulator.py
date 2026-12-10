from __future__ import annotations

import pytest

from prefix_optimizer.simulator import (
    CHAT_TOPICS,
    SYNTHETIC_DOCUMENTS,
    generate_chat_workload,
    generate_rag_workload,
)


def test_generate_rag_workload_reproducible_with_seed() -> None:
    w1 = generate_rag_workload(num_queries=10, docs_per_query=3, overlap_pct=0.7, seed=123)
    w2 = generate_rag_workload(num_queries=10, docs_per_query=3, overlap_pct=0.7, seed=123)
    assert w1 == w2
    assert len(w1) == 10
    assert all(len(item["documents"]) == 3 for item in w1)


def test_generate_rag_workload_validation() -> None:
    with pytest.raises(ValueError, match="num_queries"):
        generate_rag_workload(num_queries=-1)
    with pytest.raises(ValueError, match="docs_per_query"):
        generate_rag_workload(docs_per_query=0)
    with pytest.raises(ValueError, match="docs_per_query"):
        generate_rag_workload(docs_per_query=len(SYNTHETIC_DOCUMENTS) + 1)
    with pytest.raises(ValueError, match="overlap_pct"):
        generate_rag_workload(overlap_pct=1.5)


def test_generate_chat_workload_accumulates_history() -> None:
    workload = generate_chat_workload()
    expected_total = sum(len(topic["turns"]) for topic in CHAT_TOPICS)
    assert len(workload) == expected_total
    first_turn = workload[0]
    second_turn = workload[1]
    assert first_turn["turn"] == 0
    assert first_turn["history"] == []
    assert second_turn["turn"] == 1
    assert len(second_turn["history"]) == 2
    assert second_turn["history"][0]["role"] == "user"
    assert second_turn["history"][1]["role"] == "assistant"
