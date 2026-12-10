"""Synthetic workload generators for multi-turn chat and RAG prefix-cache benchmarks."""

from __future__ import annotations

import random
from typing import Any

# Synthetic document corpus for RAG simulation
SYNTHETIC_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_01_ml",
        "text": (
            "Machine Learning (ML) is a field of study in artificial intelligence concerned "
            "with the development and study of statistical algorithms that can learn from data "
            "and generalize to unseen data, enabling computers to perform tasks without "
            "explicit instructions."
        ),
    },
    {
        "id": "doc_02_dl",
        "text": (
            "Deep Learning (DL) is a subset of machine learning based on artificial neural "
            "networks with representation learning. The adjective 'deep' refers to the use of "
            "multiple layers in the network, which allow features to be extracted progressively "
            "from raw input."
        ),
    },
    {
        "id": "doc_03_transformer",
        "text": (
            "The Transformer is a deep learning model architecture introduced in 2017. It is "
            "based on self-attention mechanisms, which weigh the significance of different "
            "parts of the input data. It is primarily used in natural language processing "
            "(NLP) and computer vision."
        ),
    },
    {
        "id": "doc_04_vllm",
        "text": (
            "vLLM is a fast and easy-to-use library for LLM serving and inference. It delivers "
            "state-of-the-art throughput and latency thanks to PagedAttention, which manages "
            "KV cache memory with virtual blocks, continuous batching of requests, and prefix "
            "caching."
        ),
    },
    {
        "id": "doc_05_caching",
        "text": (
            "Prefix caching is an optimization in serving engines like vLLM where the key-value "
            "(KV) states of prompt prefixes are stored in a cache. If subsequent requests share "
            "the same prefix (such as system instructions or common context), they reuse the "
            "cached KV state."
        ),
    },
    {
        "id": "doc_06_kvcache",
        "text": (
            "The Key-Value (KV) cache is a memory allocation technique used in autoregressive "
            "transformer models to store the key and value vectors of previously computed "
            "tokens. This avoids recalculating attention states for historical tokens during "
            "generation."
        ),
    },
    {
        "id": "doc_07_quantization",
        "text": (
            "Quantization is the process of mapping continuous infinite values to a smaller set "
            "of discrete finite values. In deep learning, it refers to converting weights and "
            "activations from high-precision formats like FP32 or FP16 to low-precision formats "
            "like INT8 or INT4."
        ),
    },
    {
        "id": "doc_08_gptq",
        "text": (
            "GPTQ (Generalized Post-Training Quantization) is a post-training quantization "
            "method that compresses LLMs to 3 or 4 bits per weight. It uses an approximate "
            "second-order optimization algorithm to adjust weights and minimize activation "
            "errors on calibration sets."
        ),
    },
    {
        "id": "doc_09_prompt_eng",
        "text": (
            "Prompt engineering is the process of structuring text that can be interpreted and "
            "understood by a generative AI model. It involves designing instructions, examples, "
            "and context windows to elicit precise, correct, and stylistically appropriate "
            "responses."
        ),
    },
    {
        "id": "doc_10_evaluation",
        "text": (
            "Evaluation of LLMs involves assessing both system-level performance (like "
            "throughput, TTFT, and inter-token latency) and model accuracy. Automated "
            "benchmarks like Hellaswag, MMLU, and GSM8K test academic capabilities across "
            "language, logic, and math."
        ),
    },
]

# Chat templates for multi-turn simulation
CHAT_TOPICS: list[dict[str, Any]] = [
    {
        "system": "You are a helpful programming tutor explaining Python concepts.",
        "turns": [
            "What is a list comprehension in Python?",
            "Can you show me how to filter even numbers from a list using list comprehension?",
            "Now, how does that compare to using the map and filter functions?",
            "Which of these approaches is more memory efficient and why?",
            "Can you write a benchmark code comparing both methods?",
        ],
    },
    {
        "system": "You are an AI research scientist explaining model serving architectures.",
        "turns": [
            "How does continuous batching differ from static batching in LLM serving?",
            "What role does PagedAttention play in continuous batching?",
            "Can you explain why external memory fragmentation happens without PagedAttention?",
            "How does prefix caching build on top of PagedAttention?",
            (
                "Is prefix caching useful for multi-user chat sessions where each user "
                "has a unique history?"
            ),
        ],
    },
    {
        "system": "You are a database administrator discussing SQL optimization.",
        "turns": [
            "What is the difference between a clustered and a non-clustered index?",
            "How do indexing decisions affect write performance (INSERT/UPDATE)?",
            "What is an index scan versus an index seek, and which is preferred?",
            "How does database statistics freshness affect the query optimizer's choices?",
            "Can you show a SQL query to check index fragmentation in PostgreSQL?",
        ],
    },
]

_SAMPLE_QUERIES: list[str] = [
    "How can I serve LLMs efficiently?",
    "Explain the role of prefix caching in vLLM.",
    "What is the difference between GPTQ and quantization?",
    "Explain machine learning vs deep learning.",
    "How do transformers utilize attention mechanisms?",
    "What is the KV cache and how does it save memory?",
    "Why is model evaluation important for LLM deployment?",
    "How does prompt engineering affect generation accuracy?",
    "Explain how deep learning models are quantized.",
    "What are the main performance metrics in vLLM serving?",
]


def generate_rag_workload(
    num_queries: int = 15,
    docs_per_query: int = 3,
    overlap_pct: float = 0.6,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate a sequence of RAG queries with overlapping sets of context documents.

    Some queries retrieve the same document set in shuffled order to simulate
    retrieval engines returning varying relevance rankings.

    Args:
        num_queries: Number of queries to generate (must be >= 0).
        docs_per_query: Documents per query (1 .. len(SYNTHETIC_DOCUMENTS)).
        overlap_pct: Probability in [0.0, 1.0] of drawing from a shared core document set.
        seed: Optional RNG seed for reproducible workload generation.
    """
    if num_queries < 0:
        raise ValueError(f"num_queries must be >= 0, got {num_queries}")
    if not (1 <= docs_per_query <= len(SYNTHETIC_DOCUMENTS)):
        raise ValueError(
            f"docs_per_query must be between 1 and {len(SYNTHETIC_DOCUMENTS)}, got {docs_per_query}"
        )
    if not (0.0 <= overlap_pct <= 1.0):
        raise ValueError(f"overlap_pct must be between 0.0 and 1.0, got {overlap_pct}")

    rng = random.Random(seed)
    core_sets = [rng.sample(SYNTHETIC_DOCUMENTS, docs_per_query) for _ in range(3)]

    workload: list[dict[str, Any]] = []
    for i in range(num_queries):
        query = _SAMPLE_QUERIES[i % len(_SAMPLE_QUERIES)]

        if rng.random() < overlap_pct:
            docs = list(rng.choice(core_sets))
            rng.shuffle(docs)
        else:
            docs = rng.sample(SYNTHETIC_DOCUMENTS, docs_per_query)

        workload.append(
            {
                "query": query,
                "documents": [{"id": d["id"], "text": d["text"]} for d in docs],
            }
        )

    return workload


def generate_chat_workload() -> list[dict[str, Any]]:
    """Generate multi-turn chat sessions for prefix-cache benchmarking."""
    workload: list[dict[str, Any]] = []
    for topic_idx, topic in enumerate(CHAT_TOPICS):
        system_prompt: str = topic["system"]
        turns: list[str] = topic["turns"]

        history: list[dict[str, str]] = []
        for turn_idx, user_query in enumerate(turns):
            workload.append(
                {
                    "session_id": f"chat_session_{topic_idx}",
                    "turn": turn_idx,
                    "system": system_prompt,
                    "history": list(history),
                    "query": user_query,
                }
            )
            history.append({"role": "user", "content": user_query})
            history.append(
                {
                    "role": "assistant",
                    "content": f"Here is the simulated answer for turn {turn_idx}.",
                }
            )

    return workload
