"""Prefix Caching Optimizer for Multi-Turn Chat and RAG on vLLM."""

from __future__ import annotations

from prefix_optimizer.benchmark import (
    format_comparison_report,
    parse_prometheus_metrics,
    print_comparison_report,
    run_benchmark_suite,
)
from prefix_optimizer.mock_vllm import PrefixCacheSimulator, create_mock_vllm_app
from prefix_optimizer.optimizer import PrefixOptimizer, TokenizerProtocol
from prefix_optimizer.proxy import create_proxy_app
from prefix_optimizer.simulator import generate_chat_workload, generate_rag_workload

__version__ = "0.2.0"

__all__ = [
    "PrefixCacheSimulator",
    "PrefixOptimizer",
    "TokenizerProtocol",
    "__version__",
    "create_mock_vllm_app",
    "create_proxy_app",
    "format_comparison_report",
    "generate_chat_workload",
    "generate_rag_workload",
    "parse_prometheus_metrics",
    "print_comparison_report",
    "run_benchmark_suite",
]
