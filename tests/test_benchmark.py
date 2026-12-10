from __future__ import annotations

import asyncio

import httpx
import pytest

from prefix_optimizer.benchmark import (
    format_comparison_report,
    parse_prometheus_metrics,
    run_benchmark_suite,
    run_single_request,
    summarize_latency_records,
)
from prefix_optimizer.mock_vllm import create_mock_vllm_app
from prefix_optimizer.proxy import create_proxy_app
from prefix_optimizer.simulator import generate_rag_workload
from tests.conftest import asgi_transport


def test_parse_prometheus_metrics_supports_labels_and_scientific_notation() -> None:
    metrics_text = """
# HELP vllm:gpu_prefix_cache_hit_rate GPU prefix cache hit rate
# TYPE vllm:gpu_prefix_cache_hit_rate gauge
vllm:gpu_prefix_cache_hit_rate{model_name="Qwen/Qwen3.5-0.8B",route="/a/{b}"} 0.875
vllm_cpu_prefix_cache_hit_rate {engine="0"} 1.25e-1
vllm:num_requests_running{engine="0"} 3.
vllm:num_requests_waiting 1e999
"""
    parsed = parse_prometheus_metrics(metrics_text)
    assert parsed["gpu_cache_hit_rate"] == pytest.approx(0.875)
    assert parsed["cpu_cache_hit_rate"] == pytest.approx(0.125)
    assert parsed["num_requests_running"] == pytest.approx(3.0)
    assert "num_requests_waiting" not in parsed


def test_run_single_request_does_not_mutate_payload_and_counts_tokens() -> None:
    async def _run() -> None:
        mock_app = create_mock_vllm_app(
            block_size=8, miss_ttft=0.005, hit_ttft=0.001, itl=0.001, jitter=0.0
        )
        payload = {
            "model": "test",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": False,
        }
        async with httpx.AsyncClient(
            transport=asgi_transport(mock_app), base_url="http://mock"
        ) as client:
            ttft, itl, total, tokens = await run_single_request(
                client, "http://mock/v1/chat/completions", payload
            )
            assert payload["stream"] is False
            assert ttft > 0.0
            assert itl >= 0.0
            assert total >= ttft
            assert tokens > 1

    asyncio.run(_run())


def test_summarize_latency_records_and_report_formatting() -> None:
    records = [
        {"ttft": 0.1, "itl": 0.01, "total": 0.5},
        {"ttft": 0.2, "itl": 0.01, "total": 0.6},
        {"ttft": 0.3, "itl": 0.01, "total": 0.7},
    ]
    summary = summarize_latency_records(records)
    assert summary["mean_ttft"] == pytest.approx(0.2)
    assert summary["p95_ttft"] == pytest.approx(0.29)

    report = format_comparison_report(
        {
            "baseline": records,
            "optimized": [{"ttft": 0.05, "itl": 0.01, "total": 0.3}],
            "optimized_metrics": {"after": {"prefix_cache_hit_rate": 0.75}},
        },
        {
            "baseline": records,
            "optimized": [{"ttft": 0.04, "itl": 0.01, "total": 0.25}],
            "optimized_metrics": {"after": {"prefix_cache_hit_rate": 0.85}},
        },
    )
    assert "PREFIX CACHING OPTIMIZER REPORT" in report
    assert "RAG Optimized Prefix Cache Hit Rate: 75.0%" in report
    assert "Chat Optimized Prefix Cache Hit Rate: 85.0%" in report


def test_end_to_end_benchmark_suite_in_process() -> None:
    async def _run() -> None:
        mock_app = create_mock_vllm_app(
            block_size=8, miss_ttft=0.002, hit_ttft=0.0005, itl=0.0, jitter=0.0, seed=7
        )
        vllm_client = httpx.AsyncClient(transport=asgi_transport(mock_app), base_url="http://mock")
        proxy_app = create_proxy_app(
            backend_url="http://mock",
            tokenizer_model="",
            default_block_size=8,
            http_client=vllm_client,
        )
        proxy_client = httpx.AsyncClient(
            transport=asgi_transport(proxy_app), base_url="http://proxy"
        )

        workload = generate_rag_workload(num_queries=4, docs_per_query=2, overlap_pct=1.0, seed=42)
        async with vllm_client, proxy_client:
            results = await run_benchmark_suite(
                vllm_url="http://mock",
                proxy_url="http://proxy",
                workload_type="rag",
                workload_items=workload,
                model_name="mock-model",
                warmup_delay=0.0,
                vllm_client=vllm_client,
                proxy_client=proxy_client,
            )
            assert len(results["baseline"]) == 4
            assert len(results["optimized"]) == 4
            assert "prefix_cache_hit_rate" in results["optimized_metrics"]["after"]

    asyncio.run(_run())


def test_run_single_request_measures_incremental_itl_accurately() -> None:
    class DelayedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            chunks = [
                b'data: {"choices": [{"delta": {"content": "one "}}]}\n\n',
                b'data: {"choices": [{"delta": {"content": "two "}}]}\n\n',
                b'data: {"choices": [{"delta": {"content": "three"}}], "finish_reason": "stop"}'
                b"\n\n",
                b"data: [DONE]\n\n",
            ]
            for chunk in chunks:
                await asyncio.sleep(0.01)
                yield chunk

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=DelayedSSEStream())

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            ttft, itl, total, tokens = await run_single_request(
                client, "http://mock/v1/chat/completions", {"model": "m", "messages": []}
            )
            assert tokens == 3
            assert ttft >= 0.008
            assert itl >= 0.008
            assert total >= ttft + itl

    asyncio.run(_run())


def test_run_single_request_handles_split_utf8_null_delta_and_eof() -> None:
    class EdgeSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            yield b'data: {"choices": [{"delta": null, "text": "\xe2\x82'
            yield b'\xac"}]}\n\ndata: {"choices": [{"delta": {"content": "ok"}}]}'

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=EdgeSSEStream())

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            ttft, _itl, total, tokens = await run_single_request(
                client, "http://mock/v1/chat/completions", {"model": "m", "messages": []}
            )
            assert tokens == 2
            assert ttft >= 0.0
            assert total >= ttft

    asyncio.run(_run())


def test_run_benchmark_suite_rejects_invalid_workload_type() -> None:
    async def _run() -> None:
        with pytest.raises(ValueError, match="workload_type"):
            await run_benchmark_suite(
                vllm_url="http://mock",
                proxy_url="http://proxy",
                workload_type="invalid",
                workload_items=[],
                model_name="m",
            )

    asyncio.run(_run())
