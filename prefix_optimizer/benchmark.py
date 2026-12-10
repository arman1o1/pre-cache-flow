"""Timing harness, Prometheus metrics parser, and comparison report formatter."""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import math
import re
import statistics
import time
from collections.abc import Sequence
from typing import Any

import httpx
from tabulate import tabulate

logger = logging.getLogger("prefix_bench")

_NUMBER_PATTERN = r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
_LABELS_PATTERN = r'(?:\s*\{(?:[^}"\\]|"(?:\\.|[^"\\])*")*\})?'


def _extract_sse_token_text(line: str) -> tuple[bool, str]:
    """Return ``(is_done, token_text)`` for a single SSE line."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return False, ""

    data_content = stripped[5:].strip()
    if data_content == "[DONE]":
        return True, ""

    try:
        data = json.loads(data_content)
        choices = data.get("choices", [])
        if not choices:
            return False, ""
        choice = choices[0]
        delta = choice.get("delta")
        delta_content = delta.get("content", "") if isinstance(delta, dict) else ""
        text = choice.get("text", "") or delta_content or ""
        return False, str(text)
    except Exception:
        return False, ""


_METRIC_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gpu_cache_hit_rate", ("vllm:gpu_prefix_cache_hit_rate", "vllm_gpu_prefix_cache_hit_rate")),
    ("cpu_cache_hit_rate", ("vllm:cpu_prefix_cache_hit_rate", "vllm_cpu_prefix_cache_hit_rate")),
    ("prefix_cache_hit_rate", ("vllm:prefix_cache_hit_rate", "vllm_prefix_cache_hit_rate")),
    ("num_requests_waiting", ("vllm:num_requests_waiting", "vllm_num_requests_waiting")),
    ("num_requests_running", ("vllm:num_requests_running", "vllm_num_requests_running")),
)


def parse_prometheus_metrics(metrics_text: str) -> dict[str, float]:
    """Parse plain-text Prometheus exposition output for vLLM prefix-cache metrics.

    Supports both colon (``vllm:...``) and underscore (``vllm_...``) metric names,
    optional Prometheus label blocks (``{model_name="..."}``), and scientific notation.
    """
    stats: dict[str, float] = {}
    for key, metric_names in _METRIC_SPECS:
        for metric_name in metric_names:
            pattern = (
                rf"(?m)^{re.escape(metric_name)}{_LABELS_PATTERN}\s+{_NUMBER_PATTERN}(?=\s|$|#)"
            )
            match = re.search(pattern, metrics_text)
            if match:
                value = float(match.group(1))
                if math.isfinite(value):
                    stats[key] = value
                break
    return stats


async def fetch_vllm_metrics(
    vllm_url: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, float]:
    """Fetch and parse Prometheus metrics from a vLLM ``/metrics`` endpoint."""
    url = f"{vllm_url.rstrip('/')}/metrics"
    try:
        if client is not None:
            resp = await client.get(url, timeout=5.0)
            if resp.status_code == 200:
                return parse_prometheus_metrics(resp.text)
            return {}
        async with httpx.AsyncClient() as owned_client:
            resp = await owned_client.get(url, timeout=5.0)
            if resp.status_code == 200:
                return parse_prometheus_metrics(resp.text)
    except Exception as exc:
        logger.warning("Could not fetch vLLM metrics from %s: %s", url, exc)
    return {}


async def run_single_request(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> tuple[float, float, float, int]:
    """Send a streaming completion request and measure TTFT, ITL, total latency, and chunks.

    Returns:
        Tuple of ``(ttft_seconds, mean_itl_seconds, total_seconds, token_chunks_received)``.
    """
    start_time = time.perf_counter()
    ttft = 0.0
    token_times: list[float] = []

    request_payload = {**payload, "stream": True}

    response: httpx.Response | None = None
    try:
        req = client.build_request("POST", url, json=request_payload)
        response = await client.send(req, stream=True)

        if response.status_code != 200:
            await response.aread()
            logger.error("Request failed with status %d: %s", response.status_code, response.text)
            return 0.0, 0.0, 0.0, 0

        decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        buffer = ""
        done = False
        last_chunk_time = start_time
        async for chunk in response.aiter_bytes():
            last_chunk_time = time.perf_counter()
            buffer += decoder.decode(chunk, final=False)
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                is_done, text = _extract_sse_token_text(line)
                if is_done:
                    done = True
                    break
                if text:
                    if not token_times:
                        ttft = last_chunk_time - start_time
                    token_times.append(last_chunk_time)
            if done:
                break

        if not done:
            buffer += decoder.decode(b"", final=True)
            if buffer.strip():
                _, text = _extract_sse_token_text(buffer)
                if text:
                    if not token_times:
                        ttft = last_chunk_time - start_time
                    token_times.append(last_chunk_time)

        end_time = time.perf_counter()
        total_time = end_time - start_time

        num_tokens = len(token_times)
        if num_tokens >= 2:
            diffs = [token_times[i] - token_times[i - 1] for i in range(1, num_tokens)]
            itl = statistics.fmean(diffs)
        else:
            itl = 0.0

        return ttft, itl, total_time, num_tokens

    except Exception as exc:
        logger.error("Error executing request: %s", exc)
        return 0.0, 0.0, 0.0, 0
    finally:
        if response is not None:
            await response.aclose()


async def run_benchmark_suite(
    vllm_url: str,
    proxy_url: str,
    workload_type: str,
    workload_items: Sequence[dict[str, Any]],
    model_name: str,
    concurrency: int = 1,
    *,
    warmup_delay: float = 0.5,
    vllm_client: httpx.AsyncClient | None = None,
    proxy_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run a workload through baseline (direct vLLM) and optimized (proxy) paths."""
    if workload_type not in ("rag", "chat"):
        raise ValueError(f"workload_type must be 'rag' or 'chat', got {workload_type!r}")
    _ = concurrency  # Reserved for future concurrent batching benchmarks
    vllm_base = vllm_url.rstrip("/")
    proxy_base = proxy_url.rstrip("/")
    results: dict[str, Any] = {"baseline": [], "optimized": []}

    owns_vllm_client = vllm_client is None
    owns_proxy_client = proxy_client is None
    active_vllm: httpx.AsyncClient | None = vllm_client
    active_proxy: httpx.AsyncClient | None = proxy_client

    try:
        if active_vllm is None:
            active_vllm = httpx.AsyncClient(timeout=60.0)
        if active_proxy is None:
            active_proxy = httpx.AsyncClient(timeout=60.0)

        # 1. Baseline (direct to vLLM chat completions)
        logger.info("Starting Baseline benchmark for %s...", workload_type.upper())
        warmup_base = await active_vllm.post(
            f"{vllm_base}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
            },
        )
        if warmup_base.status_code >= 400:
            logger.warning("Baseline warmup returned status %d.", warmup_base.status_code)
        if warmup_delay > 0:
            await asyncio.sleep(warmup_delay)

        metrics_before = await fetch_vllm_metrics(vllm_base, client=active_vllm)

        for idx, item in enumerate(workload_items):
            if workload_type == "rag":
                system_prompt = "You are a helpful assistant."
                docs_text = "\n".join(f"Document: {d['text']}" for d in item["documents"])
                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": f"Context:\n{docs_text}\n\nQuery: {item['query']}",
                        },
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                }
            else:
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": item["system"]},
                        *item["history"],
                        {"role": "user", "content": item["query"]},
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                }

            ttft, itl, total, tokens = await run_single_request(
                active_vllm, f"{vllm_base}/v1/chat/completions", payload
            )
            if ttft > 0:
                results["baseline"].append(
                    {"ttft": ttft, "itl": itl, "total": total, "tokens": tokens}
                )
            logger.info(
                "Baseline %d/%d: TTFT=%.4fs, ITL=%.4fs, Total=%.2fs",
                idx + 1,
                len(workload_items),
                ttft,
                itl,
                total,
            )

        metrics_after = await fetch_vllm_metrics(vllm_base, client=active_vllm)
        results["baseline_metrics"] = {"before": metrics_before, "after": metrics_after}

        # 2. Optimized (through Proxy server)
        logger.info("Starting Optimized benchmark for %s...", workload_type.upper())
        warmup_opt = await active_proxy.post(
            f"{proxy_base}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
            },
        )
        if warmup_opt.status_code >= 400:
            logger.warning("Optimized warmup returned status %d.", warmup_opt.status_code)
        if warmup_delay > 0:
            await asyncio.sleep(warmup_delay)

        metrics_before_opt = await fetch_vllm_metrics(vllm_base, client=active_vllm)

        for idx, item in enumerate(workload_items):
            if workload_type == "rag":
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": item["query"]}],
                    "documents": item["documents"],
                    "optimize_rag": True,
                    "enable_padding": True,
                    "max_tokens": 128,
                    "temperature": 0.0,
                }
            else:
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": item["system"]},
                        *item["history"],
                        {"role": "user", "content": item["query"]},
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "enable_padding": True,
                }

            ttft, itl, total, tokens = await run_single_request(
                active_proxy, f"{proxy_base}/v1/chat/completions", payload
            )
            if ttft > 0:
                results["optimized"].append(
                    {"ttft": ttft, "itl": itl, "total": total, "tokens": tokens}
                )
            logger.info(
                "Optimized %d/%d: TTFT=%.4fs, ITL=%.4fs, Total=%.2fs",
                idx + 1,
                len(workload_items),
                ttft,
                itl,
                total,
            )

        metrics_after_opt = await fetch_vllm_metrics(vllm_base, client=active_vllm)
        results["optimized_metrics"] = {"before": metrics_before_opt, "after": metrics_after_opt}
    finally:
        if owns_vllm_client and active_vllm is not None:
            await active_vllm.aclose()
        if owns_proxy_client and active_proxy is not None:
            await active_proxy.aclose()

    return results


def _percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile ``q`` (in [0, 1]) without NumPy/Pandas."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    fraction = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_latency_records(data: Sequence[dict[str, float]]) -> dict[str, float]:
    """Compute mean TTFT, p95 TTFT, mean ITL, and mean total latency."""
    if not data:
        return {"mean_ttft": 0.0, "p95_ttft": 0.0, "mean_itl": 0.0, "mean_total": 0.0}
    ttfts = [float(d["ttft"]) for d in data]
    itls = [float(d["itl"]) for d in data]
    totals = [float(d["total"]) for d in data]
    return {
        "mean_ttft": statistics.fmean(ttfts),
        "p95_ttft": _percentile(ttfts, 0.95),
        "mean_itl": statistics.fmean(itls),
        "mean_total": statistics.fmean(totals),
    }


def _pct_improvement(base: float, opt: float) -> str:
    if base == 0:
        return "0.0%"
    diff = (base - opt) / base * 100.0
    return f"{diff:+.1f}%"


def format_comparison_report(
    rag_results: dict[str, Any],
    chat_results: dict[str, Any],
) -> str:
    """Format a Markdown performance comparison report for RAG and multi-turn chat."""
    rag_base = summarize_latency_records(rag_results.get("baseline", []))
    rag_opt = summarize_latency_records(rag_results.get("optimized", []))
    chat_base = summarize_latency_records(chat_results.get("baseline", []))
    chat_opt = summarize_latency_records(chat_results.get("optimized", []))

    report_table = [
        [
            "RAG: Mean TTFT (s)",
            f"{rag_base['mean_ttft']:.4f}s",
            f"{rag_opt['mean_ttft']:.4f}s",
            _pct_improvement(rag_base["mean_ttft"], rag_opt["mean_ttft"]),
        ],
        [
            "RAG: p95 TTFT (s)",
            f"{rag_base['p95_ttft']:.4f}s",
            f"{rag_opt['p95_ttft']:.4f}s",
            _pct_improvement(rag_base["p95_ttft"], rag_opt["p95_ttft"]),
        ],
        [
            "RAG: Mean ITL (s)",
            f"{rag_base['mean_itl']:.4f}s",
            f"{rag_opt['mean_itl']:.4f}s",
            _pct_improvement(rag_base["mean_itl"], rag_opt["mean_itl"]),
        ],
        [
            "RAG: Total Latency (s)",
            f"{rag_base['mean_total']:.2f}s",
            f"{rag_opt['mean_total']:.2f}s",
            _pct_improvement(rag_base["mean_total"], rag_opt["mean_total"]),
        ],
        ["---", "---", "---", "---"],
        [
            "Chat: Mean TTFT (s)",
            f"{chat_base['mean_ttft']:.4f}s",
            f"{chat_opt['mean_ttft']:.4f}s",
            _pct_improvement(chat_base["mean_ttft"], chat_opt["mean_ttft"]),
        ],
        [
            "Chat: p95 TTFT (s)",
            f"{chat_base['p95_ttft']:.4f}s",
            f"{chat_opt['p95_ttft']:.4f}s",
            _pct_improvement(chat_base["p95_ttft"], chat_opt["p95_ttft"]),
        ],
        [
            "Chat: Mean ITL (s)",
            f"{chat_base['mean_itl']:.4f}s",
            f"{chat_opt['mean_itl']:.4f}s",
            _pct_improvement(chat_base["mean_itl"], chat_opt["mean_itl"]),
        ],
        [
            "Chat: Total Latency (s)",
            f"{chat_base['mean_total']:.2f}s",
            f"{chat_opt['mean_total']:.2f}s",
            _pct_improvement(chat_base["mean_total"], chat_opt["mean_total"]),
        ],
    ]

    def _hit_rate_line(results_dict: dict[str, Any], name: str) -> str:
        after = results_dict.get("optimized_metrics", {}).get("after", {})
        hit_rate = after.get(
            "prefix_cache_hit_rate",
            after.get("gpu_cache_hit_rate", after.get("cpu_cache_hit_rate", 0.0)),
        )
        return f"{name} Optimized Prefix Cache Hit Rate: {hit_rate * 100:.1f}%"

    table_str = tabulate(
        report_table,
        headers=["Metric", "Baseline (Direct)", "Optimized (Proxy)", "Improvement"],
        tablefmt="github",
    )
    divider = "=" * 80
    return "\n".join(
        [
            "",
            divider,
            "                      PREFIX CACHING OPTIMIZER REPORT",
            divider,
            "",
            table_str,
            "",
            divider,
            _hit_rate_line(rag_results, "RAG"),
            _hit_rate_line(chat_results, "Chat"),
            divider,
            "",
        ]
    )


def print_comparison_report(rag_results: dict[str, Any], chat_results: dict[str, Any]) -> None:
    """Print the formatted Markdown performance comparison report to stdout."""
    print(format_comparison_report(rag_results, chat_results))
