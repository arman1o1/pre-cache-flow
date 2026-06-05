import time
import json
import asyncio
import logging
import re
from typing import List, Dict, Any, Tuple
import httpx
import pandas as pd
from tabulate import tabulate

logger = logging.getLogger("prefix_bench")

def parse_prometheus_metrics(metrics_text: str) -> Dict[str, float]:
    """Parses plain text Prometheus metrics to extract vLLM cache statistics."""
    stats = {}
    patterns = {
        "gpu_cache_hit_rate": r"vllm:gpu_prefix_cache_hit_rate\s+([\d\.]+)",
        "cpu_cache_hit_rate": r"vllm:cpu_prefix_cache_hit_rate\s+([\d\.]+)",
        "prefix_cache_hit_rate": r"vllm:prefix_cache_hit_rate\s+([\d\.]+)",
        "num_requests_waiting": r"vllm:num_requests_waiting\s+([\d\.]+)",
        "num_requests_running": r"vllm:num_requests_running\s+([\d\.]+)"
    }
    
    for key, regex in patterns.items():
        match = re.search(regex, metrics_text)
        if match:
            stats[key] = float(match.group(1))
            
    # Also support underscores instead of colons, just in case
    patterns_underscore = {
        "gpu_cache_hit_rate": r"vllm_gpu_prefix_cache_hit_rate\s+([\d\.]+)",
        "cpu_cache_hit_rate": r"vllm_cpu_prefix_cache_hit_rate\s+([\d\.]+)",
        "prefix_cache_hit_rate": r"vllm_prefix_cache_hit_rate\s+([\d\.]+)",
        "num_requests_waiting": r"vllm_num_requests_waiting\s+([\d\.]+)",
        "num_requests_running": r"vllm_num_requests_running\s+([\d\.]+)"
    }
    for key, regex in patterns_underscore.items():
        if key not in stats:
            match = re.search(regex, metrics_text)
            if match:
                stats[key] = float(match.group(1))
                
    return stats

async def fetch_vllm_metrics(vllm_url: str) -> Dict[str, float]:
    """Fetch Prometheus metrics from vLLM endpoint."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{vllm_url}/metrics", timeout=5.0)
            if resp.status_code == 200:
                return parse_prometheus_metrics(resp.text)
    except Exception as e:
        logger.warning(f"Could not fetch vLLM metrics from {vllm_url}/metrics: {e}")
    return {}

async def run_single_request(
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any]
) -> Tuple[float, float, float, int]:
    """
    Sends a request and streams the response to measure:
    - TTFT: Time to First Token (seconds)
    - ITL: Inter-Token Latency (seconds)
    - Total Latency (seconds)
    - Token count (estimated by whitespace splits or returned tokens)
    """
    start_time = time.perf_counter()
    ttft = 0.0
    total_time = 0.0
    token_times = []
    
    # Ensure streaming is requested
    payload["stream"] = True
    
    try:
        req = client.build_request("POST", url, json=payload)
        response = await client.send(req, stream=True)
        
        if response.status_code != 200:
            await response.aread()
            logger.error(f"Request failed with status {response.status_code}: {response.text}")
            return 0.0, 0.0, 0.0, 0
            
        buffer = ""
        async for chunk in response.aiter_bytes():
            chunk_time = time.perf_counter()
            buffer += chunk.decode("utf-8", errors="ignore")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_content = line[5:].strip()
                if data_content == "[DONE]":
                    break
                
                try:
                    data = json.loads(data_content)
                    choices = data.get("choices", [])
                    if not choices:
                        continue
                        
                    # Support both text and chat completions
                    choice = choices[0]
                    text = choice.get("text", "") or choice.get("delta", {}).get("content", "")
                    
                    if text:
                        if ttft == 0.0:
                            ttft = chunk_time - start_time
                        else:
                            token_times.append(chunk_time)
                except Exception:
                    pass
                    
        end_time = time.perf_counter()
        total_time = end_time - start_time
        
        # Calculate Inter-Token Latency (ITL)
        itl = 0.0
        num_tokens = len(token_times)
        if num_tokens > 1:
            diffs = [token_times[i] - token_times[i-1] for i in range(1, len(token_times))]
            itl = sum(diffs) / len(diffs) if diffs else 0.0
        elif num_tokens == 1 and ttft > 0:
            itl = end_time - token_times[0]
            
        return ttft, itl, total_time, num_tokens + 1
        
    except Exception as e:
        logger.error(f"Error executing request: {e}")
        return 0.0, 0.0, 0.0, 0

async def run_benchmark_suite(
    vllm_url: str,
    proxy_url: str,
    workload_type: str,  # "chat" or "rag"
    workload_items: List[Dict[str, Any]],
    model_name: str,
    concurrency: int = 1
) -> Dict[str, Any]:
    """Runs a workload through the baseline (direct vLLM) and optimized (proxy) configurations."""
    results = {"baseline": [], "optimized": []}
    
    # Run Baseline (direct to vLLM chat completions)
    logger.info(f"Starting Baseline benchmark for {workload_type.upper()}...")
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Pre-warm backend cache with a dummy request
        await client.post(
            f"{vllm_url}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5
            }
        )
        await asyncio.sleep(2)
        
        metrics_before = await fetch_vllm_metrics(vllm_url)
        
        # We run requests sequentially or with specified concurrency to inspect caching efficiency
        # Caching is best measured in sequence to ensure subsequent requests reuse prior cache blocks.
        for idx, item in enumerate(workload_items):
            if workload_type == "rag":
                # For baseline RAG, we construct a standard prompt without deterministic sorting or padding
                # Unoptimized RAG format
                system_prompt = "You are a helpful assistant."
                docs_text = "\n".join([f"Document: {d['text']}" for d in item["documents"]])
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Context:\n{docs_text}\n\nQuery: {item['query']}"}
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0
                }
            else:  # chat
                payload = {
                    "model": model_name,
                    "messages": [{"role": "system", "content": item["system"]}] + item["history"] + [{"role": "user", "content": item["query"]}],
                    "max_tokens": 128,
                    "temperature": 0.0
                }
                
            ttft, itl, total, tokens = await run_single_request(client, f"{vllm_url}/v1/chat/completions", payload)
            if ttft > 0:
                results["baseline"].append({"ttft": ttft, "itl": itl, "total": total, "tokens": tokens})
            logger.info(f"Baseline {idx+1}/{len(workload_items)}: TTFT={ttft:.4f}s, ITL={itl:.4f}s, Total={total:.2f}s")
            
        metrics_after = await fetch_vllm_metrics(vllm_url)
        results["baseline_metrics"] = {"before": metrics_before, "after": metrics_after}

    # Run Optimized (through Proxy server)
    logger.info(f"Starting Optimized benchmark for {workload_type.upper()}...")
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Pre-warm backend cache
        await client.post(
            f"{proxy_url}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5
            }
        )
        await asyncio.sleep(2)
        
        metrics_before_opt = await fetch_vllm_metrics(vllm_url)
        
        for idx, item in enumerate(workload_items):
            if workload_type == "rag":
                # For optimized RAG, we pass the documents explicitly in the payload to let the proxy sort and pad them
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": item["query"]}],
                    "documents": item["documents"],
                    "optimize_rag": True,
                    "enable_padding": True,
                    "max_tokens": 128,
                    "temperature": 0.0
                }
            else:  # chat
                # Standard chat completions will be intercepted and optimized by the proxy
                payload = {
                    "model": model_name,
                    "messages": [{"role": "system", "content": item["system"]}] + item["history"] + [{"role": "user", "content": item["query"]}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "enable_padding": True
                }
                
            ttft, itl, total, tokens = await run_single_request(client, f"{proxy_url}/v1/chat/completions", payload)
            if ttft > 0:
                results["optimized"].append({"ttft": ttft, "itl": itl, "total": total, "tokens": tokens})
            logger.info(f"Optimized {idx+1}/{len(workload_items)}: TTFT={ttft:.4f}s, ITL={itl:.4f}s, Total={total:.2f}s")
            
        metrics_after_opt = await fetch_vllm_metrics(vllm_url)
        results["optimized_metrics"] = {"before": metrics_before_opt, "after": metrics_after_opt}
        
    return results

def print_comparison_report(rag_results: Dict[str, Any], chat_results: Dict[str, Any]):
    """Aggregates and prints a detailed Markdown performance comparison report."""
    
    def get_summary_stats(data: List[Dict[str, float]]) -> Dict[str, float]:
        if not data:
            return {"mean_ttft": 0, "p95_ttft": 0, "mean_itl": 0, "mean_total": 0}
        df = pd.DataFrame(data)
        return {
            "mean_ttft": df["ttft"].mean(),
            "p95_ttft": df["ttft"].quantile(0.95),
            "mean_itl": df["itl"].mean(),
            "mean_total": df["total"].mean()
        }

    rag_base_stats = get_summary_stats(rag_results["baseline"])
    rag_opt_stats = get_summary_stats(rag_results["optimized"])
    
    chat_base_stats = get_summary_stats(chat_results["baseline"])
    chat_opt_stats = get_summary_stats(chat_results["optimized"])

    # Calculate improvements
    def pct_change(base, opt):
        if base == 0:
            return "0.0%"
        diff = (base - opt) / base * 100
        return f"{diff:+.1f}%" if diff < 0 else f"{diff:.1f}%"

    report_table = [
        ["RAG: Mean TTFT (s)", f"{rag_base_stats['mean_ttft']:.4f}s", f"{rag_opt_stats['mean_ttft']:.4f}s", pct_change(rag_base_stats['mean_ttft'], rag_opt_stats['mean_ttft'])],
        ["RAG: p95 TTFT (s)", f"{rag_base_stats['p95_ttft']:.4f}s", f"{rag_opt_stats['p95_ttft']:.4f}s", pct_change(rag_base_stats['p95_ttft'], rag_opt_stats['p95_ttft'])],
        ["RAG: Mean ITL (s)", f"{rag_base_stats['mean_itl']:.4f}s", f"{rag_opt_stats['mean_itl']:.4f}s", pct_change(rag_base_stats['mean_itl'], rag_opt_stats['mean_itl'])],
        ["RAG: Total Latency (s)", f"{rag_base_stats['mean_total']:.2f}s", f"{rag_opt_stats['mean_total']:.2f}s", pct_change(rag_base_stats['mean_total'], rag_opt_stats['mean_total'])],
        ["---", "---", "---", "---"],
        ["Chat: Mean TTFT (s)", f"{chat_base_stats['mean_ttft']:.4f}s", f"{chat_opt_stats['mean_ttft']:.4f}s", pct_change(chat_base_stats['mean_ttft'], chat_opt_stats['mean_ttft'])],
        ["Chat: p95 TTFT (s)", f"{chat_base_stats['p95_ttft']:.4f}s", f"{chat_opt_stats['p95_ttft']:.4f}s", pct_change(chat_base_stats['p95_ttft'], chat_opt_stats['p95_ttft'])],
        ["Chat: Mean ITL (s)", f"{chat_base_stats['mean_itl']:.4f}s", f"{chat_opt_stats['mean_itl']:.4f}s", pct_change(chat_base_stats['mean_itl'], chat_opt_stats['mean_itl'])],
        ["Chat: Total Latency (s)", f"{chat_base_stats['mean_total']:.2f}s", f"{chat_opt_stats['mean_total']:.2f}s", pct_change(chat_base_stats['mean_total'], chat_opt_stats['mean_total'])],
    ]

    print("\n" + "="*80)
    print("                      PREFIX CACHING OPTIMIZER REPORT")
    print("="*80 + "\n")
    print(tabulate(report_table, headers=["Metric", "Baseline (Direct)", "Optimized (Proxy)", "TTFT Reduction / Improvement"], tablefmt="github"))
    print("\n" + "="*80)
    
    # Print cache metrics
    def print_cache_metrics(results_dict, name):
        after = results_dict.get("optimized_metrics", {}).get("after", {})
        before = results_dict.get("optimized_metrics", {}).get("before", {})
        
        hit_rate = after.get("prefix_cache_hit_rate", after.get("gpu_cache_hit_rate", after.get("cpu_cache_hit_rate", 0.0)))
        print(f"{name} Optimized Prefix Cache Hit Rate: {hit_rate * 100:.1f}%")
        
    print_cache_metrics(rag_results, "RAG")
    print_cache_metrics(chat_results, "Chat")
    print("="*80 + "\n")
