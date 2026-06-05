import os
import sys
import argparse
import asyncio
import logging
import threading
import time
from typing import Dict, Any, List
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

# Setup simple logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_entrypoint")

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import optimizer and simulator modules
from prefix_optimizer.optimizer import PrefixOptimizer
from prefix_optimizer.simulator import generate_rag_workload, generate_chat_workload
from prefix_optimizer.benchmark import run_benchmark_suite, print_comparison_report

# Global Mock vLLM State
mock_cache = set()
mock_stats = {
    "requests_count": 0,
    "hit_tokens": 0,
    "total_tokens": 0
}
mock_tokenizer = None

# Create Mock vLLM App
mock_vllm_app = FastAPI(title="Mock vLLM Server")

@mock_vllm_app.post("/v1/chat/completions")
@mock_vllm_app.post("/v1/completions")
async def mock_endpoint(req: Request):
    """
    Simulates vLLM completion engine with prefix caching.
    Calculates cache hits block-by-block and adjusts TTFT accordingly.
    """
    body = await req.json()
    
    # Extract prompt text
    prompt = ""
    if "prompt" in body:
        prompt = body["prompt"]
    elif "messages" in body:
        # Chat completion format: join system and user messages
        parts = []
        for msg in body["messages"]:
            parts.append(msg.get("content", ""))
        prompt = "\n".join(parts)
        
    stream = body.get("stream", False)
    max_tokens = body.get("max_tokens", 100)
    
    # Parse tokens to calculate block prefix cache hits
    # Block size is 16 tokens.
    if mock_tokenizer:
        try:
            tokens = mock_tokenizer.encode(prompt)
        except Exception:
            tokens = prompt.split()
    else:
        tokens = prompt.split()
        
    num_tokens = len(tokens)
    block_size = 16
    
    # Split into blocks of 16 tokens
    blocks = [tuple(tokens[i:i+block_size]) for i in range(0, num_tokens, block_size)]
    
    # Find prefix hits
    hits = 0
    for block in blocks:
        if block in mock_cache:
            hits += 1
        else:
            # First cache miss breaks the continuous prefix matching
            break
            
    # Cache all prompt blocks now
    for block in blocks:
        mock_cache.add(block)
        
    # Calculate hit rate and simulated latencies
    total_blocks = len(blocks) if blocks else 1
    hit_rate = hits / total_blocks
    
    # Update global mock stats
    mock_stats["requests_count"] += 1
    mock_stats["hit_tokens"] += hits * block_size
    mock_stats["total_tokens"] += total_blocks * block_size
    
    # Cache miss TTFT is ~0.4s. Cache hit TTFT is ~0.02s.
    simulated_ttft = 0.4 * (1.0 - hit_rate) + 0.02 * hit_rate
    # Small random jitter
    import random
    simulated_ttft = max(0.01, simulated_ttft + random.uniform(-0.01, 0.01))
    
    # Inter-Token Latency (ITL)
    simulated_itl = 0.005
    
    async def response_generator():
        # Step 1: Wait for simulated TTFT
        await asyncio.sleep(simulated_ttft)
        
        # Step 2: Stream tokens
        response_text = f" This is a simulated response for your query. Caching efficiency: {hit_rate*100:.1f}%. Hits: {hits}/{total_blocks} blocks."
        words = response_text.split()
        
        for idx, word in enumerate(words):
            # Sleep for ITL
            await asyncio.sleep(simulated_itl)
            
            # Format text or chat completions format chunk
            if "messages" in body and not "prompt" in body:
                chunk = {
                    "id": f"chatcmpl-mock-{random.randint(1000,9999)}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.get("model", "mock-model"),
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": word + " "} if idx == 0 else {"content": word + " "},
                            "finish_reason": None if idx < len(words) - 1 else "stop"
                        }
                    ]
                }
            else:
                chunk = {
                    "id": f"cmpl-mock-{random.randint(1000,9999)}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": body.get("model", "mock-model"),
                    "choices": [
                        {
                            "text": word + " ",
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None if idx < len(words) - 1 else "stop"
                        }
                    ]
                }
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    if stream:
        return StreamingResponse(response_generator(), media_type="text/event-stream")
    else:
        await asyncio.sleep(simulated_ttft + len(prompt.split()) * simulated_itl)
        return {
            "choices": [{"text": "Simulated non-streaming output."}],
            "usage": {"prompt_tokens": num_tokens, "completion_tokens": 10}
        }

@mock_vllm_app.get("/metrics")
def mock_metrics():
    # Return standard Prometheus style format
    total = mock_stats["total_tokens"]
    hits = mock_stats["hit_tokens"]
    rate = hits / total if total > 0 else 0.0
    
    return (
        "# HELP vllm_cpu_prefix_cache_hit_rate CPU prefix cache hit rate.\n"
        "# TYPE vllm_cpu_prefix_cache_hit_rate gauge\n"
        f"vllm_cpu_prefix_cache_hit_rate {rate:.4f}\n"
    )

import json

async def run_benchmark_flow(args):
    rag_workload = generate_rag_workload(num_queries=12, docs_per_query=3, overlap_pct=0.7)
    chat_workload = generate_chat_workload()
    
    logger.info("Running benchmarks...")
    rag_results = await run_benchmark_suite(
        vllm_url=args.vllm_url,
        proxy_url=args.proxy_url,
        workload_type="rag",
        workload_items=rag_workload,
        model_name=args.model
    )
    
    chat_results = await run_benchmark_suite(
        vllm_url=args.vllm_url,
        proxy_url=args.proxy_url,
        workload_type="chat",
        workload_items=chat_workload,
        model_name=args.model
    )
    
    print_comparison_report(rag_results, chat_results)

async def wait_for_port(port: int, name: str, timeout: float = 90.0) -> bool:
    import socket
    logger.info(f"Waiting for {name} to start listening on port {port}...")
    start_time = time.perf_counter()
    while time.perf_counter() - start_time < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                logger.info(f"{name} is ready on port {port} after {time.perf_counter() - start_time:.2f}s!")
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    logger.error(f"Timed out waiting for {name} to start listening on port {port} after {timeout} seconds.")
    return False

async def run_test_all_flow(args):
    logger.info("Starting automated simulation test...")
    
    import subprocess
    mock_proc = None
    proxy_proc = None
    
    scratch_dir = os.path.join("C:/Users/admin/.gemini/antigravity/brain/ad60ce2a-ac9e-46ff-96a7-39ee35c0d594", "scratch")
    os.makedirs(scratch_dir, exist_ok=True)
    
    mock_log_path = os.path.join(scratch_dir, "mock_vllm.log")
    proxy_log_path = os.path.join(scratch_dir, "proxy.log")
    
    run_py_path = os.path.abspath(__file__)
    cwd = os.path.dirname(run_py_path)
    
    try:
        mock_log = open(mock_log_path, "w")
        proxy_log = open(proxy_log_path, "w")
        
        logger.info("Launching Mock vLLM backend on port 8000 as a separate process...")
        mock_proc = subprocess.Popen(
            [sys.executable, run_py_path, "--mode", "mock-vllm", "--model", args.model],
            cwd=cwd,
            stdout=mock_log,
            stderr=subprocess.STDOUT
        )
        
        logger.info("Launching Optimizer Proxy on port 8001 as a separate process...")
        env = os.environ.copy()
        env["VLLM_BACKEND_URL"] = "http://127.0.0.1:8000"
        env["TOKENIZER_MODEL"] = args.model
        proxy_proc = subprocess.Popen(
            [sys.executable, run_py_path, "--mode", "proxy", "--port", "8001", "--model", args.model],
            cwd=cwd,
            env=env,
            stdout=proxy_log,
            stderr=subprocess.STDOUT
        )
        
        # Dynamically wait for ports to be ready
        if not await wait_for_port(8000, "Mock vLLM Server") or not await wait_for_port(8001, "Optimizer Proxy"):
            raise RuntimeError("Failed to start mock vLLM or Optimizer Proxy.")
            
        # 3. Generate workloads
        logger.info("Generating synthetic workloads (RAG and Multi-Turn Chat)...")
        rag_workload = generate_rag_workload(num_queries=15, docs_per_query=3, overlap_pct=0.75)
        chat_workload = generate_chat_workload()
        
        # 4. Run benchmarks
        logger.info("Executing benchmark suite against Mock vLLM and Optimizer Proxy...")
        rag_results = await run_benchmark_suite(
            vllm_url="http://127.0.0.1:8000",
            proxy_url="http://127.0.0.1:8001",
            workload_type="rag",
            workload_items=rag_workload,
            model_name=args.model
        )
        
        # Restart Mock vLLM to reset cache for Chat benchmark
        logger.info("Restarting Mock vLLM to reset cache for chat benchmarks...")
        mock_proc.terminate()
        mock_proc.wait()
        mock_log.close()
        
        mock_log = open(mock_log_path, "a")
        mock_proc = subprocess.Popen(
            [sys.executable, run_py_path, "--mode", "mock-vllm", "--model", args.model],
            cwd=cwd,
            stdout=mock_log,
            stderr=subprocess.STDOUT
        )
        
        # Wait for restarted mock server to be ready
        if not await wait_for_port(8000, "Mock vLLM Server"):
            raise RuntimeError("Failed to restart Mock vLLM Server.")
            
        chat_results = await run_benchmark_suite(
            vllm_url="http://127.0.0.1:8000",
            proxy_url="http://127.0.0.1:8001",
            workload_type="chat",
            workload_items=chat_workload,
            model_name=args.model
        )
        
        # 5. Output comparison report
        print_comparison_report(rag_results, chat_results)
        
    finally:
        logger.info("Cleaning up server processes...")
        if mock_proc:
            try:
                mock_proc.terminate()
                mock_proc.wait()
            except Exception:
                pass
        if proxy_proc:
            try:
                proxy_proc.terminate()
                proxy_proc.wait()
            except Exception:
                pass
        try:
            mock_log.close()
            proxy_log.close()
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser(description="Prefix Caching Optimizer CLI")
    parser.add_argument(
        "--mode", 
        choices=["proxy", "mock-vllm", "benchmark", "test-all"], 
        default="test-all",
        help="Mode to run: 'proxy' starts the optimizer proxy, 'mock-vllm' starts mock vLLM, 'benchmark' runs evaluator, 'test-all' runs complete automated simulation test."
    )
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000", help="vLLM server base URL")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8001", help="Optimizer Proxy base URL")
    parser.add_argument("--port", type=int, default=8001, help="Port to run proxy server on")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Model / Tokenizer to use")
    
    args = parser.parse_args()
    
    # Initialize global tokenizer for mock server
    global mock_tokenizer
    try:
        from transformers import AutoTokenizer
        try:
            mock_tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=True, local_files_only=True)
        except Exception:
            mock_tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    except Exception:
        mock_tokenizer = None
        
    if args.mode == "proxy":
        os.environ["VLLM_BACKEND_URL"] = args.vllm_url
        os.environ["TOKENIZER_MODEL"] = args.model
        from prefix_optimizer.proxy import app as proxy_app
        logger.info(f"Starting Prefix Optimizer Proxy on port {args.port} forwarding to {args.vllm_url}...")
        uvicorn.run(proxy_app, host="127.0.0.1", port=args.port)
        
    elif args.mode == "mock-vllm":
        logger.info("Starting Mock vLLM Server on port 8000...")
        uvicorn.run(mock_vllm_app, host="127.0.0.1", port=8000)
        
    elif args.mode == "benchmark":
        asyncio.run(run_benchmark_flow(args))
        
    elif args.mode == "test-all":
        asyncio.run(run_test_all_flow(args))

if __name__ == "__main__":
    main()
