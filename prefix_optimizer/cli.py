"""CLI entry point for running the proxy, mock vLLM server, and benchmark suite."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import uvicorn

from prefix_optimizer.benchmark import print_comparison_report, run_benchmark_suite
from prefix_optimizer.mock_vllm import create_mock_vllm_app
from prefix_optimizer.optimizer import PrefixOptimizer
from prefix_optimizer.proxy import create_proxy_app
from prefix_optimizer.simulator import generate_chat_workload, generate_rag_workload

logger = logging.getLogger("pre_cache_flow.cli")


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    """Terminate a child process cleanly, waiting after kill() to release file locks."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("Subprocess %s did not exit after kill().", proc.pid)


def _cleanup_temp_dir(temp_dir_ctx: tempfile.TemporaryDirectory[str] | None) -> None:
    """Clean up temporary log directory, retrying briefly on Windows handle release lag."""
    if temp_dir_ctx is None:
        return
    for attempt in range(20):
        try:
            temp_dir_ctx.cleanup()
            return
        except PermissionError:
            if attempt == 19:
                logger.warning("Could not remove temporary directory %s.", temp_dir_ctx.name)
                return
            time.sleep(0.05)


async def wait_for_port(
    host: str,
    port: int,
    name: str,
    timeout: float = 90.0,
    proc: subprocess.Popen[bytes] | None = None,
) -> bool:
    """Poll until a TCP port accepts connections, ``proc`` exits, or ``timeout`` expires."""
    logger.info("Waiting for %s on %s:%d...", name, host, port)
    start_time = time.perf_counter()
    while time.perf_counter() - start_time < timeout:
        if proc is not None and proc.poll() is not None:
            logger.error("%s exited prematurely with code %d.", name, proc.returncode)
            return False
        try:
            with socket.create_connection((host, port), timeout=0.2):
                logger.info(
                    "%s is ready on %s:%d after %.2fs.",
                    name,
                    host,
                    port,
                    time.perf_counter() - start_time,
                )
                return True
        except OSError:
            await asyncio.sleep(0.25)
    logger.error("Timed out waiting for %s on %s:%d after %.1fs.", name, host, port, timeout)
    return False


async def run_benchmark_flow(args: argparse.Namespace) -> None:
    """Run RAG and multi-turn chat benchmarks against existing vLLM and proxy endpoints."""
    rag_workload = generate_rag_workload(
        num_queries=args.num_queries,
        docs_per_query=3,
        overlap_pct=0.7,
        seed=args.seed,
    )
    chat_workload = generate_chat_workload()

    logger.info("Running benchmarks...")
    rag_results = await run_benchmark_suite(
        vllm_url=args.vllm_url,
        proxy_url=args.proxy_url,
        workload_type="rag",
        workload_items=rag_workload,
        model_name=args.model,
    )
    chat_results = await run_benchmark_suite(
        vllm_url=args.vllm_url,
        proxy_url=args.proxy_url,
        workload_type="chat",
        workload_items=chat_workload,
        model_name=args.model,
    )
    print_comparison_report(rag_results, chat_results)


async def run_test_all_flow(args: argparse.Namespace) -> None:
    """Launch mock vLLM + optimizer proxy, run RAG & chat suites, and print report."""
    logger.info("Starting automated simulation test...")

    mock_url = f"http://{args.host}:{args.mock_port}"
    proxy_url = f"http://{args.host}:{args.port}"

    temp_dir_ctx = None if args.log_dir else tempfile.TemporaryDirectory(prefix="pre-cache-flow-")
    log_dir = Path(args.log_dir) if args.log_dir else Path(temp_dir_ctx.name)  # type: ignore[union-attr]
    log_dir.mkdir(parents=True, exist_ok=True)

    mock_log_path = log_dir / "mock_vllm.log"
    proxy_log_path = log_dir / "proxy.log"

    mock_proc: subprocess.Popen[bytes] | None = None
    proxy_proc: subprocess.Popen[bytes] | None = None

    try:
        with mock_log_path.open("wb") as mock_log, proxy_log_path.open("wb") as proxy_log:
            logger.info("Launching Mock vLLM backend on %s...", mock_url)
            mock_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "prefix_optimizer.cli",
                    "--mode",
                    "mock-vllm",
                    "--host",
                    args.host,
                    "--mock-port",
                    str(args.mock_port),
                    "--model",
                    args.model,
                    "--block-size",
                    str(args.block_size),
                    "--seed",
                    str(args.seed),
                ],
                stdout=mock_log,
                stderr=subprocess.STDOUT,
            )

            logger.info("Launching Optimizer Proxy on %s...", proxy_url)
            env = os.environ.copy()
            env["VLLM_BACKEND_URL"] = mock_url
            env["TOKENIZER_MODEL"] = args.model
            env["DEFAULT_BLOCK_SIZE"] = str(args.block_size)
            proxy_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "prefix_optimizer.cli",
                    "--mode",
                    "proxy",
                    "--host",
                    args.host,
                    "--port",
                    str(args.port),
                    "--vllm-url",
                    mock_url,
                    "--model",
                    args.model,
                    "--block-size",
                    str(args.block_size),
                ],
                env=env,
                stdout=proxy_log,
                stderr=subprocess.STDOUT,
            )

            mock_ready = await wait_for_port(
                args.host, args.mock_port, "Mock vLLM Server", proc=mock_proc
            )
            proxy_ready = await wait_for_port(
                args.host, args.port, "Optimizer Proxy", proc=proxy_proc
            )
            if not mock_ready or not proxy_ready:
                raise RuntimeError(
                    f"Failed to start mock vLLM or Optimizer Proxy. Check logs in {log_dir}."
                )

            rag_workload = generate_rag_workload(
                num_queries=args.num_queries,
                docs_per_query=3,
                overlap_pct=0.75,
                seed=args.seed,
            )
            chat_workload = generate_chat_workload()

            rag_results = await run_benchmark_suite(
                vllm_url=mock_url,
                proxy_url=proxy_url,
                workload_type="rag",
                workload_items=rag_workload,
                model_name=args.model,
            )

            # Reset mock cache cleanly via API before running chat benchmark
            async with httpx.AsyncClient(timeout=10.0) as client:
                reset_resp = await client.post(f"{mock_url}/reset")
                reset_resp.raise_for_status()

            chat_results = await run_benchmark_suite(
                vllm_url=mock_url,
                proxy_url=proxy_url,
                workload_type="chat",
                workload_items=chat_workload,
                model_name=args.model,
            )

            print_comparison_report(rag_results, chat_results)
    finally:
        logger.info("Cleaning up server processes...")
        for proc in (mock_proc, proxy_proc):
            _terminate_process(proc)
        _cleanup_temp_dir(temp_dir_ctx)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pre-cache-flow",
        description="Prefix Caching Optimizer CLI for vLLM RAG and multi-turn chat.",
    )
    parser.add_argument(
        "--mode",
        choices=["proxy", "mock-vllm", "benchmark", "test-all"],
        default="test-all",
        help="Execution mode (default: test-all).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000", help="vLLM base URL.")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8001", help="Proxy base URL.")
    parser.add_argument("--port", type=int, default=8001, help="Port for proxy server.")
    parser.add_argument("--mock-port", type=int, default=8000, help="Port for mock vLLM server.")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.5-0.8B",
        help="Model/tokenizer name (falls back to char estimation if unavailable).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="KV-cache block size in tokens (default: 16).",
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=15,
        help="Number of RAG queries for benchmark/test-all modes (default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic RAG workloads (default: 42).",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional directory for subprocess logs in test-all mode (defaults to a temp dir).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    if args.mode == "proxy":
        proxy_app = create_proxy_app(
            backend_url=args.vllm_url,
            tokenizer_model=args.model,
            default_block_size=args.block_size,
        )
        logger.info(
            "Starting Prefix Optimizer Proxy on %s:%d forwarding to %s...",
            args.host,
            args.port,
            args.vllm_url,
        )
        uvicorn.run(proxy_app, host=args.host, port=args.port)
    elif args.mode == "mock-vllm":
        optimizer = PrefixOptimizer(tokenizer_name_or_path=args.model)
        mock_app = create_mock_vllm_app(
            tokenizer=optimizer.tokenizer,
            block_size=args.block_size,
            seed=args.seed,
        )
        logger.info("Starting Mock vLLM Server on %s:%d...", args.host, args.mock_port)
        uvicorn.run(mock_app, host=args.host, port=args.mock_port)
    elif args.mode == "benchmark":
        asyncio.run(run_benchmark_flow(args))
    elif args.mode == "test-all":
        asyncio.run(run_test_all_flow(args))


if __name__ == "__main__":
    main()
