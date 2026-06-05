# Prefix Caching Optimizer for Multi-Turn Chat and RAG

## Overview
This project implements a prompt layout and template optimizer designed to maximize vLLM's prefix caching efficiency in Retrieval-Augmented Generation (RAG) and multi-turn chat applications. By enforcing deterministic sorting on retrieved documents and block-aligning prompts to vLLM's 16-token boundaries, it eliminates cache invalidations caused by dynamic queries, resulting in lower prefill latency and reduced Time to First Token (TTFT).

## Project Structure
```
├── prefix_optimizer/
│   ├── __init__.py
│   ├── optimizer.py    # Core prompt restructuring and boundary padding logic
│   ├── proxy.py        # FastAPI middleware translating completions and chat requests
│   ├── simulator.py    # Workload generators for multi-turn chat and RAG
│   └── benchmark.py    # Timing harness and Prometheus metrics reader
├── requirements.txt    # Project dependencies
├── run.py              # CLI entry point to run proxy, mock server, and benchmarks
└── .gitignore          # Version control exclusions
```

## Setup and Installation

1. Create a virtual environment using Python 3.10+:
   ```bash
   python -m venv .venv
   ```

2. Activate the virtual environment:
   * **Windows**:
     ```bash
     .venv\Scripts\activate
     ```
   * **macOS/Linux**:
     ```bash
     source .venv/bin/activate
     ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### 1. Automated Simulation Test
To verify the entire pipeline (spin up the mock vLLM server, start the optimizer proxy, run chat and RAG benchmarks, and print a comparative report):
```bash
python run.py --mode test-all
```

### 2. Standalone Proxy Mode
If you already have a running vLLM server (e.g., at `http://127.0.0.1:8000`), you can start the optimizer proxy server on port 8001:
```bash
python run.py --mode proxy --vllm-url http://127.0.0.1:8000 --port 8001 --model Qwen/Qwen2.5-0.5B
```
Once running, you can direct your OpenAI-compatible API requests to `http://127.0.0.1:8001/v1/chat/completions`.

## Testing and Benchmarks
To run the benchmarking suite against existing endpoints (configured to vLLM at `http://127.0.0.1:8000` and the Proxy at `http://127.0.0.1:8001`):
```bash
python run.py --mode benchmark --vllm-url http://127.0.0.1:8000 --proxy-url http://127.0.0.1:8001 --model Qwen/Qwen2.5-0.5B
```
