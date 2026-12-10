# pre-cache-flow

A prompt layout optimizer and OpenAI-compatible FastAPI proxy for maximizing **vLLM Automatic Prefix Caching** efficiency in Retrieval-Augmented Generation (RAG) and multi-turn chat workloads.

By deterministically ordering retrieved documents and aligning static prefixes to vLLM KV-cache block boundaries (default: 16 tokens), `pre-cache-flow` prevents unnecessary cache invalidations caused by shuffled retrieval scores or unaligned prompt boundaries – reducing prefill latency and Time to First Token (TTFT).

## Project Structure

```text
├── prefix_optimizer/
│   ├── __init__.py     # Public library exports
│   ├── optimizer.py    # Deterministic RAG/chat prompt builder & block-boundary padder
│   ├── proxy.py        # FastAPI proxy factory (create_proxy_app) for /v1/chat/completions
│   ├── mock_vllm.py    # In-process mock vLLM server with chained-block prefix cache simulation
│   ├── simulator.py    # Reproducible synthetic RAG and multi-turn chat workload generators
│   ├── benchmark.py    # Streaming TTFT/ITL harness, Prometheus parser, and report formatter
│   └── cli.py          # CLI entry point (pre-cache-flow)
├── tests/              # CPU-only pytest suite (optimizer, proxy, mock vLLM, benchmark, simulator, CLI)
├── LICENSE             # MIT License
├── run.py              # Backward-compatible CLI wrapper
├── pyproject.toml      # Packaging, optional extras, ruff/mypy/pytest config
└── .github/workflows/ci.yml
```

## Installation

Requires Python 3.10+.

```bash
# Core install (FastAPI proxy, mock vLLM, CLI, and character-fallback tokenizer)
pip install -e .

# With Hugging Face fast tokenizer support
pip install -e ".[hf]"

# With development tools (pytest, ruff, mypy)
pip install -e ".[dev]"
```

With `uv`:

```bash
uv sync --extra dev
# or create and activate a virtualenv manually:
uv venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

## Usage

### 1. Automated End-to-End Simulation
Spins up the mock vLLM backend and optimizer proxy, runs seeded RAG and multi-turn chat benchmarks, resets cache cleanly via `POST /reset` between suites, and prints a comparison report:

```bash
pre-cache-flow --mode test-all --num-queries 15 --block-size 16 --seed 42
# or via the legacy wrapper:
python run.py --mode test-all --num-queries 15 --block-size 16 --seed 42
```

### 2. Standalone Proxy & Mock vLLM Modes
Point `pre-cache-flow` at an existing vLLM server (e.g., `http://127.0.0.1:8000`), or run the mock vLLM server standalone (`--mode mock-vllm`):

```bash
pre-cache-flow --mode proxy --vllm-url http://127.0.0.1:8000 --port 8001 --model Qwen/Qwen3.5-0.8B
```

Then send OpenAI-compatible chat requests to `http://127.0.0.1:8001/v1/chat/completions`. For RAG prefix optimization, include `"optimize_rag": true` and `"documents": [{"id": "...", "text": "..."}]` in the request body.

### 3. Benchmark Existing Endpoints

```bash
pre-cache-flow --mode benchmark --vllm-url http://127.0.0.1:8000 --proxy-url http://127.0.0.1:8001 --model Qwen/Qwen3.5-0.8B
```

### 4. Python Library API

```python
from prefix_optimizer import PrefixOptimizer, create_proxy_app

optimizer = PrefixOptimizer()  # Or pass tokenizer_name_or_path="Qwen/Qwen3.5-0.8B"
prompt = optimizer.optimize_rag_prompt(
    system_prompt="You are a concise technical assistant.",
    documents=[
        {"id": "doc_b", "text": "Prefix caching reuses KV states across shared prefixes."},
        {"id": "doc_a", "text": "vLLM manages KV cache memory in fixed-size blocks."},
    ],
    user_query="How does vLLM reuse KV cache?",
    block_size=16,
)

app = create_proxy_app(backend_url="http://127.0.0.1:8000", default_block_size=16)
```

## Development & Verification

```bash
ruff check .
ruff format --check .
mypy prefix_optimizer tests
pytest
```

## License

MIT – see [LICENSE](LICENSE).
