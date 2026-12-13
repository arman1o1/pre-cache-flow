"""In-process Mock vLLM server with chained-block Automatic Prefix Caching simulation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from prefix_optimizer.optimizer import TokenizerProtocol


@dataclass
class CacheLookupResult:
    """Result of evaluating a prompt against the simulated prefix cache."""

    hit_blocks: int
    total_blocks: int
    num_tokens: int
    hit_tokens: int

    @property
    def hit_rate(self) -> float:
        """Return the fraction of prompt tokens served from the prefix cache."""
        return self.hit_tokens / self.num_tokens if self.num_tokens else 0.0


class PrefixCacheSimulator:
    """Simulates vLLM Automatic Prefix Caching with chained block hashes.

    Only full ``block_size``-token blocks are hashed and cached. Each hash also
    includes the preceding block's hash, so a hit requires a matching prefix.
    """

    def __init__(
        self,
        block_size: int = 16,
        tokenizer: TokenizerProtocol | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.tokenizer = tokenizer
        self._cached_hashes: set[str] = set()
        self.requests_count: int = 0
        self.hit_tokens: int = 0
        self.total_tokens: int = 0

    def reset(self) -> None:
        """Clear all cached prefix blocks and reset telemetry counters."""
        self._cached_hashes.clear()
        self.requests_count = 0
        self.hit_tokens = 0
        self.total_tokens = 0

    def _tokenize(self, prompt: str) -> Sequence[str | int]:
        if self.tokenizer is not None:
            try:
                return list(self.tokenizer.encode(prompt))
            except Exception:
                pass
        return prompt.split()

    def _chained_block_hashes(self, tokens: Sequence[str | int]) -> list[str]:
        hashes: list[str] = []
        parent_hash = "ROOT"
        for i in range(0, len(tokens) - self.block_size + 1, self.block_size):
            block = tokens[i : i + self.block_size]
            payload = f"{parent_hash}|{'|'.join(map(str, block))}".encode()
            digest = hashlib.sha256(payload).hexdigest()
            hashes.append(digest)
            parent_hash = digest
        return hashes

    def record_prompt(self, prompt: str) -> CacheLookupResult:
        """Score prefix-cache hits for ``prompt``, insert its blocks, and update stats."""
        tokens = self._tokenize(prompt)
        num_tokens = len(tokens)
        block_hashes = self._chained_block_hashes(tokens)

        hits = 0
        for digest in block_hashes:
            if digest in self._cached_hashes:
                hits += 1
            else:
                break

        self._cached_hashes.update(block_hashes)

        # Include a partial tail in the displayed block count, but never as a hit.
        total_blocks = (num_tokens + self.block_size - 1) // self.block_size
        hit_tokens = hits * self.block_size
        self.requests_count += 1
        self.hit_tokens += hit_tokens
        self.total_tokens += num_tokens

        return CacheLookupResult(
            hit_blocks=hits,
            total_blocks=total_blocks,
            num_tokens=num_tokens,
            hit_tokens=hit_tokens,
        )

    @property
    def cumulative_hit_rate(self) -> float:
        return self.hit_tokens / self.total_tokens if self.total_tokens > 0 else 0.0


def _extract_prompt(body: dict[str, Any]) -> str:
    if "prompt" in body and body["prompt"] is not None:
        return str(body["prompt"])
    if "messages" in body and isinstance(body["messages"], list):
        return "\n".join(
            str(msg.get("content", "")) for msg in body["messages"] if isinstance(msg, dict)
        )
    return ""


def create_mock_vllm_app(
    *,
    tokenizer: TokenizerProtocol | None = None,
    block_size: int = 16,
    miss_ttft: float = 0.4,
    hit_ttft: float = 0.02,
    itl: float = 0.005,
    jitter: float = 0.01,
    seed: int | None = None,
) -> FastAPI:
    """Create a FastAPI mock vLLM server with simulated prefix caching."""
    app = FastAPI(title="Mock vLLM Server")
    simulator = PrefixCacheSimulator(block_size=block_size, tokenizer=tokenizer)
    rng = random.Random(seed)
    app.state.simulator = simulator

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def mock_endpoint(req: Request) -> Any:
        try:
            raw_body = await req.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
        if not isinstance(raw_body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
        body: dict[str, Any] = raw_body
        if (
            "messages" in body
            and body["messages"] is not None
            and (
                not isinstance(body["messages"], list)
                or not all(isinstance(msg, dict) for msg in body["messages"])
            )
        ):
            raise HTTPException(status_code=400, detail="messages must be a list of JSON objects.")
        prompt = _extract_prompt(body)
        stream = bool(body.get("stream", False))
        is_chat = "messages" in body and "prompt" not in body
        model_name = str(body.get("model") or "mock-model")

        lookup = simulator.record_prompt(prompt)
        simulated_ttft = miss_ttft * (1.0 - lookup.hit_rate) + hit_ttft * lookup.hit_rate
        if jitter > 0:
            simulated_ttft = max(0.0, simulated_ttft + rng.uniform(-jitter, jitter))

        response_text = (
            f"This is a simulated response for your query. "
            f"Caching efficiency: {lookup.hit_rate * 100:.1f}%. "
            f"Hits: {lookup.hit_blocks}/{lookup.total_blocks} blocks."
        )
        words = response_text.split()
        completion_id = f"{'chatcmpl' if is_chat else 'cmpl'}-mock-{rng.randint(1000, 9999)}"
        created = int(time.time())

        async def response_generator() -> AsyncIterator[str]:
            if simulated_ttft > 0:
                await asyncio.sleep(simulated_ttft)

            for idx, word in enumerate(words):
                if itl > 0:
                    await asyncio.sleep(itl)

                finish_reason = None if idx < len(words) - 1 else "stop"
                if is_chat:
                    delta: dict[str, str] = (
                        {"role": "assistant", "content": word + " "}
                        if idx == 0
                        else {"content": word + " "}
                    )
                    chunk: dict[str, Any] = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                else:
                    chunk = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "text": word + " ",
                                "index": 0,
                                "logprobs": None,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                yield f"data: {json.dumps(chunk, allow_nan=False)}\n\n"
            yield "data: [DONE]\n\n"

        if stream:
            return StreamingResponse(response_generator(), media_type="text/event-stream")

        if simulated_ttft > 0 or itl > 0:
            await asyncio.sleep(simulated_ttft + len(words) * itl)

        if is_chat:
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": lookup.num_tokens,
                    "completion_tokens": len(words),
                    "total_tokens": lookup.num_tokens + len(words),
                },
            }

        return {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "text": response_text,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": lookup.num_tokens,
                "completion_tokens": len(words),
                "total_tokens": lookup.num_tokens + len(words),
            },
        }

    @app.get("/metrics")
    def mock_metrics() -> PlainTextResponse:
        rate = simulator.cumulative_hit_rate
        body = (
            "# HELP vllm:prefix_cache_hit_rate Prefix cache hit rate.\n"
            "# TYPE vllm:prefix_cache_hit_rate gauge\n"
            f"vllm:prefix_cache_hit_rate {rate:.4f}\n"
            "# HELP vllm_cpu_prefix_cache_hit_rate CPU prefix cache hit rate.\n"
            "# TYPE vllm_cpu_prefix_cache_hit_rate gauge\n"
            f"vllm_cpu_prefix_cache_hit_rate {rate:.4f}\n"
        )
        return PlainTextResponse(
            content=body, media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.post("/reset")
    def reset_cache() -> dict[str, str]:
        simulator.reset()
        return {"status": "reset"}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "requests_count": simulator.requests_count,
            "hit_rate": round(simulator.cumulative_hit_rate, 4),
        }

    return app
