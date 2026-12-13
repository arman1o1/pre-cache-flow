from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from prefix_optimizer.mock_vllm import PrefixCacheSimulator, create_mock_vllm_app
from tests.conftest import asgi_transport


def test_prefix_cache_simulator_chained_block_hashing() -> None:
    sim = PrefixCacheSimulator(block_size=4)
    # Prompt 1: [a b c d] [e f g h]
    res1 = sim.record_prompt("a b c d e f g h")
    assert res1.hit_blocks == 0
    assert res1.total_blocks == 2

    # Prompt 2: shares first block, diverges on second
    res2 = sim.record_prompt("a b c d x y z w")
    assert res2.hit_blocks == 1
    assert res2.total_blocks == 2

    # Prompt 3: diverges on first block, even though second block matches Prompt 1 -> 0 hits!
    res3 = sim.record_prompt("p q r s e f g h")
    assert res3.hit_blocks == 0
    assert res3.total_blocks == 2

    # Prompt 4: exact prefix match on both blocks
    res4 = sim.record_prompt("a b c d e f g h")
    assert res4.hit_blocks == 2
    assert res4.hit_rate == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("prompt", "total_blocks", "hit_blocks", "hit_tokens", "total_tokens", "hit_rate"),
    [
        ("a b c", 1, 0, 0, 6, 0.0),
        ("a b c d e", 2, 1, 4, 10, 0.8),
        ("", 0, 0, 0, 0, 0.0),
    ],
)
def test_prefix_cache_simulator_counts_only_full_block_hits(
    prompt: str,
    total_blocks: int,
    hit_blocks: int,
    hit_tokens: int,
    total_tokens: int,
    hit_rate: float,
) -> None:
    sim = PrefixCacheSimulator(block_size=4)
    assert sim.record_prompt(prompt).hit_blocks == 0
    repeat = sim.record_prompt(prompt)

    assert repeat.total_blocks == total_blocks
    assert repeat.hit_blocks == hit_blocks
    assert repeat.hit_rate == pytest.approx(hit_rate)
    assert sim.hit_tokens == hit_tokens
    assert sim.total_tokens == total_tokens
    assert sim.cumulative_hit_rate == pytest.approx(hit_rate / 2)


def test_prefix_cache_simulator_reset_clears_state() -> None:
    sim = PrefixCacheSimulator(block_size=4)
    sim.record_prompt("a b c d")
    assert sim.requests_count == 1
    sim.reset()
    assert sim.requests_count == 0
    assert sim.hit_tokens == 0
    assert sim.total_tokens == 0
    res = sim.record_prompt("a b c d")
    assert res.hit_blocks == 0


def test_mock_vllm_metrics_plain_text_and_reset_endpoint() -> None:
    async def _run() -> None:
        app = create_mock_vllm_app(block_size=4, miss_ttft=0.0, hit_ttft=0.0, itl=0.0, jitter=0.0)
        transport = asgi_transport(app)
        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
            r1 = await client.post(
                "/v1/completions",
                json={"model": "test", "prompt": "a b c d e f g h", "stream": False},
            )
            assert r1.status_code == 200
            assert r1.json()["object"] == "text_completion"

            r2 = await client.post(
                "/v1/completions",
                json={"model": "test", "prompt": "a b c d e f g h", "stream": False},
            )
            assert r2.status_code == 200

            metrics = await client.get("/metrics")
            assert metrics.status_code == 200
            assert metrics.headers["content-type"].startswith("text/plain")
            # Must not be JSON-quoted
            assert not metrics.text.startswith('"')
            assert "vllm:prefix_cache_hit_rate 0.5000" in metrics.text

            reset = await client.post("/reset")
            assert reset.status_code == 200
            metrics_after = await client.get("/metrics")
            assert "vllm:prefix_cache_hit_rate 0.0000" in metrics_after.text

    asyncio.run(_run())


def test_mock_vllm_uses_cached_token_fraction_for_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def capture_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("prefix_optimizer.mock_vllm.asyncio", SimpleNamespace(sleep=capture_sleep))

    async def _run() -> None:
        app = create_mock_vllm_app(block_size=4, miss_ttft=1.0, hit_ttft=0.25, itl=0.0, jitter=0.0)
        transport = asgi_transport(app)
        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
            for _ in range(2):
                response = await client.post("/v1/completions", json={"prompt": "a b c d e"})
                assert response.status_code == 200

            response_text = response.json()["choices"][0]["text"]
            assert "Caching efficiency: 80.0%. Hits: 1/2 blocks." in response_text
            metrics = await client.get("/metrics")
            assert "vllm:prefix_cache_hit_rate 0.4000" in metrics.text

    asyncio.run(_run())
    assert delays == pytest.approx([1.0, 0.4])


def test_mock_vllm_streaming_and_malformed_requests() -> None:
    async def _run() -> None:
        app = create_mock_vllm_app(block_size=4, miss_ttft=0.0, hit_ttft=0.0, itl=0.0, jitter=0.0)
        async with httpx.AsyncClient(
            transport=asgi_transport(app), base_url="http://mock"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "test",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                lines = [
                    line.strip() async for line in resp.aiter_lines() if line.startswith("data:")
                ]
                assert lines[-1] == "data: [DONE]"
                first = json.loads(lines[0][5:].strip())
                assert first["object"] == "chat.completion.chunk"

            r_invalid = await client.post(
                "/v1/completions",
                content=b"{bad-json",
                headers={"content-type": "application/json"},
            )
            assert r_invalid.status_code == 400

            r_bad_msgs = await client.post(
                "/v1/chat/completions",
                json={"model": "test", "messages": ["bad"]},
            )
            assert r_bad_msgs.status_code == 400

    asyncio.run(_run())
