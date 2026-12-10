from __future__ import annotations

import asyncio
import json

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from prefix_optimizer.mock_vllm import create_mock_vllm_app
from prefix_optimizer.proxy import create_proxy_app
from tests.conftest import asgi_transport


def test_proxy_rag_and_chat_non_streaming_and_streaming() -> None:
    async def _run() -> None:
        mock_app = create_mock_vllm_app(
            block_size=8, miss_ttft=0.0, hit_ttft=0.0, itl=0.0, jitter=0.0
        )
        backend_client = httpx.AsyncClient(
            transport=asgi_transport(mock_app),
            base_url="http://mock-vllm",
        )
        proxy_app = create_proxy_app(
            backend_url="http://mock-vllm",
            tokenizer_model="",
            default_block_size=8,
            http_client=backend_client,
        )

        async with (
            backend_client,
            httpx.AsyncClient(
                transport=asgi_transport(proxy_app), base_url="http://proxy"
            ) as client,
        ):
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # Non-streaming RAG request
            rag_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "What is vLLM?"}],
                    "documents": [
                        {"id": "doc_2", "text": "Prefix caching avoids recomputing KV states."},
                        {"id": "doc_1", "text": "vLLM uses PagedAttention for KV cache blocks."},
                    ],
                    "optimize_rag": True,
                    "stream": False,
                },
            )
            assert rag_resp.status_code == 200
            data = rag_resp.json()
            assert data["object"] == "chat.completion"
            assert data["choices"][0]["message"]["role"] == "assistant"
            assert "Caching efficiency" in data["choices"][0]["message"]["content"]

            # Streaming multi-turn chat request
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello!"},
                        {"role": "user", "content": "How are you?"},
                    ],
                    "stream": True,
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                lines = [
                    line.strip()
                    async for line in stream_resp.aiter_lines()
                    if line.startswith("data:")
                ]
                assert lines[-1] == "data: [DONE]"
                first_chunk = json.loads(lines[0][5:].strip())
                assert first_chunk["object"] == "chat.completion.chunk"

    asyncio.run(_run())


def test_proxy_propagates_upstream_http_errors_without_masking_as_500() -> None:
    async def _run() -> None:
        failing_backend = FastAPI()

        @failing_backend.post("/v1/completions")
        async def fail() -> JSONResponse:
            return JSONResponse(status_code=503, content={"error": "model loading"})

        backend_client = httpx.AsyncClient(
            transport=asgi_transport(failing_backend),
            base_url="http://failing-vllm",
        )
        proxy_app = create_proxy_app(
            backend_url="http://failing-vllm",
            tokenizer_model="",
            http_client=backend_client,
        )

        async with (
            backend_client,
            httpx.AsyncClient(
                transport=asgi_transport(proxy_app), base_url="http://proxy"
            ) as client,
        ):
            r_non_stream = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            assert r_non_stream.status_code == 503

            r_stream = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r_stream.status_code == 503

    asyncio.run(_run())


def test_proxy_rejects_empty_request_and_invalid_block_size() -> None:
    async def _run() -> None:
        proxy_app = create_proxy_app(backend_url="http://unused", tokenizer_model="")
        async with httpx.AsyncClient(
            transport=asgi_transport(proxy_app), base_url="http://proxy"
        ) as client:
            r_empty = await client.post("/v1/chat/completions", json={"model": "m"})
            assert r_empty.status_code == 400

            r_bad_block = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "block_size": 0,
                },
            )
            assert r_bad_block.status_code == 400

    asyncio.run(_run())


def test_proxy_rejects_malformed_json_and_null_fields() -> None:
    async def _run() -> None:
        proxy_app = create_proxy_app(backend_url="http://unused", tokenizer_model="")
        async with httpx.AsyncClient(
            transport=asgi_transport(proxy_app), base_url="http://proxy"
        ) as client:
            r_invalid = await client.post(
                "/v1/chat/completions",
                content=b"{not-json",
                headers={"content-type": "application/json"},
            )
            assert r_invalid.status_code == 400

            r_list_body = await client.post("/v1/chat/completions", json=["bad"])
            assert r_list_body.status_code == 400

            r_null_msgs = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": None},
            )
            assert r_null_msgs.status_code == 400

            r_bad_docs = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "optimize_rag": True,
                    "documents": ["not-a-dict"],
                },
            )
            assert r_bad_docs.status_code == 400

            r_bool_block = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "block_size": True,
                },
            )
            assert r_bool_block.status_code == 400

    asyncio.run(_run())


def test_proxy_maps_upstream_request_error_to_502() -> None:
    def _failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async def _run() -> None:
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(_failing_handler))
        proxy_app = create_proxy_app(
            backend_url="http://unreachable",
            tokenizer_model="",
            http_client=backend_client,
        )
        async with (
            backend_client,
            httpx.AsyncClient(
                transport=asgi_transport(proxy_app), base_url="http://proxy"
            ) as client,
        ):
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 502

    asyncio.run(_run())


def test_proxy_stream_handles_split_utf8_null_delta_and_eof_line() -> None:
    class SplitUTF8Stream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            # Split a 3-byte UTF-8 euro sign across chunks and omit trailing newline on final line.
            part1 = b'data: {"choices": [{"delta": null, "text": "\xe2\x82'
            part2 = b'\xac"}]}\n\ndata: [DONE]'
            yield part1
            yield part2

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SplitUTF8Stream())

    async def _run() -> None:
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        proxy_app = create_proxy_app(
            backend_url="http://mock",
            tokenizer_model="",
            http_client=backend_client,
        )
        async with (
            backend_client,
            httpx.AsyncClient(
                transport=asgi_transport(proxy_app), base_url="http://proxy"
            ) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as resp,
        ):
            assert resp.status_code == 200
            lines = [line.strip() async for line in resp.aiter_lines() if line.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            chunk = json.loads(lines[0][5:].strip())
            assert chunk["choices"][0]["delta"]["content"] == "€"

    asyncio.run(_run())
