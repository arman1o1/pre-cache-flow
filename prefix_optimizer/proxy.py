"""FastAPI middleware proxy optimizing RAG and multi-turn chat prompts for vLLM prefix caching."""

from __future__ import annotations

import codecs
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from prefix_optimizer.optimizer import PrefixOptimizer, TokenizerProtocol

logger = logging.getLogger("prefix_proxy")

DEFAULT_CHATML_STOP_TOKENS = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
_PASSTHROUGH_PARAMS = ("top_p", "presence_penalty", "frequency_penalty", "n", "seed", "user")


def _format_sse_line(line: str) -> str | None:
    """Parse one raw SSE ``data:`` line into an OpenAI chat completion chunk line."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None

    data_content = stripped[5:].strip()
    if data_content == "[DONE]":
        return "data: [DONE]\n\n"

    try:
        data_json = json.loads(data_content)
        choices = data_json.get("choices")
        if choices:
            choice = choices[0]
            delta = choice.get("delta")
            delta_content = delta.get("content", "") if isinstance(delta, dict) else ""
            text = choice.get("text", "") or delta_content or ""
            finish_reason = choice.get("finish_reason")

            chat_chunk = {
                "id": data_json.get("id", "chatcmpl-stream"),
                "object": "chat.completion.chunk",
                "created": data_json.get("created") or int(time.time()),
                "model": data_json.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text} if text else {},
                        "finish_reason": finish_reason,
                    }
                ],
            }
            return f"data: {json.dumps(chat_chunk, allow_nan=False)}\n\n"
    except Exception as exc:
        logger.error("Error parsing stream chunk: %s", exc)
        return f"data: {data_content}\n\n"
    return None


async def forward_stream(response: httpx.Response) -> AsyncIterator[str]:
    """Forward SSE events from vLLM, translating text chunks to OpenAI chat completion chunks."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
    try:
        buffer = ""
        async for chunk in response.aiter_bytes():
            buffer += decoder.decode(chunk, final=False)
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                formatted = _format_sse_line(line)
                if formatted is not None:
                    yield formatted

        buffer += decoder.decode(b"", final=True)
        if buffer.strip():
            formatted = _format_sse_line(buffer)
            if formatted is not None:
                yield formatted
    finally:
        await response.aclose()


def _parse_dict_list(value: Any, field_name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a list of JSON objects.",
        )
    return value


def _parse_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a positive integer, got {value!r}.",
        )
    return value


def create_proxy_app(
    *,
    backend_url: str | None = None,
    tokenizer_model: str | None = None,
    tokenizer: TokenizerProtocol | None = None,
    default_block_size: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    request_timeout: float = 60.0,
) -> FastAPI:
    """Create a configured Prefix Caching Optimizer FastAPI proxy application.

    Deferring client and tokenizer construction to this factory avoids import-time
    network calls and makes the proxy cleanly testable in-process with ASGI transport.
    """
    resolved_backend = (
        backend_url or os.environ.get("VLLM_BACKEND_URL", "http://127.0.0.1:8000")
    ).rstrip("/")
    resolved_tokenizer_model = (
        tokenizer_model
        if tokenizer_model is not None
        else os.environ.get("TOKENIZER_MODEL", "Qwen/Qwen3.5-0.8B")
    )
    resolved_block_size = (
        default_block_size
        if default_block_size is not None
        else int(os.environ.get("DEFAULT_BLOCK_SIZE", "16"))
    )

    optimizer = PrefixOptimizer(
        tokenizer_name_or_path=None if tokenizer is not None else resolved_tokenizer_model,
        tokenizer=tokenizer,
    )

    owns_client = http_client is None
    client_holder: dict[str, httpx.AsyncClient] = {}
    if http_client is not None:
        client_holder["client"] = http_client

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if owns_client:
            client_holder["client"] = httpx.AsyncClient(timeout=request_timeout)
        try:
            yield
        finally:
            if owns_client and "client" in client_holder:
                await client_holder["client"].aclose()

    def _get_client() -> httpx.AsyncClient:
        if "client" not in client_holder:
            client_holder["client"] = httpx.AsyncClient(timeout=request_timeout)
        return client_holder["client"]

    app = FastAPI(title="Prefix Caching Optimizer Proxy", lifespan=lifespan)
    app.state.optimizer = optimizer
    app.state.backend_url = resolved_backend

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        """OpenAI-compatible chat completions endpoint with prefix-cache optimization."""
        try:
            raw_body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc

        if not isinstance(raw_body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
        body: dict[str, Any] = raw_body

        messages = _parse_dict_list(body.get("messages"), "messages")
        model = body.get("model")
        stream = bool(body.get("stream", False))
        temperature = body.get("temperature", 1.0)
        max_tokens = body.get("max_tokens", 256)

        optimize_rag = bool(body.get("optimize_rag", False))
        documents = _parse_dict_list(body.get("documents"), "documents")
        enable_padding = bool(body.get("enable_padding", True))
        raw_block_size = body.get("block_size", resolved_block_size)
        block_size = _parse_positive_int(raw_block_size, "block_size")

        if not messages and not optimize_rag:
            raise HTTPException(
                status_code=400,
                detail="Either messages or optimize_rag/documents must be provided.",
            )

        if optimize_rag:
            system_parts = [
                str(msg.get("content", "")) for msg in messages if msg.get("role") == "system"
            ]
            system_prompt = (
                "\n\n".join(system_parts) if system_parts else ("You are a helpful assistant.")
            )
            user_messages = [
                str(msg.get("content", "")) for msg in messages if msg.get("role") == "user"
            ]
            user_query = user_messages[-1] if user_messages else ""

            compiled_prompt = optimizer.optimize_rag_prompt(
                system_prompt=system_prompt,
                documents=documents,
                user_query=user_query,
                block_size=block_size,
                enable_padding=enable_padding,
            )
            logger.info(
                "Optimized RAG prompt. Length: %d chars. Estimated tokens: %d",
                len(compiled_prompt),
                optimizer.count_tokens(compiled_prompt),
            )
        else:
            system_parts = []
            non_system: list[dict[str, str]] = []
            for msg in messages:
                role = str(msg.get("role", "user"))
                content = str(msg.get("content", ""))
                if role == "system":
                    system_parts.append(content)
                else:
                    non_system.append({"role": role, "content": content})

            system_prompt = (
                "\n\n".join(system_parts) if system_parts else "You are a helpful assistant."
            )
            if non_system and non_system[-1]["role"] == "user":
                user_query = non_system[-1]["content"]
                history = non_system[:-1]
            else:
                user_query = ""
                history = non_system

            compiled_prompt = optimizer.optimize_chat_prompt(
                system_prompt=system_prompt,
                history=history,
                user_query=user_query,
                block_size=block_size,
                enable_padding=enable_padding,
            )
            logger.info(
                "Optimized Chat prompt. Length: %d chars. Estimated tokens: %d",
                len(compiled_prompt),
                optimizer.count_tokens(compiled_prompt),
            )

        vllm_payload: dict[str, Any] = {
            "model": model,
            "prompt": compiled_prompt,
            "stream": stream,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": body.get("stop", list(DEFAULT_CHATML_STOP_TOKENS)),
        }

        for param in _PASSTHROUGH_PARAMS:
            if param in body:
                vllm_payload[param] = body[param]

        client = _get_client()
        completions_url = f"{resolved_backend}/v1/completions"

        try:
            if stream:
                req = client.build_request("POST", completions_url, json=vllm_payload)
                response = await client.send(req, stream=True)

                if response.status_code != 200:
                    try:
                        await response.aread()
                        detail = f"vLLM error: {response.text}"
                    finally:
                        await response.aclose()
                    raise HTTPException(status_code=response.status_code, detail=detail)

                return StreamingResponse(
                    forward_stream(response),
                    media_type="text/event-stream",
                )

            response = await client.post(completions_url, json=vllm_payload)
            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"vLLM error: {response.text}",
                )

            resp_data = response.json()
            choices = resp_data.get("choices") or []
            if not choices:
                raise HTTPException(
                    status_code=502,
                    detail="vLLM backend returned empty choices list.",
                )

            choice = choices[0]
            text = choice.get("text", "")
            finish_reason = choice.get("finish_reason")

            return {
                "id": resp_data.get("id", "chatcmpl-proxy"),
                "object": "chat.completion",
                "created": resp_data.get("created") or int(time.time()),
                "model": resp_data.get("model") or model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": resp_data.get("usage", {}),
            }

        except HTTPException:
            raise
        except httpx.RequestError as exc:
            logger.error("Upstream vLLM connection error: %s", exc)
            raise HTTPException(
                status_code=502, detail=f"Upstream vLLM unreachable: {exc}"
            ) from exc
        except Exception as exc:
            logger.error("Proxy error: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": resolved_backend,
            "tokenizer": resolved_tokenizer_model
            if tokenizer is None
            else type(tokenizer).__name__,
            "default_block_size": resolved_block_size,
        }

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Provide lazy module-level ``app`` for ``uvicorn prefix_optimizer.proxy:app``."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_proxy_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
