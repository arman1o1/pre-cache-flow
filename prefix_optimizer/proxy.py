import os
import json
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
import httpx

from prefix_optimizer.optimizer import PrefixOptimizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("prefix_proxy")

# Environment configurations
VLLM_BACKEND_URL = os.environ.get("VLLM_BACKEND_URL", "http://127.0.0.1:8000")
TOKENIZER_MODEL = os.environ.get("TOKENIZER_MODEL", "Qwen/Qwen2.5-0.5B")
DEFAULT_BLOCK_SIZE = int(os.environ.get("DEFAULT_BLOCK_SIZE", "16"))

# Global HTTP Client to avoid 1.7s instantiation overhead on Windows
http_client = httpx.AsyncClient(timeout=60.0)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await http_client.aclose()

app = FastAPI(title="Prefix Caching Optimizer Proxy", lifespan=lifespan)
optimizer = PrefixOptimizer(tokenizer_name_or_path=TOKENIZER_MODEL)

async def forward_stream(response: httpx.Response):
    """Asynchronously forwards server-sent events from vLLM backend, translating to chat completion chunks if necessary."""
    try:
        buffer = ""
        async for chunk in response.aiter_bytes():
            buffer += chunk.decode("utf-8", errors="ignore")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                
                if line.startswith("data:"):
                    data_content = line[5:].strip()
                    if data_content == "[DONE]":
                        yield "data: [DONE]\n\n"
                        continue
                    
                    try:
                        data_json = json.loads(data_content)
                        # Translate text completion chunk to chat completion chunk
                        if "choices" in data_json and len(data_json["choices"]) > 0:
                            choice = data_json["choices"][0]
                            # Support both text and delta formats
                            text = choice.get("text", "") or choice.get("delta", {}).get("content", "")
                            finish_reason = choice.get("finish_reason", None)
                            
                            # Build standard chat format chunk
                            chat_chunk = {
                              "id": data_json.get("id", "chatcmpl-stream"),
                              "object": "chat.completion.chunk",
                              "created": data_json.get("created"),
                              "model": data_json.get("model"),
                              "choices": [
                                {
                                  "index": 0,
                                  "delta": {"content": text} if text else {},
                                  "finish_reason": finish_reason
                                }
                              ]
                            }
                            yield f"data: {json.dumps(chat_chunk)}\n\n"
                    except Exception as e:
                        logger.error(f"Error parsing stream chunk: {e}")
                        # Fallback: yield raw line
                        yield f"data: {data_content}\n\n"
    finally:
        await response.aclose()

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.
    Optimizes history/RAG context order and pads prefix to 16-token boundaries,
    then forwards to vLLM's /v1/completions endpoint and formats response.
    """
    body = await request.json()
    
    messages = body.get("messages", [])
    model = body.get("model")
    stream = body.get("stream", False)
    temperature = body.get("temperature", 1.0)
    max_tokens = body.get("max_tokens", 256)
    
    # Custom optimizations sent via body
    optimize_rag = body.get("optimize_rag", False)
    documents = body.get("documents", [])
    enable_padding = body.get("enable_padding", True)
    block_size = body.get("block_size", DEFAULT_BLOCK_SIZE)
    
    if not messages and not optimize_rag:
        raise HTTPException(status_code=400, detail="Either messages or optimize_rag/documents must be provided.")

    # Apply Optimization Strategy
    if optimize_rag:
        # Extract system prompt if present in messages
        system_prompt = "You are a helpful assistant."
        user_query = ""
        
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content", "")
            elif msg.get("role") == "user":
                user_query = msg.get("content", "")
                
        compiled_prompt = optimizer.optimize_rag_prompt(
            system_prompt=system_prompt,
            documents=documents,
            user_query=user_query,
            block_size=block_size,
            enable_padding=enable_padding
        )
        logger.info(f"Optimized RAG prompt. Length: {len(compiled_prompt)} chars. Estimated tokens: {optimizer.count_tokens(compiled_prompt)}")
    else:
        # Standard Multi-Turn Chat template optimization
        # Separate last user message as the dynamic query, and the rest as static history prefix
        system_prompt = "You are a helpful assistant."
        history = []
        user_query = ""
        
        # Parse messages
        for i, msg in enumerate(messages):
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = content
            elif i == len(messages) - 1 and role == "user":
                user_query = content
            else:
                history.append({"role": role, "content": content})
                
        compiled_prompt = optimizer.optimize_chat_prompt(
            system_prompt=system_prompt,
            history=history,
            user_query=user_query,
            block_size=block_size,
            enable_padding=enable_padding
        )
        logger.info(f"Optimized Chat prompt. Length: {len(compiled_prompt)} chars. Estimated tokens: {optimizer.count_tokens(compiled_prompt)}")

    # Construct request to vLLM /v1/completions (text completion endpoint)
    vllm_payload = {
        "model": model,
        "prompt": compiled_prompt,
        "stream": stream,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Stop tokens matching standard ChatML/Qwen ending tokens
        "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
    }
    
    # Copy other standard parameters if present
    for param in ["top_p", "presence_penalty", "frequency_penalty", "n"]:
        if param in body:
            vllm_payload[param] = body[param]
            
    try:
        if stream:
            # Send post request to vLLM's text completions endpoint
            req = http_client.build_request(
                "POST", 
                f"{VLLM_BACKEND_URL}/v1/completions", 
                json=vllm_payload
            )
            response = await http_client.send(req, stream=True)
            
            if response.status_code != 200:
                await response.aread()
                await response.aclose()
                raise HTTPException(status_code=response.status_code, detail=f"vLLM error: {response.text}")
                
            return StreamingResponse(
                forward_stream(response), 
                media_type="text/event-stream"
            )
        else:
            response = await http_client.post(
                f"{VLLM_BACKEND_URL}/v1/completions", 
                json=vllm_payload
            )
            
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=f"vLLM error: {response.text}")
                
            resp_data = response.json()
            choice = resp_data["choices"][0]
            text = choice.get("text", "")
            finish_reason = choice.get("finish_reason", None)
            
            # Translate text completion format to chat completion format
            chat_response = {
              "id": resp_data.get("id", "chatcmpl-"),
              "object": "chat.completion",
              "created": resp_data.get("created"),
              "model": resp_data.get("model"),
              "choices": [
                {
                  "index": 0,
                  "message": {
                    "role": "assistant",
                    "content": text
                  },
                  "finish_reason": finish_reason
                }
              ],
              "usage": resp_data.get("usage", {})
            }
            return chat_response
            
    except Exception as e:
        logger.error(f"Proxy error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "backend": VLLM_BACKEND_URL, "tokenizer": TOKENIZER_MODEL}
