from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from prefix_optimizer.optimizer import PrefixOptimizer


class MergingSpaceTokenizer:
    """Mock BPE-like tokenizer that merges runs of up to 4 spaces into 1 token."""

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        tokens: list[int] = []
        i = 0
        while i < len(text):
            if text[i] == " ":
                run = 0
                while i < len(text) and text[i] == " " and run < 4:
                    i += 1
                    run += 1
                tokens.append(1000 + run)
            else:
                j = i
                while j < len(text) and text[j] != " ":
                    j += 1
                tokens.append(abs(hash(text[i:j])) % 900)
                i = j
        return tokens


def test_empty_text_token_count_fallback() -> None:
    opt = PrefixOptimizer(tokenizer_name_or_path=None)
    assert opt.count_tokens("") == 0


def test_pad_to_boundary_rejects_non_positive_block_size() -> None:
    opt = PrefixOptimizer(tokenizer_name_or_path=None)
    with pytest.raises(ValueError, match="block_size"):
        opt.pad_to_boundary("hello world", block_size=0)
    with pytest.raises(ValueError, match="block_size"):
        opt.pad_to_boundary("hello world", block_size=-4)


def test_pad_to_boundary_reaches_exact_multiple_with_merging_tokenizer() -> None:
    opt = PrefixOptimizer(tokenizer=MergingSpaceTokenizer())
    prefix = "system prompt with five words"
    padded = opt.pad_to_boundary(prefix, block_size=32, padding_char=" ")
    assert opt.count_tokens(padded) % 32 == 0
    assert opt.count_tokens(padded) >= opt.count_tokens(prefix)


def test_optimize_rag_prompt_deterministic_order_for_shuffled_docs() -> None:
    opt = PrefixOptimizer(tokenizer_name_or_path=None)
    docs_a = [
        {"id": "doc_b", "text": "Second doc text"},
        {"id": "doc_a", "text": "First doc text"},
        {"id": "doc_c", "text": "Third doc text"},
    ]
    docs_b = [docs_a[2], docs_a[0], docs_a[1]]

    prompt_a = opt.optimize_rag_prompt("You are helpful.", docs_a, "What is A?", block_size=16)
    prompt_b = opt.optimize_rag_prompt("You are helpful.", docs_b, "What is A?", block_size=16)
    assert prompt_a == prompt_b
    assert prompt_a.index("[Document ID: doc_a]") < prompt_a.index("[Document ID: doc_b]")
    assert prompt_a.index("[Document ID: doc_b]") < prompt_a.index("[Document ID: doc_c]")


def test_optimize_rag_prompt_deterministic_without_ids() -> None:
    opt = PrefixOptimizer(tokenizer_name_or_path=None)
    docs_a = [{"text": "Alpha text"}, {"text": "Beta text"}]
    docs_b = [{"text": "Beta text"}, {"text": "Alpha text"}]
    p1 = opt.optimize_rag_prompt("Sys", docs_a, "Q?", enable_padding=False)
    p2 = opt.optimize_rag_prompt("Sys", docs_b, "Q?", enable_padding=False)
    assert p1 == p2


def test_optimize_chat_prompt_structure_and_padding() -> None:
    opt = PrefixOptimizer(tokenizer=MergingSpaceTokenizer())
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    prompt = opt.optimize_chat_prompt("Be concise.", history, "Next?", block_size=16)
    assert prompt.startswith("<|im_start|>system\nBe concise.<|im_end|>")
    assert prompt.endswith("<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n")
    static_prefix = prompt.split("<|im_start|>user\nNext?")[0]
    assert opt.count_tokens(static_prefix) % 16 == 0


def test_hf_tokenizer_loader_uses_safe_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> object:
            calls.append({"model_id": model_id, **kwargs})
            return object()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    PrefixOptimizer(tokenizer_name_or_path="Qwen/Qwen3.5-0.8B")
    assert len(calls) == 1
    assert calls[0]["model_id"] == "Qwen/Qwen3.5-0.8B"
    assert calls[0]["trust_remote_code"] is False
    assert "use_fast" not in calls[0]
