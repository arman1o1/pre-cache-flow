"""Core prompt restructuring and KV-cache block-boundary padding logic."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN_FALLBACK = 4
_MAX_PADDING_MULTIPLIER = 64


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface compatible with Hugging Face fast tokenizers."""

    def encode(self, text: str) -> Sequence[int]:
        """Encode text into a sequence of token IDs."""
        ...


class PrefixOptimizer:
    """Restructures RAG and multi-turn chat prompts for vLLM prefix caching."""

    def __init__(
        self,
        tokenizer_name_or_path: str | None = None,
        tokenizer: TokenizerProtocol | None = None,
        *,
        trust_remote_code: bool = False,
    ) -> None:
        """Initialize the PrefixOptimizer.

        Args:
            tokenizer_name_or_path: Optional Hugging Face model/tokenizer identifier.
            tokenizer: Optional pre-initialized tokenizer implementing ``encode(text)``.
                Takes precedence over ``tokenizer_name_or_path`` when provided.
            trust_remote_code: Whether to allow executing custom tokenizer code from Hub.
        """
        self.tokenizer: TokenizerProtocol | None = tokenizer
        self.tokenizer_name = tokenizer_name_or_path

        if self.tokenizer is None and tokenizer_name_or_path:
            self.tokenizer = self._load_hf_tokenizer(
                tokenizer_name_or_path,
                trust_remote_code=trust_remote_code,
            )

    @staticmethod
    def _load_hf_tokenizer(
        tokenizer_name_or_path: str,
        *,
        trust_remote_code: bool = False,
    ) -> TokenizerProtocol | None:
        try:
            from transformers import AutoTokenizer

            try:
                tok: TokenizerProtocol = AutoTokenizer.from_pretrained(
                    tokenizer_name_or_path,
                    trust_remote_code=trust_remote_code,
                    local_files_only=True,
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(
                    tokenizer_name_or_path,
                    trust_remote_code=trust_remote_code,
                )
            logger.info("Loaded tokenizer: %s", tokenizer_name_or_path)
            return tok
        except Exception as exc:
            logger.warning(
                "Failed to load tokenizer '%s': %s. Using fallback character estimation.",
                tokenizer_name_or_path,
                exc,
            )
            return None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the tokenizer or character-based fallback."""
        if not text:
            return 0
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as exc:
                logger.error("Error during tokenization: %s", exc)
        return max(1, len(text) // _CHARS_PER_TOKEN_FALLBACK)

    def pad_to_boundary(
        self,
        prefix_text: str,
        block_size: int = 16,
        padding_char: str = " ",
    ) -> str:
        """Pad ``prefix_text`` so its token count is a multiple of ``block_size``.

        Args:
            prefix_text: Static prefix string to align to a KV-cache block boundary.
            block_size: vLLM KV-cache block size in tokens (must be > 0).
            padding_char: Non-empty string repeated to pad to the next boundary.

        Returns:
            The original or padded prefix string.
        """
        if block_size <= 0:
            raise ValueError(f"block_size must be a positive integer, got {block_size}")
        if not padding_char:
            raise ValueError("padding_char must be a non-empty string")
        if not prefix_text:
            return prefix_text

        if self.tokenizer is None:
            est_tokens = self.count_tokens(prefix_text)
            remainder = est_tokens % block_size
            if remainder == 0:
                return prefix_text
            target_tokens = est_tokens + (block_size - remainder)
            target_chars = target_tokens * _CHARS_PER_TOKEN_FALLBACK
            needed_chars = max(0, target_chars - len(prefix_text))
            repeats = (needed_chars + len(padding_char) - 1) // len(padding_char)
            return prefix_text + (padding_char * repeats)

        try:
            num_tokens = len(self.tokenizer.encode(prefix_text))
            remainder = num_tokens % block_size
            if remainder == 0:
                return prefix_text

            target_tokens = num_tokens + (block_size - remainder)
            max_repeats = block_size * _MAX_PADDING_MULTIPLIER

            # Exponentially find an upper bound that reaches target_tokens
            # (handles BPE tokenizers that merge consecutive spaces into single tokens).
            high = block_size
            while (
                high < max_repeats
                and len(self.tokenizer.encode(prefix_text + padding_char * high)) < target_tokens
            ):
                high = min(max_repeats, high * 2)

            if len(self.tokenizer.encode(prefix_text + padding_char * high)) < target_tokens:
                logger.warning(
                    "Could not reach target token boundary %d within %d padding units.",
                    target_tokens,
                    max_repeats,
                )
                return prefix_text + padding_char * high

            # Binary search for the smallest k reaching target_tokens.
            low = 1
            best_k = high
            while low <= high:
                mid = (low + high) // 2
                if len(self.tokenizer.encode(prefix_text + padding_char * mid)) >= target_tokens:
                    best_k = mid
                    high = mid - 1
                else:
                    low = mid + 1

            # Verify exact alignment; scan a small neighborhood if BPE merges jumped over it.
            candidate = prefix_text + padding_char * best_k
            if len(self.tokenizer.encode(candidate)) % block_size == 0:
                return candidate

            for offset in range(-4, 5):
                k = best_k + offset
                if k <= 0:
                    continue
                alt = prefix_text + padding_char * k
                tok_len = len(self.tokenizer.encode(alt))
                if tok_len >= target_tokens and tok_len % block_size == 0:
                    return alt

            return candidate
        except Exception as exc:
            logger.error("Failed to pad to boundary: %s", exc)
            return prefix_text

    def optimize_rag_prompt(
        self,
        system_prompt: str,
        documents: Sequence[dict[str, Any]],
        user_query: str,
        block_size: int = 16,
        padding_char: str = " ",
        enable_padding: bool = True,
    ) -> str:
        """Construct a prefix-cache-friendly RAG prompt.

        Places the system prompt first, deterministically sorts retrieved documents
        by ``id`` (falling back to a SHA-256 digest of document text), optionally
        pads the static prefix to a ``block_size`` boundary, and appends the dynamic
        user query at the end.
        """
        sorted_docs = sorted(
            documents,
            key=lambda d: str(
                d.get("id") or hashlib.sha256(str(d.get("text", "")).encode("utf-8")).hexdigest()
            ),
        )

        static_parts = [system_prompt, "\nRetrieved Context Documents:"]
        for idx, doc in enumerate(sorted_docs):
            doc_id = doc.get("id") or f"doc_{idx}"
            doc_text = doc.get("text", "")
            static_parts.append(f"\n[Document ID: {doc_id}]\n{doc_text}\n---")

        static_prefix = "\n".join(static_parts) + "\n"

        if enable_padding:
            static_prefix = self.pad_to_boundary(static_prefix, block_size, padding_char)

        return f"{static_prefix}\nUser Query: {user_query}\nAnswer:"

    def optimize_chat_prompt(
        self,
        system_prompt: str,
        history: Sequence[dict[str, str]],
        user_query: str,
        block_size: int = 16,
        padding_char: str = " ",
        enable_padding: bool = True,
    ) -> str:
        """Construct a prefix-cache-friendly multi-turn ChatML prompt.

        Places the system prompt and chronological conversation history in the
        static prefix, optionally pads it to a ``block_size`` boundary, and appends
        the current user turn at the end.
        """
        static_parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]

        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            static_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

        static_prefix = "\n".join(static_parts) + "\n"

        if enable_padding:
            static_prefix = self.pad_to_boundary(static_prefix, block_size, padding_char)

        return f"{static_prefix}<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
