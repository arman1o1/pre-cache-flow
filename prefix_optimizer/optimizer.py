import logging
import hashlib
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class PrefixOptimizer:
    def __init__(self, tokenizer_name_or_path: Optional[str] = None):
        """
        Initialize the PrefixOptimizer.
        If tokenizer_name_or_path is provided, loads the Hugging Face tokenizer.
        Otherwise, falls back to character-based estimation.
        """
        self.tokenizer = None
        self.tokenizer_name = tokenizer_name_or_path
        
        if tokenizer_name_or_path:
            try:
                from transformers import AutoTokenizer
                # Enable fast tokenizers and trust remote code if needed
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_name_or_path, 
                        trust_remote_code=True,
                        use_fast=True,
                        local_files_only=True
                    )
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_name_or_path, 
                        trust_remote_code=True,
                        use_fast=True
                    )
                logger.info(f"Loaded tokenizer: {tokenizer_name_or_path}")
            except Exception as e:
                logger.error(f"Failed to load tokenizer '{tokenizer_name_or_path}': {e}. Using fallback character estimation.")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the tokenizer, falling back to char estimation if not loaded."""
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as e:
                logger.error(f"Error during tokenization: {e}")
        # Fallback approximation: ~4 characters per token
        return max(1, len(text) // 4)

    def pad_to_boundary(self, prefix_text: str, block_size: int = 16, padding_char: str = " ") -> str:
        """
        Pads prefix_text so its token count is a multiple of block_size.
        Uses tokenizer if available, otherwise approximates.
        """
        if not self.tokenizer:
            # Fallback: estimate characters needed
            # 1 token approx 4 characters. Let's pad by spaces.
            num_chars = len(prefix_text)
            est_tokens = max(1, num_chars // 4)
            remainder = est_tokens % block_size
            if remainder == 0:
                return prefix_text
            needed_tokens = block_size - remainder
            padding = padding_char * (needed_tokens * 4)
            return prefix_text + padding

        try:
            tokens = self.tokenizer.encode(prefix_text)
            num_tokens = len(tokens)
            remainder = num_tokens % block_size
            if remainder == 0:
                return prefix_text

            target_tokens = num_tokens + (block_size - remainder)
            
            # Binary search for the smallest number of padding_char to hit target_tokens
            low = 0
            high = block_size * 5  # Search range up to 80 padding characters
            best_k = high
            
            while low <= high:
                mid = (low + high) // 2
                candidate = prefix_text + padding_char * mid
                if len(self.tokenizer.encode(candidate)) >= target_tokens:
                    best_k = mid
                    high = mid - 1
                else:
                    low = mid + 1
                    
            return prefix_text + padding_char * best_k
        except Exception as e:
            logger.error(f"Failed to pad to boundary: {e}")
            return prefix_text

    def optimize_rag_prompt(
        self, 
        system_prompt: str, 
        documents: List[Dict[str, Any]], 
        user_query: str, 
        block_size: int = 16,
        padding_char: str = " ",
        enable_padding: bool = True
    ) -> str:
        """
        Constructs a RAG prompt where:
        1. System prompt is placed at the start.
        2. Retrieved documents are sorted deterministically by ID to align their prefixes.
        3. The static prefix (system prompt + documents) is padded to a block boundary.
        4. The dynamic user query is appended at the end.
        """
        # Sort documents deterministically by their ID or key
        # If ID is missing, fallback to sorting by deterministic MD5 hash of text
        sorted_docs = sorted(
            documents, 
            key=lambda d: str(d.get("id") or hashlib.md5(d.get("text", "").encode("utf-8")).hexdigest())
        )

        # Build static context
        static_parts = [system_prompt]
        static_parts.append("\nRetrieved Context Documents:")
        for idx, doc in enumerate(sorted_docs):
            doc_id = doc.get("id", f"doc_{idx}")
            doc_text = doc.get("text", "")
            static_parts.append(f"\n[Document ID: {doc_id}]\n{doc_text}\n---")
        
        static_prefix = "\n".join(static_parts) + "\n"

        if enable_padding:
            # Pad static context to block boundary
            static_prefix = self.pad_to_boundary(static_prefix, block_size, padding_char)

        # Append dynamic query
        final_prompt = f"{static_prefix}\nUser Query: {user_query}\nAnswer:"
        return final_prompt

    def optimize_chat_prompt(
        self, 
        system_prompt: str, 
        history: List[Dict[str, str]], 
        user_query: str, 
        block_size: int = 16,
        padding_char: str = " ",
        enable_padding: bool = True
    ) -> str:
        """
        Constructs a multi-turn chat prompt where:
        1. System prompt is placed at the start.
        2. History is appended in chronological order.
        3. The prefix (system prompt + history) is padded to a block boundary.
        4. The current user query is appended at the end.
        """
        static_parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
        
        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            static_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        
        static_prefix = "\n".join(static_parts) + "\n"

        if enable_padding:
            static_prefix = self.pad_to_boundary(static_prefix, block_size, padding_char)

        # Append current turn
        final_prompt = f"{static_prefix}<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
        return final_prompt
