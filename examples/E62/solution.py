"""
Solution for E62: Multi-Turn Dialogue with KV Cache Management

This implementation demonstrates efficient KV cache reuse across conversation turns
with smart truncation when context grows too long.
"""

import torch
from typing import Optional, Tuple


class MultiTurnDialogue:
    """
    Multi-turn dialogue system with KV cache management.

    Key design decisions:
    1. Maintain both input_ids history and past_key_values cache
    2. Truncate using sliding window when exceeding max_length
    3. Always keep recent context for coherence
    """

    def __init__(self, model, tokenizer, max_length: int = 2048):
        """
        Initialize dialogue system.

        Args:
            model: Pre-trained language model (must support past_key_values)
            tokenizer: Tokenizer for the model
            max_length: Maximum total sequence length before truncation
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Conversation state
        self.input_ids_history = None  # Full conversation as token IDs
        self.past_key_values = None    # Cached key-value pairs

        # Statistics
        self.num_turns = 0
        self.truncation_count = 0

        # Set model to eval mode
        self.model.eval()

    def add_turn(self, user_input: str, max_new_tokens: int = 50) -> str:
        """
        Add a user turn and generate assistant response.

        Process:
        1. Encode new user input
        2. Check if truncation needed
        3. Generate response with KV cache
        4. Update history and cache

        Args:
            user_input: User's message
            max_new_tokens: Maximum tokens to generate for response

        Returns:
            Assistant's response text
        """
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        system_len = getattr(self, "system_prompt_length", 0)
        budget = self.max_length - max_new_tokens
        if budget <= system_len:
            raise ValueError("reserve space for the prompt and at least one input token")

        ids = self.tokenizer.encode(user_input, return_tensors="pt",
                                    add_special_tokens=self.input_ids_history is None)
        ids = ids.to(self.model.device)
        old = self.input_ids_history
        history = ids if old is None else torch.cat((old, ids), dim=1)
        if not history.size(1):
            raise ValueError("the first turn needs a token")
        rebuild = history.size(1) > budget
        if rebuild:
            # Keep the immutable prefix, and never feed a user suffix twice.
            history = torch.cat((history[:, :system_len],
                                 history[:, -(budget-system_len):]), dim=1)
        cached = self._get_cache_length()
        if rebuild or not cached or cached >= history.size(1):
            cached = 0
        cache = self.past_key_values if cached else None
        pending = history[:, cached:]
        generated = []
        # Dynamic cache objects can mutate in place. Never reuse a partial
        # cache on an exception. The committed token history stays intact.
        self.past_key_values = None
        with torch.no_grad():
            for step in range(max_new_tokens+1):
                kwargs = {"input_ids": pending, "use_cache": True}
                if cache is not None:
                    kwargs["past_key_values"] = cache
                out = self.model(**kwargs)
                cache = out.past_key_values
                # Commit the last token (including EOS) to the cache too.
                if step == max_new_tokens or (generated and generated[-1] == self.tokenizer.eos_token_id):
                    break
                token = out.logits[:, -1, :].argmax(-1, keepdim=True)
                generated.append(token.item())
                history = torch.cat([history,token],dim=1)
                pending = token if cache is not None else history
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self.input_ids_history = history
        self.past_key_values = cache
        self.truncation_count += int(rebuild)
        self.num_turns += 1
        return text

    def _truncate_context(self, keep_recent_tokens: int):
        """
        Truncate conversation context to keep only recent tokens.

        Uses sliding window approach:
        - Keep the most recent keep_recent_tokens tokens
        - Discard older context
        - Rebuild KV cache from kept tokens

        Args:
            keep_recent_tokens: Number of recent tokens to keep
        """
        if self.input_ids_history is None:
            return

        current_length = self.input_ids_history.shape[1]

        if current_length <= keep_recent_tokens:
            return  # No truncation needed

        if keep_recent_tokens < 1:
            raise ValueError("keep_recent_tokens must be positive")
        # Keep last N tokens
        self.input_ids_history = self.input_ids_history[:, -keep_recent_tokens:]

        # Rebuild cache from truncated history
        # We need to recompute because we can't easily slice the cache to match
        with torch.no_grad():
            outputs = self.model(
                input_ids=self.input_ids_history,
                use_cache=True
            )
            self.past_key_values = outputs.past_key_values

        self.truncation_count += 1

    def _get_cache_length(self) -> int:
        """
        Get current cache sequence length.

        Returns:
            Current sequence length (0 if no cache)
        """
        if self.past_key_values is None:
            return 0

        if hasattr(self.past_key_values,"get_seq_length"):
            return int(self.past_key_values.get_seq_length())

        # Cache structure: tuple of (key, value) pairs for each layer
        # Shape: (batch_size, num_heads, seq_length, head_dim)
        return self.past_key_values[0][0].shape[2]

    def reset(self):
        """Reset dialogue history and KV cache."""
        self.input_ids_history = None
        self.past_key_values = None
        self.num_turns = 0
        self.truncation_count = 0

    def get_cache_info(self) -> dict:
        """
        Get current cache statistics.

        Returns:
            Dictionary with cache information
        """
        cache_length = self._get_cache_length()
        history_length = 0 if self.input_ids_history is None else self.input_ids_history.shape[1]

        return {
            'current_length': history_length,
            'history_length': history_length,
            'cache_length': cache_length,
            'max_length': self.max_length,
            'num_turns': self.num_turns,
            'truncation_count': self.truncation_count
        }


# Alternative implementation with smart truncation (keeps system prompt)
class MultiTurnDialogueWithSystemPrompt(MultiTurnDialogue):
    """
    Enhanced version that preserves system prompt during truncation.

    Useful for instruction-following models where system prompt
    defines behavior and should never be truncated.
    """

    def __init__(self, model, tokenizer, system_prompt: str = "", max_length: int = 2048):
        """
        Initialize with optional system prompt.

        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            system_prompt: System-level instruction (e.g., "You are a helpful assistant")
            max_length: Maximum total sequence length
        """
        super().__init__(model, tokenizer, max_length)

        # Encode and store system prompt
        if system_prompt:
            self.system_prompt_ids = self.tokenizer.encode(
                system_prompt,
                return_tensors="pt",
                add_special_tokens=True
            )
            if self.model.device.type != 'cpu':
                self.system_prompt_ids = self.system_prompt_ids.to(self.model.device)

            self.system_prompt_length = self.system_prompt_ids.shape[1]
            self.input_ids_history = self.system_prompt_ids
        else:
            self.system_prompt_ids = None
            self.system_prompt_length = 0

    def _truncate_context(self, keep_recent_tokens: int):
        """
        Truncate while preserving system prompt.

        Strategy:
        - Always keep system prompt at the beginning
        - Keep most recent tokens after system prompt
        - Ensure total doesn't exceed keep_recent_tokens
        """
        if self.input_ids_history is None:
            return

        current_length = self.input_ids_history.shape[1]

        if current_length <= keep_recent_tokens:
            return

        # Calculate how many conversation tokens to keep
        conversation_tokens_to_keep = keep_recent_tokens - self.system_prompt_length

        if conversation_tokens_to_keep <= 0:
            raise ValueError("max_length too small to accommodate system prompt")

        # Keep system prompt + recent conversation
        if self.system_prompt_length > 0:
            recent_conversation = self.input_ids_history[:, -conversation_tokens_to_keep:]
            self.input_ids_history = torch.cat(
                [self.system_prompt_ids, recent_conversation],
                dim=1
            )
        else:
            self.input_ids_history = self.input_ids_history[:, -keep_recent_tokens:]

        # Rebuild cache
        with torch.no_grad():
            outputs = self.model(
                input_ids=self.input_ids_history,
                use_cache=True
            )
            self.past_key_values = outputs.past_key_values

        self.truncation_count += 1

    def reset(self):
        """Reset dialogue but preserve system prompt."""
        if self.system_prompt_ids is not None:
            self.input_ids_history = self.system_prompt_ids
        else:
            self.input_ids_history = None

        self.past_key_values = None
        self.num_turns = 0
        self.truncation_count = 0
