import torch
from typing import List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class SequenceMetadata:
    seq_id: int
    length: int
    page_ids: List[int]

class PagedKVCache:
    def __init__(
        self,
        max_pages: int,
        page_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda"
    ):
        if min(max_pages,page_size,num_heads,head_dim) <= 0:
            raise ValueError("page counts and dimensions must be positive")
        self.max_pages = max_pages
        self.page_size = page_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device

        self.key_pages = torch.zeros(
            max_pages, page_size, num_heads, head_dim,
            dtype=dtype, device=device
        )
        self.value_pages = torch.zeros(
            max_pages, page_size, num_heads, head_dim,
            dtype=dtype, device=device
        )

        self.free_pages: List[int] = list(range(max_pages))
        self.sequences: dict[int, SequenceMetadata] = {}

    def add_sequence(self, seq_id: int) -> None:
        if seq_id in self.sequences:
            raise ValueError(f"Sequence {seq_id} already exists")

        self.sequences[seq_id] = SequenceMetadata(
            seq_id=seq_id,
            length=0,
            page_ids=[]
        )

    def _allocate_page(self) -> int:
        if not self.free_pages:
            raise RuntimeError("Out of free pages")
        return self.free_pages.pop()

    def _free_page(self, page_id: int) -> None:
        self.free_pages.append(page_id)

    def append_tokens(
        self,
        seq_id: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor
    ) -> None:
        if seq_id not in self.sequences:
            raise ValueError(f"Sequence {seq_id} not found")

        seq_meta = self.sequences[seq_id]
        if (new_keys.ndim != 3 or new_keys.shape[1:] != (self.num_heads,self.head_dim)
                or new_values.shape != new_keys.shape):
            raise ValueError("expected matching K and V of shape [tokens, heads, head_dim]")
        num_new_tokens = new_keys.shape[0]

        current_len = seq_meta.length
        new_len = current_len + num_new_tokens

        # Calculate required pages
        current_pages_needed = (current_len + self.page_size - 1) // self.page_size
        new_pages_needed = (new_len + self.page_size - 1) // self.page_size
        pages_to_allocate = new_pages_needed - current_pages_needed

        # Validate capacity and conversions before modifying the page table.
        if pages_to_allocate > len(self.free_pages):
            raise RuntimeError("Out of free pages")
        new_keys = new_keys.to(self.key_pages)
        new_values = new_values.to(self.value_pages)
        # Allocate new pages
        for _ in range(pages_to_allocate):
            page_id = self._allocate_page()
            seq_meta.page_ids.append(page_id)

        # Write tokens to pages
        for i, token_idx in enumerate(range(current_len, new_len)):
            page_idx = token_idx // self.page_size
            offset = token_idx % self.page_size
            page_id = seq_meta.page_ids[page_idx]

            self.key_pages[page_id, offset] = new_keys[i]
            self.value_pages[page_id, offset] = new_values[i]

        seq_meta.length = new_len

    def remove_sequence(self, seq_id: int) -> None:
        if seq_id not in self.sequences:
            raise ValueError(f"Sequence {seq_id} not found")

        seq_meta = self.sequences[seq_id]

        # Free all pages
        for page_id in seq_meta.page_ids:
            self._free_page(page_id)

        del self.sequences[seq_id]

    def gather_kv(
        self,
        seq_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_id not in self.sequences:
            raise ValueError(f"Sequence {seq_id} not found")

        seq_meta = self.sequences[seq_id]
        seq_len = seq_meta.length

        if seq_len == 0:
            return (
                self.key_pages.new_empty((0, self.num_heads, self.head_dim)),
                self.key_pages.new_empty((0, self.num_heads, self.head_dim))
            )

        keys = torch.empty(
            seq_len, self.num_heads, self.head_dim,
            dtype=self.key_pages.dtype,
            device=self.device
        )
        values = torch.empty(
            seq_len, self.num_heads, self.head_dim,
            dtype=self.value_pages.dtype,
            device=self.device
        )

        for token_idx in range(seq_len):
            page_idx = token_idx // self.page_size
            offset = token_idx % self.page_size
            page_id = seq_meta.page_ids[page_idx]

            keys[token_idx] = self.key_pages[page_id, offset]
            values[token_idx] = self.value_pages[page_id, offset]

        return keys, values

    def get_memory_stats(self) -> dict:
        used_pages = self.max_pages - len(self.free_pages)
        return {
            "total_pages": self.max_pages,
            "used_pages": used_pages,
            "free_pages": len(self.free_pages),
            "utilization": used_pages / self.max_pages
        }
