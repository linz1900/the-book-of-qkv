"""
Cross-Sequence KV Cache Sharing (Prefix Caching)

Implements prefix detection and sharing across multiple sequences.
"""

import torch
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field


@dataclass
class CacheNode:
    """Node in prefix tree"""
    keys: torch.Tensor  # (B, H, S, D)
    values: torch.Tensor
    endpoints: int = 0
    children: Dict[Union[int, str], 'CacheNode'] = field(default_factory=dict)
    parent: Optional['CacheNode'] = None


    @property
    def ref_count(self):
        """Count all living ends in this subtree only on inspection."""
        count, stack = 0, [self]
        while stack:
            current = stack.pop()
            count += current.endpoints
            stack.extend(current.children.values())
        return count


class PrefixCachingManager:
    """
    Cross-sequence KV cache with prefix sharing.

    Uses tree structure to share common prefixes across sequences.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        max_total_tokens: int,
        dtype: torch.dtype = torch.float16,
        batch_size: int = 1
    ):
        if any(type(x) is not int or x <= 0 for x in
               (num_heads, head_dim, max_total_tokens, batch_size)):
            raise ValueError("expected positive integer dimensions")
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_total_tokens = max_total_tokens
        self.dtype = dtype
        self.batch_size = batch_size

        # Map sequence ID -> current cache node
        self.seq_to_node: Dict[Union[int, str], CacheNode] = {}

        # Root nodes (sequences with no parent)
        self.roots: Dict[Union[int, str], CacheNode] = {}

        # Total tokens stored (accounting for sharing)
        self.total_tokens_stored = 0

    def append(
        self,
        seq_id: Union[int, str],
        keys: torch.Tensor,
        values: torch.Tensor
    ) -> None:
        """
        Append KV to sequence.

        Args:
            seq_id: Sequence identifier
            keys: New keys (B, H, S, D)
            values: New values (B, H, S, D)
        """
        if type(seq_id) not in (int, str) or not all(isinstance(t, torch.Tensor) for t in (keys,values)):
            raise ValueError("invalid ID or tensor")
        B, H, S, D = keys.shape
        if keys.device != values.device or keys.dtype != values.dtype:
            raise ValueError("key/value dtype or device mismatch")

        if values.shape!=keys.shape or (B,H,D)!=(self.batch_size,self.num_heads,self.head_dim):
            raise ValueError("invalid cache shape")
        if S+self.total_tokens_stored>self.max_total_tokens:
            raise ValueError("token capacity exceeded")
        # Edges use node identity so reusing a deleted sequence ID is safe.
        parent = self.seq_to_node.get(seq_id)
        if parent and (keys.device != parent.keys.device or keys.dtype != parent.keys.dtype):
            raise ValueError("sequence dtype or device changed")
        node = CacheNode(keys.clone(), values.clone(), endpoints=1, parent=parent)
        if parent is None:
            self.roots[id(node)] = node
        else:
            parent.children[id(node)] = node
            parent.endpoints -= 1
        self.seq_to_node[seq_id] = node
        self.total_tokens_stored += S

    def fork_sequence(
        self,
        parent_id: Union[int, str],
        child_id: Union[int, str]
    ) -> None:
        """
        Fork a new sequence from parent, sharing prefix.

        Args:
            parent_id: Parent sequence ID
            child_id: Child sequence ID
        """
        if any(type(i) not in (int, str) for i in [parent_id,child_id]):
            raise ValueError("invalid ID")
        if parent_id not in self.seq_to_node:
            raise ValueError(f"Parent sequence {parent_id} not found")

        if child_id in self.seq_to_node:
            raise ValueError("child ID already in use")
        parent_node = self.seq_to_node[parent_id]

        # Child initially points to same node (shares prefix)
        self.seq_to_node[child_id] = parent_node
        parent_node.endpoints += 1

    def get_kv(
        self,
        seq_id: Union[int, str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve full KV for sequence (traverse tree from root).

        Args:
            seq_id: Sequence identifier

        Returns:
            keys: Full keys (B, H, total_S, D)
            values: Full values (B, H, total_S, D)
        """
        if seq_id not in self.seq_to_node:
            raise ValueError(f"Sequence {seq_id} not found")

        # Traverse from current node to root, collecting all KV
        node = self.seq_to_node[seq_id]
        keys_list = []
        values_list = []

        # Walk up to root
        current = node
        while current is not None:
            keys_list.append(current.keys)
            values_list.append(current.values)
            current = current.parent

        # Reverse to get root -> leaf order
        keys_list.reverse()
        values_list.reverse()

        # Concatenate
        keys = torch.cat(keys_list, dim=2)
        values = torch.cat(values_list, dim=2)

        return keys, values

    def find_common_prefix(
        self,
        seq_ids: List[Union[int, str]]
    ) -> int:
        """
        Find length of longest common prefix across sequences.

        Args:
            seq_ids: List of sequence IDs

        Returns:
            Length of common prefix in tokens
        """
        if not seq_ids:
            return 0

        # Get all sequences
        sequences = [self.get_kv(seq_id) for seq_id in seq_ids]
        length = min(k.size(2) for k,_ in sequences)
        for i in range(length):
            for pair in sequences[1:]:
                if any(not torch.equal(a[:,:,i,:],b[:,:,i,:])
                       for a,b in zip(pair,sequences[0])):
                    return i
        return length

    def compute_memory_savings(self) -> float:
        """
        Calculate memory savings from prefix sharing.

        Returns:
            Fraction of memory saved (0.0 to 1.0)
        """
        # Calculate naive storage (sum of all sequence lengths)
        naive_total = 0
        for seq_id in self.seq_to_node:
            node = self.seq_to_node[seq_id]
            while node is not None:
                naive_total += node.keys.shape[2]
                node = node.parent

        if naive_total == 0:
            return 0.0

        # Actual storage (with sharing)
        actual_total = self.total_tokens_stored

        savings = 1.0 - (actual_total / naive_total)
        return max(0.0, savings)

    def get_sharing_statistics(self) -> Dict:
        """
        Get sharing statistics.

        Returns:
            Dictionary with statistics
        """
        # Compute every subtree count in a single postorder traversal.
        shared_nodes, totals, ordered = 0, {}, list(self.roots.values())
        for node in ordered:
            ordered.extend(node.children.values())
        for node in reversed(ordered):
            totals[id(node)] = node.endpoints + sum(totals[id(c)] for c in node.children.values())
            shared_nodes += int(totals[id(node)] > 1)

        stats = {
            'total_sequences': len(self.seq_to_node),
            'total_tokens_stored': self.total_tokens_stored,
            'shared_nodes': shared_nodes,
            'memory_saved_ratio': self.compute_memory_savings(),
            'num_roots': len(self.roots)
        }

        return stats

    def delete_sequence(self, seq_id: Union[int, str]) -> None:
        """
        Delete sequence and cleanup unused nodes.

        Args:
            seq_id: Sequence to delete
        """
        if seq_id not in self.seq_to_node:
            return

        node = self.seq_to_node.pop(seq_id)
        node.endpoints -= 1
        while node is not None and not node.endpoints and not node.children:
            parent = node.parent
            siblings = self.roots if parent is None else parent.children
            del siblings[id(node)]
            self.total_tokens_stored -= node.keys.size(2)
            node = parent


def create_prefix_caching_manager(
    num_heads: int,
    head_dim: int,
    max_total_tokens: int,
    dtype: torch.dtype = torch.float16
) -> PrefixCachingManager:
    """Factory function"""
    return PrefixCachingManager(num_heads, head_dim, max_total_tokens, dtype)


@dataclass(eq=False)
class _Token:
    parent: object
    token: int
    key: torch.Tensor
    value: torch.Tensor
    children: dict = field(default_factory=dict)
    pins: int = 0
    uses: int = 0


class TokenPrefixCache:
    """One writer. Use separate tries for different models, layers, adapters and position conventions."""
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("expected positive capacity")
        self.capacity = capacity
        self.root, self.nodes, self.active = {}, {}, {}
        self.signature = None

    def _edges(self, n):
        return self.root if n is None else n.children

    def _match(self, tokens):
        if any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("invalid token ID")
        path, n = [], None
        for t in tokens:
            n = self._edges(n).get(t)
            if n is None:
                break
            path.append(n)
        return path

    def lookup(self, tokens):
        path = self._match(tuple(tokens))
        if not path:
            return 0, None, None
        return len(path), torch.cat([n.key for n in path], 2), torch.cat([n.value for n in path], 2)

    def register(self, request, tokens, keys, values):
        """Register a complete prefix and return its reused length."""
        tokens = tuple(tokens)
        if type(request) not in (int,str) or request in self.active or not tokens:
            raise ValueError("expected new request with nonempty prefix")
        if not all(isinstance(x,torch.Tensor) and x.ndim==4 for x in (keys,values)):
            raise ValueError("expected [B,H,S,D]")
        sig = keys.shape[:2], keys.size(3), keys.device, keys.dtype
        if (min(keys.shape)<1 or keys.shape!=values.shape or keys.size(2)!=len(tokens)
               or keys.dtype!=values.dtype or keys.device!=values.device or self.signature not in (None,sig)):
            raise ValueError("inconsistent shape, device or dtype")
        path = self._match(tokens)
        hit = len(path)
        for i,n in enumerate(path):
            if not (torch.equal(n.key,keys[:,:,i:i+1]) and torch.equal(n.value,values[:,:,i:i+1])):
                raise ValueError("conflicting KV for matched tokens")
        # Simulate every removal before detaching any node. Break ties by insertion order.
        need = len(self.nodes) + len(tokens) - hit - self.capacity
        victims = []
        if need > 0:
            counts = {n:len(n.children) for n in self.nodes}
            protected = set(path)
            for _ in range(need):
                victim = min((n for n in counts if not counts[n] and not n.pins and n not in protected),
                             key=lambda n:n.uses, default=None)
                if victim is None:
                    raise ValueError("insufficient idle slots")
                victims.append(victim)
                del counts[victim]
                if victim.parent:
                    counts[victim.parent] -= 1
        fresh = [(keys[:,:,i:i+1].detach().clone(), values[:,:,i:i+1].detach().clone())
                 for i in range(hit,len(tokens))]
        for n in victims:
            del self._edges(n.parent)[n.token]
            del self.nodes[n]
        for t,(k,v) in zip(tokens[hit:],fresh):
            parent = path[-1] if path else None
            n = _Token(parent,t,k,v)
            self._edges(parent)[t] = n
            self.nodes[n] = None
            path.append(n)
        self.signature = sig
        self.active[request] = path
        for n in path:
            n.pins += 1
            n.uses += 1
        return hit

    def release(self, request):
        for n in self.active.pop(request,()):
            n.pins -= 1
