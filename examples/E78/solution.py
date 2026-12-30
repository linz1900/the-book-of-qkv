import torch
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

class DType(Enum):
    FP32 = 4
    FP16 = 2
    BF16 = 2
    INT8 = 1

@dataclass
class ModelConfig:
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: DType = DType.FP16

@dataclass
class MemoryReport:
    total_bytes: int
    total_gb: float
    per_layer_bytes: int
    num_sequences: int
    max_seq_len: int
    efficiency: float
    breakdown: Dict[str, int]

class KVCacheMemoryEstimator:
    def __init__(self, config: ModelConfig):
        self.config = config

    def estimate_single_sequence(self, seq_len: int) -> int:
        """
        M = 2 * L * T * H_kv * D * dtype_bytes
        Factor 2: Key and Value tensors
        """
        if seq_len < 0:
            raise ValueError("negative length")
        memory_bytes = (
            2 *  # K and V
            self.config.num_layers *
            seq_len *
            self.config.num_kv_heads *
            self.config.head_dim *
            self.config.dtype.value
        )
        return memory_bytes

    def estimate_batch(
        self,
        seq_lengths: List[int],
        padding: str = "max_length"
    ) -> MemoryReport:
        if not seq_lengths:
            raise ValueError("seq_lengths cannot be empty")

        batch_size = len(seq_lengths)
        max_seq_len = max(seq_lengths)
        actual_tokens = sum(seq_lengths)

        if min(seq_lengths) < 0 or padding not in ("actual","max_length"):
            raise ValueError("invalid length or padding mode")
        total_padded_tokens = batch_size * max_seq_len if padding == "max_length" else actual_tokens
        total_bytes = self.estimate_single_sequence(total_padded_tokens)
        per_layer_bytes = total_bytes // self.config.num_layers
        efficiency = actual_tokens / total_padded_tokens if total_padded_tokens else 1.0
        key_bytes = total_bytes // 2
        value_bytes = key_bytes

        breakdown = {
            "keys": key_bytes,
            "values": value_bytes,
            "per_layer": per_layer_bytes,
            "per_sequence_avg": total_bytes // batch_size if batch_size > 0 else 0
        }

        return MemoryReport(
            total_bytes=total_bytes,
            total_gb=total_bytes / (1024 ** 3),
            per_layer_bytes=per_layer_bytes,
            num_sequences=batch_size,
            max_seq_len=max_seq_len,
            efficiency=efficiency,
            breakdown=breakdown
        )

    def max_batch_size(
        self,
        available_memory_gb: float,
        max_seq_len: int
    ) -> int:
        """
        Solve for B_max: B_max = floor(M_available / M_per_seq)
        """
        available_bytes = available_memory_gb * (1024 ** 3)

        # Memory per sequence at max_seq_len
        mem_per_seq = self.estimate_single_sequence(max_seq_len)

        if mem_per_seq == 0:
            return 0

        max_bs = int(available_bytes // mem_per_seq)
        return max(0, max_bs)

    def compare_configurations(
        self,
        seq_len: int,
        configs: List[ModelConfig]
    ) -> Dict[str, Dict]:
        results = {}

        for i, config in enumerate(configs):
            estimator = KVCacheMemoryEstimator(config)
            mem_bytes = estimator.estimate_single_sequence(seq_len)

            config_name = f"config_{i}"
            results[config_name] = {
                "num_layers": config.num_layers,
                "num_kv_heads": config.num_kv_heads,
                "head_dim": config.head_dim,
                "dtype": config.dtype.name,
                "memory_bytes": mem_bytes,
                "memory_gb": mem_bytes / (1024 ** 3),
                "memory_mb": mem_bytes / (1024 ** 2)
            }

        return results
