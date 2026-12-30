"""
Production-grade solution for safe config modification and weight loading.

Core philosophy (Linus-style):
1. Data structures first: Clear separation between config, weights, and adapters
2. Fail fast: Never allow silent errors
3. Explicit is better than implicit: Track every modification
4. No special cases: Unified adapter interface for all parameter types
"""

import json
import math
import torch
import copy
from typing import Dict, List, Tuple, Optional, Any, Literal
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class AdaptationInfo:
    """Metadata for a single weight adaptation."""
    original_shape: List[int]
    new_shape: List[int]
    strategy: str
    init_method: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LoadMetadata:
    """Complete metadata for a weight loading operation."""
    loaded_directly: List[str]
    adapted: Dict[str, Dict[str, Any]]
    missing: List[str]
    unexpected: List[str]
    config_changes: Dict[str, Dict[str, Any]]

    def to_dict(self) -> dict:
        return {
            "loaded_directly": self.loaded_directly,
            "adapted": self.adapted,
            "missing": self.missing,
            "unexpected": self.unexpected,
            "config_changes": self.config_changes
        }


class WeightAdapter:
    """
    Base adapter interface for weight transformations.

    Linus principle: "Bad programmers worry about the code.
    Good programmers worry about data structures."

    This is the data structure that makes all adaptations uniform.
    """

    def can_adapt(self, param_name: str, original_shape: torch.Size,
                  new_shape: torch.Size) -> bool:
        """Check if this adapter can handle the shape change."""
        raise NotImplementedError

    def adapt(self, weight: torch.Tensor, new_shape: torch.Size) -> Tuple[torch.Tensor, AdaptationInfo]:
        """Adapt weight to new shape. Returns (new_weight, metadata)."""
        raise NotImplementedError


class VocabAdapter(WeightAdapter):
    """Handles vocabulary size changes in embedding layers."""

    def __init__(self, strategy: Literal["extend", "truncate", "resize_reinit"] = "extend", *, limit_growth=False):
        self.strategy = strategy

    def can_adapt(self, param_name: str, original_shape: torch.Size,
                  new_shape: torch.Size) -> bool:
        # Embedding layers: shape is [vocab_size, hidden_dim]
        # LM head: shape is [vocab_size, hidden_dim]
        if "embed_tokens" in param_name or "lm_head" in param_name:
            return len(original_shape) == 2 and len(new_shape) == 2 and original_shape[1] == new_shape[1]
        return False

    def adapt(self, weight: torch.Tensor, new_shape: torch.Size) -> Tuple[torch.Tensor, AdaptationInfo]:
        old_vocab_size, hidden_dim = weight.shape
        new_vocab_size, _ = new_shape

        if self.strategy == "extend":
            if new_vocab_size < old_vocab_size:
                raise ValueError(f"Cannot extend: new vocab size {new_vocab_size} < old {old_vocab_size}")

            # Keep original embeddings, initialize new ones
            new_weight = torch.zeros(new_vocab_size, hidden_dim, dtype=weight.dtype, device=weight.device)
            new_weight[:old_vocab_size] = weight

            # Initialize new embeddings with small random values
            if new_vocab_size > old_vocab_size:
                std = 0.02
                new_weight[old_vocab_size:].normal_(mean=0.0, std=std)

            init_method = f"normal(0, {std})" if new_vocab_size > old_vocab_size else None

        elif self.strategy == "truncate":
            if new_vocab_size > old_vocab_size:
                raise ValueError(f"Cannot truncate: new vocab size {new_vocab_size} > old {old_vocab_size}")

            new_weight = weight[:new_vocab_size].clone()
            init_method = None

        elif self.strategy == "resize_reinit":
            new_weight = torch.zeros(new_vocab_size, hidden_dim, dtype=weight.dtype, device=weight.device)
            std = 0.02
            new_weight.normal_(mean=0.0, std=std)
            init_method = f"normal(0, {std})"

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        info = AdaptationInfo(
            original_shape=list(weight.shape),
            new_shape=list(new_shape),
            strategy=self.strategy,
            init_method=init_method
        )

        return new_weight, info


class PositionEmbeddingAdapter(WeightAdapter):
    """Handles position embedding changes."""

    def __init__(self, strategy: Literal["interpolate", "extrapolate", "reinit"] = "interpolate"):
        self.strategy = strategy

    def can_adapt(self, param_name: str, original_shape: torch.Size,
                  new_shape: torch.Size) -> bool:
        # Position embeddings: typically [max_seq_len, hidden_dim] for learned positions
        # For RoPE, positions are computed dynamically, so this is mainly for learned embeddings
        if "position_embed" in param_name or "pos_embed" in param_name:
            return len(original_shape) == 2 and len(new_shape) == 2 and original_shape[1] == new_shape[1]
        return False

    def adapt(self, weight: torch.Tensor, new_shape: torch.Size) -> Tuple[torch.Tensor, AdaptationInfo]:
        old_max_pos, hidden_dim = weight.shape
        new_max_pos, _ = new_shape

        if self.strategy == "interpolate":
            # Linear interpolation for position embeddings
            if new_max_pos == old_max_pos:
                new_weight = weight.clone()
                init_method = None
            elif new_max_pos > old_max_pos:
                # Expand using interpolation
                scale = old_max_pos / new_max_pos
                new_weight = torch.zeros(new_max_pos, hidden_dim, dtype=weight.dtype, device=weight.device)

                for i in range(new_max_pos):
                    old_idx = i * scale
                    idx_low = int(old_idx)
                    idx_high = min(idx_low + 1, old_max_pos - 1)
                    alpha = old_idx - idx_low

                    new_weight[i] = (1 - alpha) * weight[idx_low] + alpha * weight[idx_high]

                init_method = "linear_interpolation"
            else:
                # Truncate
                new_weight = weight[:new_max_pos].clone()
                init_method = None

        elif self.strategy == "extrapolate":
            new_weight = torch.zeros(new_max_pos, hidden_dim, dtype=weight.dtype, device=weight.device)
            n = min(old_max_pos, new_max_pos)
            new_weight[:n] = weight[:n]

            if new_max_pos > old_max_pos:
                # Simple extrapolation: repeat the pattern
                diff = weight[-1] - weight[-2] if old_max_pos > 1 else torch.zeros_like(weight[-1])
                for i in range(old_max_pos, new_max_pos):
                    new_weight[i] = new_weight[i-1] + diff
                init_method = "linear_extrapolation"
            else:
                init_method = None

        elif self.strategy == "reinit":
            new_weight = torch.zeros(new_max_pos, hidden_dim, dtype=weight.dtype, device=weight.device)
            std = 0.02
            new_weight.normal_(mean=0.0, std=std)
            init_method = f"normal(0, {std})"

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        info = AdaptationInfo(
            original_shape=list(weight.shape),
            new_shape=list(new_shape),
            strategy=self.strategy,
            init_method=init_method
        )

        return new_weight, info


class SafeConfigModifier:
    """
    Safely modify model configurations.

    Linus principle: "Never break userspace"
    - Original config is immutable
    - All changes are tracked
    - Invalid modifications raise errors immediately
    """

    def __init__(self, original_config_path: str):
        self.original_config_path = Path(original_config_path)

        if not self.original_config_path.exists():
            raise FileNotFoundError(f"Config file not found: {original_config_path}")

        with open(self.original_config_path, 'r') as f:
            self.original_config = json.load(f)

        # Working copy
        self.config = copy.deepcopy(self.original_config)
        self.modifications = {}

    def modify_vocab_size(self, new_size: int, strategy: Literal["extend", "truncate", "resize_reinit"] = "extend", *, limit_growth=False):
        """Modify vocabulary size."""
        if type(new_size) is not int or strategy not in ("extend", "truncate", "resize_reinit"):
            raise ValueError("integer vocabulary size and known strategy required")
        if new_size < 1000 or new_size > 200000:
            raise ValueError(f"Vocab size {new_size} out of reasonable range [1000, 200000]")

        old_size = self.config.get("vocab_size", 0)

        if type(limit_growth) is not bool:
            raise ValueError("limit_growth must be Boolean")
        if limit_growth and (type(old_size) is not int or old_size < 1 or new_size > 2 * old_size):
            raise ValueError("growth requires an existing table and at most twice its size")
        if strategy == "extend" and new_size < old_size:
            raise ValueError(f"Cannot use 'extend' strategy when new_size ({new_size}) < old_size ({old_size})")

        if strategy == "truncate" and new_size > old_size:
            raise ValueError(f"Cannot use 'truncate' strategy when new_size ({new_size}) > old_size ({old_size})")

        self.config["vocab_size"] = new_size
        self.modifications["vocab_size"] = {
            "old": old_size,
            "new": new_size,
            "strategy": strategy
        }

    def modify_max_position_embeddings(self, new_size: int,
                                      strategy: Literal["interpolate", "extrapolate", "reinit"] = "interpolate"):
        """Modify maximum position embeddings."""
        if type(new_size) is not int or strategy not in ("interpolate", "extrapolate", "reinit"):
            raise ValueError("integer position capacity and known strategy required")
        if new_size < 512 or new_size > 32768:
            raise ValueError(f"Position embeddings {new_size} out of range [512, 32768]")

        old_size = self.config.get("max_position_embeddings", 0)

        self.config["max_position_embeddings"] = new_size
        self.modifications["max_position_embeddings"] = {
            "old": old_size,
            "new": new_size,
            "strategy": strategy
        }

    def modify_rope_scaling(self, rope_scaling: Optional[Dict[str, Any]]):
        """
        Modify RoPE scaling configuration.

        Note: RoPE scaling doesn't affect weight shapes, only forward pass behavior.
        """
        old_value = self.config.get("rope_scaling")

        if rope_scaling is not None:
            # Validate rope_scaling structure
            if "type" not in rope_scaling:
                raise ValueError("rope_scaling must contain 'type' field")

            if rope_scaling["type"] not in ["linear", "dynamic", "ntk"]:
                raise ValueError(f"Unsupported rope_scaling type: {rope_scaling['type']}")

            if "factor" not in rope_scaling:
                raise ValueError("rope_scaling must contain 'factor' field")

            if (type(rope_scaling["factor"]) not in (int, float) or
                    not math.isfinite(rope_scaling["factor"]) or rope_scaling["factor"] <= 0):
                raise ValueError("rope_scaling factor must be positive number")

        self.config["rope_scaling"] = copy.deepcopy(rope_scaling)
        self.modifications["rope_scaling"] = {
            "old": old_value,
            "new": rope_scaling
        }

    def get_config(self) -> dict:
        """Get the modified configuration."""
        return copy.deepcopy(self.config)

    def save_config(self, output_path: str):
        """Save modified configuration to file."""
        with open(output_path, 'w') as f:
            json.dump(self.config, f, indent=2)


class SafeWeightLoader:
    """
    Safely load weights with configuration modifications.

    Linus principle: "If you need more than 3 levels of indentation, you're screwed"
    - Flat adapter chain
    - Clear error paths
    - No nested conditionals
    """

    def __init__(self,
                 original_checkpoint: str,
                 modified_config: dict,
                 original_config: Optional[dict] = None,
                 strict: bool = True):
        self.checkpoint_path = Path(original_checkpoint)
        self.modified_config = modified_config
        self.original_config = original_config or {}
        self.strict = strict

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {original_checkpoint}")

        # Initialize adapters
        self.adapters: List[WeightAdapter] = []
        self._setup_adapters()

    def _setup_adapters(self):
        """Setup adapters based on config changes."""
        vocab_changed = (
            self.original_config.get("vocab_size") != self.modified_config.get("vocab_size")
        )

        pos_changed = (
            self.original_config.get("max_position_embeddings") !=
            self.modified_config.get("max_position_embeddings")
        )

        if vocab_changed:
            old_vocab = self.original_config.get("vocab_size", 0)
            new_vocab = self.modified_config.get("vocab_size", 0)

            if new_vocab > old_vocab:
                strategy = "extend"
            elif new_vocab < old_vocab:
                strategy = "truncate"
            else:
                strategy = "extend"

            self.adapters.append(VocabAdapter(strategy=strategy))

        if pos_changed:
            self.adapters.append(PositionEmbeddingAdapter(strategy="interpolate"))

    def _compute_expected_shape(self, param_name: str, original_shape: torch.Size) -> torch.Size:
        """Compute expected shape after config modifications."""
        shape_list = list(original_shape)

        # Vocabulary size changes
        if ("embed_tokens" in param_name or "lm_head" in param_name) and len(shape_list) == 2:
            new_vocab = self.modified_config.get("vocab_size")
            if new_vocab is not None:
                shape_list[0] = new_vocab

        # Position embedding changes
        if ("position_embed" in param_name or "pos_embed" in param_name) and len(shape_list) == 2:
            new_max_pos = self.modified_config.get("max_position_embeddings")
            if new_max_pos is not None:
                shape_list[0] = new_max_pos

        return torch.Size(shape_list)

    def load_weights(self) -> Tuple[Dict[str, torch.Tensor], LoadMetadata]:
        """
        Load and adapt weights.

        Returns:
            (state_dict, metadata)
        """
        # Load original checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Initialize tracking
        loaded_directly = []
        adapted = {}
        missing = []
        unexpected = []

        new_state_dict = {}

        old_width = self.original_config.get("hidden_size")
        new_width = self.modified_config.get("hidden_size",old_width)
        # This loader only adapts table lengths. It cannot infer a new
        # architecture for projections or norms from a changed hidden size.
        width_changed = old_width is not None and old_width != new_width
        shared_tables = {}
        # Process each parameter
        for param_name, weight in state_dict.items():
            if width_changed and weight.ndim and old_width in weight.shape:
                if self.strict:
                    raise RuntimeError(f"Shape mismatch for {param_name}: hidden_size changed from {old_width} to {new_width}")
                unexpected.append(param_name)
                continue
            expected_shape = self._compute_expected_shape(param_name, weight.shape)

            # Two names can denote the same vocabulary tensor. Adapt it once.
            alias = None
            if (weight.ndim == 2 and weight.numel() and
                    ("embed_tokens" in param_name or "lm_head" in param_name)):
                alias = (weight.data_ptr(), weight.dtype, weight.shape,
                         weight.stride(), expected_shape)
                if alias in shared_tables:
                    previous = shared_tables[alias]
                    new_state_dict[param_name] = new_state_dict[previous]
                    if previous in adapted:
                        adapted[param_name] = copy.deepcopy(adapted[previous])
                    else:
                        loaded_directly.append(param_name)
                    continue
            if expected_shape == weight.shape:
                # No adaptation needed
                new_state_dict[param_name] = weight.clone()
                loaded_directly.append(param_name)
            else:
                # Need adaptation
                adapted_weight = None
                adaptation_info = None

                for adapter in self.adapters:
                    if adapter.can_adapt(param_name, weight.shape, expected_shape):
                        adapted_weight, adaptation_info = adapter.adapt(weight, expected_shape)
                        break

                if adapted_weight is None:
                    if self.strict:
                        raise RuntimeError(
                            f"Shape mismatch for {param_name}: "
                            f"checkpoint has {weight.shape}, expected {expected_shape}. "
                            f"No adapter available. Set strict=False to skip."
                        )
                    else:
                        unexpected.append(param_name)
                        continue

                new_state_dict[param_name] = adapted_weight
                adapted[param_name] = adaptation_info.to_dict()

            if alias is not None:
                shared_tables[alias] = param_name

        # Build config changes summary
        config_changes = {}
        if self.original_config:
            for key in ["hidden_size", "vocab_size", "max_position_embeddings", "rope_scaling"]:
                old_val = self.original_config.get(key)
                new_val = self.modified_config.get(key)
                if old_val != new_val:
                    config_changes[key] = {"old": old_val, "new": new_val}

        metadata = LoadMetadata(
            loaded_directly=loaded_directly,
            adapted=adapted,
            missing=missing,
            unexpected=unexpected,
            config_changes=config_changes
        )

        return new_state_dict, metadata


def example_usage():
    """Example demonstrating the complete workflow."""
    # Create a dummy config
    config = {
        "model_type": "llama",
        "vocab_size": 32000,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "max_position_embeddings": 2048,
        "rope_scaling": None,
        "rope_theta": 10000.0
    }

    config_path = "/tmp/test_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f)

    # Create a dummy checkpoint
    checkpoint = {
        "model.embed_tokens.weight": torch.randn(32000, 4096),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(4096, 4096),
        "lm_head.weight": torch.randn(32000, 4096)
    }

    checkpoint_path = "/tmp/test_checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    # Modify configuration
    modifier = SafeConfigModifier(config_path)
    modifier.modify_vocab_size(52000, strategy="extend")
    modifier.modify_max_position_embeddings(8192, strategy="interpolate")
    modifier.modify_rope_scaling({"type": "ntk", "factor": 2.0})

    # Load weights safely
    loader = SafeWeightLoader(
        checkpoint_path,
        modified_config=modifier.get_config(),
        original_config=modifier.original_config,
        strict=True
    )

    state_dict, metadata = loader.load_weights()

    print("Metadata:", json.dumps(metadata.to_dict(), indent=2))
    print(f"\nEmbed tokens shape: {state_dict['model.embed_tokens.weight'].shape}")
    print(f"LM head shape: {state_dict['lm_head.weight'].shape}")


if __name__ == "__main__":
    example_usage()
