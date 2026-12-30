"""
Solution for E103: Modality-Specific Adapters
LoRA-style adapters per modality with shared backbone.
"""

import torch
import torch.nn as nn
from typing import Dict, List


class LoRAAdapter(nn.Module):
    """Low-rank adapter for parameter-efficient fine-tuning."""

    def __init__(self, input_dim: int, output_dim: int, rank: int = 8, alpha: float = 1.0):
        super().__init__()
        if type(rank) is not int or rank <= 0:
            raise ValueError("adapter rank must be a positive integer")
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.randn(input_dim, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply LoRA adaptation.

        Args:
            x: (B, ..., input_dim)

        Returns:
            adapted: (B, ..., output_dim) - only the delta
        """
        # x @ A @ B
        adapted = (x @ self.lora_A @ self.lora_B) * self.scaling
        return adapted


class ModalitySpecificAdapterLayer(nn.Module):
    """Single layer with modality-specific adapters."""

    def __init__(
        self,
        hidden_dim: int,
        modalities: List[str],
        adapter_rank: int = 8,
        adapter_alpha: float = 1.0
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modalities = modalities

        # Shared backbone projection (frozen during adapter training)
        self.backbone = nn.Linear(hidden_dim, hidden_dim)
        self.freeze_backbone()

        # Modality-specific adapters
        self.adapters = nn.ModuleDict({
            modality: LoRAAdapter(hidden_dim, hidden_dim, adapter_rank, adapter_alpha)
            for modality in modalities
        })

    def forward(
        self,
        x: torch.Tensor,
        modality: str | list[str] | tuple[str, ...]
    ) -> torch.Tensor:
        """
        Forward pass with modality-specific adaptation.

        Args:
            x: (B, ..., hidden_dim) input features
            modality: Which modality adapter to use

        Returns:
            output: (B, ..., hidden_dim) adapted features
        """
        # Backbone (shared)
        backbone_out = self.backbone(x)

        # Add modality-specific adaptation
        if isinstance(modality, (list, tuple)):
            if len(modality) != x.size(0) or any(m not in self.adapters for m in modality):
                raise ValueError("one registered modality per batch row required")
            # Route by name, then scatter residuals back to the original row order.
            output = backbone_out
            for name, adapter in self.adapters.items():
                rows = [i for i, m in enumerate(modality) if m == name]
                if rows:
                    idx = torch.tensor(rows, device=x.device)
                    delta = adapter(x.index_select(0, idx))
                    output = output.index_add(0, idx, delta)
            return output
        if modality in self.adapters:
            adapter_delta = self.adapters[modality](x)
            output = backbone_out + adapter_delta
        else:
            output = backbone_out

        return output

    def freeze_backbone(self):
        """Freeze backbone parameters, only train adapters."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True


class MultiModalityAdapterModel(nn.Module):
    """Complete model with modality-specific adapters."""

    def __init__(
        self,
        input_dims: Dict[str, int],
        hidden_dim: int = 512,
        num_layers: int = 2,
        adapter_rank: int = 8,
        fusion_mode: str = "attention"
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modalities = list(input_dims.keys())
        if fusion_mode not in {"concat","average","attention","weighted"}:
            raise ValueError("unknown fusion mode")
        if not input_dims or num_layers < 1:
            raise ValueError("at least one modality and layer required")
        self.fusion_mode = fusion_mode

        # Modality-specific input projections
        self.input_projs = nn.ModuleDict({
            modality: nn.Linear(dim, hidden_dim)
            for modality, dim in input_dims.items()
        })

        # Adapter layers
        self.adapter_layers = nn.ModuleList([
            ModalitySpecificAdapterLayer(hidden_dim, self.modalities, adapter_rank)
            for _ in range(num_layers)
        ])

        # Fusion mechanism
        if fusion_mode == "attention":
            self.fusion_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        elif fusion_mode == "weighted":
            self.fusion_weights = nn.Parameter(torch.ones(len(self.modalities)) / len(self.modalities))

    def encode_modality(
        self,
        features: torch.Tensor,
        modality: str
    ) -> torch.Tensor:
        """
        Encode features for specific modality.

        Args:
            features: (B, N, d_m) modality-specific features
            modality: Modality name

        Returns:
            encoded: (B, N, hidden_dim)
        """
        # Project to hidden dim
        x = self.input_projs[modality](features)

        # Pass through adapter layers
        for layer in self.adapter_layers:
            x = layer(x, modality)
            x = torch.nn.functional.gelu(x)

        return x

    def fuse_modalities(
        self,
        modality_features: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Fuse features from multiple modalities.

        Args:
            modality_features: Dict of {modality: (B, N_m, hidden_dim)}

        Returns:
            fused: (B, N_total, hidden_dim) or (B, hidden_dim)
        """
        if not modality_features or set(modality_features) - set(self.modalities):
            raise ValueError("need a nonempty subset of configured modalities")
        if any(x.ndim != 3 or not x.size(1) for x in modality_features.values()):
            raise ValueError("omit absent modalities rather than supplying empty tokens")
        # Keep configured order even if the caller passed an unordered subset.
        active = [i for i, m in enumerate(self.modalities) if m in modality_features]
        modality_features = {self.modalities[i]: modality_features[self.modalities[i]]
                             for i in active}
        if self.fusion_mode == "concat":
            # Concatenate along sequence dimension
            return torch.cat(list(modality_features.values()), dim=1)

        elif self.fusion_mode == "average":
            # Average pool and mean
            pooled = [f.mean(dim=1) for f in modality_features.values()]
            return torch.stack(pooled, dim=0).mean(dim=0)

        elif self.fusion_mode == "attention":
            # Use cross-attention to fuse
            # Stack all modality features
            stacked = torch.cat(list(modality_features.values()), dim=1)  # (B, sum(N_m), d)

            # Self-attention fusion
            fused, _ = self.fusion_attn(stacked, stacked, stacked)
            return fused

        elif self.fusion_mode == "weighted":
            # Weighted sum based on learned weights
            pooled = [f.mean(dim=1) for f in modality_features.values()]
            stacked = torch.stack(pooled, dim=1)  # (B, num_modalities, d)

            weights = torch.softmax(self.fusion_weights[active], dim=0)
            fused = (stacked * weights.view(1, -1, 1)).sum(dim=1)  # (B, d)
            return fused

    def forward(
        self,
        modality_inputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Forward pass with multiple modalities.

        Args:
            modality_inputs: Dict of {modality: (B, N_m, d_m) features}

        Returns:
            fused_output: Fused multimodal representation
        """
        # Encode each modality
        encoded = {}
        for modality, features in modality_inputs.items():
            encoded[modality] = self.encode_modality(features, modality)

        # Fuse modalities
        fused = self.fuse_modalities(encoded)

        return fused

    def forward_mixed(self, rows):
        """A list of modality dictionaries, each with a singleton batch axis.

        Each example may have a different subset of inputs or token count.
        Return one tensor per example to avoid padding sequence outputs.
        """
        result = []
        for row in rows:
            if not row or any(x.ndim != 3 or x.size(0) != 1 for x in row.values()):
                raise ValueError("each row needs at least one [1,N,D] tensor")
            result.append(self(row))
        return result

    def freeze_backbone_layers(self):
        """Freeze shared linear layers. Use get_adapter_parameters for adapter-only SGD."""
        for layer in self.adapter_layers:
            layer.freeze_backbone()

    def get_adapter_parameters(self):
        """Get only adapter parameters for optimization."""
        adapter_params = []
        for layer in self.adapter_layers:
            for modality_adapter in layer.adapters.values():
                adapter_params.extend(list(modality_adapter.parameters()))
        return adapter_params


def create_modality_adapter_model(
    input_dims: Dict[str, int],
    hidden_dim: int = 512,
    adapter_rank: int = 8
) -> MultiModalityAdapterModel:
    """
    Factory function to create adapter model.

    Args:
        input_dims: Dict of {modality: input_dim}
        hidden_dim: Hidden dimension
        adapter_rank: LoRA rank

    Returns:
        Complete adapter model
    """
    return MultiModalityAdapterModel(
        input_dims=input_dims,
        hidden_dim=hidden_dim,
        adapter_rank=adapter_rank
    )
