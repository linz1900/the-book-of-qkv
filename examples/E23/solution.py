import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from enum import Enum
import warnings


class AttentionBackend(Enum):
    """Available attention backend implementations."""
    FLASH_ATTENTION = "flash"
    PYTORCH_SDPA = "sdpa"
    STANDARD = "standard"


class FlashAttentionCompat(nn.Module):
    """
    FlashAttention compatibility layer with automatic backend selection.

    This module provides a unified interface for attention computation that
    automatically selects the best available backend (Flash Attention, PyTorch SDPA,
    or standard attention) while ensuring output consistency and correct mask semantics.
    """

    # Class-level cache for backend availability
    _backend_cache = None

    def __init__(
        self,
        dropout: float = 0.0,
        force_backend: Optional[AttentionBackend] = None,
        enable_checks: bool = True
    ):
        """
        Initialize FlashAttention compatibility layer.

        Args:
            dropout (float): Dropout probability for attention weights
            force_backend (Optional[AttentionBackend]): Force specific backend for testing
            enable_checks (bool): Enable output consistency checks during development
        """
        super().__init__()

        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        self.force_backend = force_backend
        self.enable_checks = enable_checks

        # Detect available backends once
        if FlashAttentionCompat._backend_cache is None:
            FlashAttentionCompat._backend_cache = self.check_backend_availability()

        self.available_backends = FlashAttentionCompat._backend_cache

        # Validate forced backend
        if force_backend is not None:
            backend_name = force_backend.value
            if not self.available_backends[backend_name][0]:
                warnings.warn(
                    f"Forced backend '{backend_name}' is not available: "
                    f"{self.available_backends[backend_name][1]}"
                )

    @staticmethod
    def check_backend_availability() -> dict:
        """
        Check which backends are available in current environment.

        Returns:
            dict: {backend_name: (available: bool, reason: str)}
        """
        results = {}

        # Build capability is not a promise for every query shape.
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            flash = torch.cuda.is_available() and torch.backends.cuda.is_flash_attention_available()
            results['flash'] = (bool(flash), 'built-in CUDA kernel' if flash else 'CUDA Flash unavailable')
        except (ImportError, AttributeError, RuntimeError) as e:
            results['flash'] = (False, str(e))

        # Check PyTorch SDPA (requires PyTorch >= 2.0)
        try:
            torch_version = torch.__version__.split('+')[0]
            major, minor = map(int, torch_version.split('.')[:2])
            if major >= 2:
                # Verify SDPA exists
                if hasattr(F, 'scaled_dot_product_attention'):
                    results['sdpa'] = (True, 'available')
                else:
                    results['sdpa'] = (False, 'function not found')
            else:
                results['sdpa'] = (False, f'requires PyTorch >= 2.0, found {torch_version}')
        except Exception as e:
            results['sdpa'] = (False, f'version check failed: {str(e)}')

        # Standard is always available
        results['standard'] = (True, 'always available')

        return results

    def _select_backend(
        self,
        query: torch.Tensor,
        is_causal: bool
    ) -> Tuple[AttentionBackend, Optional[str]]:
        """
        Select the best available backend for current input.

        Args:
            query: Query tensor to check device/dtype compatibility
            is_causal: Whether causal masking is requested

        Returns:
            backend: Selected backend
            reason: Reason for selection/fallback (if applicable)
        """
        # If backend is forced, use it
        if self.force_backend is not None:
            return self.force_backend, None

        # Priority: Flash Attention > SDPA > Standard

        if (self.available_backends['flash'][0] and query.is_cuda
                and query.dtype in (torch.float16, torch.bfloat16)):
            return AttentionBackend.FLASH_ATTENTION, None

        # Try PyTorch SDPA
        if self.available_backends['sdpa'][0]:
            # SDPA is available and supports most features
            return AttentionBackend.PYTORCH_SDPA, None

        # Fallback to standard
        return AttentionBackend.STANDARD, 'no optimized backend available'

    def _standard_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        Standard attention implementation (guaranteed fallback).

        This is the reference implementation that all other backends must match.
        """
        batch_size, num_heads, seq_len_q, d_k = query.shape
        seq_len_k = key.shape[2]

        # Accumulate the reference scores in at least float32.
        out_dtype = query.dtype
        if out_dtype in (torch.float16, torch.bfloat16):
            query, key, value = query.float(), key.float(), value.float()
        attn_scores = torch.matmul(query, key.transpose(-2, -1))

        # Scale by sqrt(d_k)
        attn_scores = attn_scores / (d_k ** 0.5)

        # Apply causal mask if requested
        if is_causal:
            causal_mask = torch.triu(
                torch.ones(seq_len_q, seq_len_k, dtype=torch.bool, device=query.device),
                diagonal=1
            )
            causal_mask_value = torch.zeros(
                seq_len_q, seq_len_k, dtype=query.dtype, device=query.device
            )
            causal_mask_value.masked_fill_(causal_mask, float('-inf'))

            if attn_mask is not None:
                attn_mask = attn_mask + causal_mask_value
            else:
                attn_mask = causal_mask_value

        # Apply attention mask
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask

        # Softmax
        # Do not evaluate softmax(-inf, ..., -inf), even in backward.
        blocked = torch.isneginf(attn_scores).all(dim=-1, keepdim=True)
        attn_weights = F.softmax(attn_scores.masked_fill(blocked, 0), dim=-1).masked_fill(blocked, 0)


        # Apply dropout
        if self.training and self.dropout_p > 0.0:
            attn_weights = self.dropout(attn_weights)

        # Compute output
        output = torch.matmul(attn_weights, value)

        return output.to(out_dtype)

    def _pytorch_sdpa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        PyTorch SDPA backend implementation.

        Converts masks to SDPA format and calls optimized implementation.
        """
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )

    def _flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> torch.Tensor:
        """Constrain dispatch to Flash. Failure is visible to the caller."""
        if not query.is_cuda or query.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError("Flash requires CUDA and a half-precision query")
        if attn_mask is not None:
            raise RuntimeError("Use generic SDPA for an explicit mask")
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return self._pytorch_sdpa(query, key, value, None, is_causal)

    def _check_consistency(
        self,
        output: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool
    ) -> bool:
        """
        Check if output is consistent with standard attention implementation.

        Returns:
            bool: True if outputs match within tolerance
        """
        try:
            # Compute reference using standard attention
            with torch.no_grad():
                reference_output = self._standard_attention(
                    query, key, value, attn_mask, is_causal
                )

            # Compare outputs
            is_consistent = torch.allclose(
                output,
                reference_output,
                atol=1e-4,
                rtol=1e-5
            )

            return is_consistent
        except torch.OutOfMemoryError:
            raise
        except Exception:
            # If consistency check fails, return False
            return False

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute attention with automatic backend selection.

        Args:
            query: Query tensor of shape (batch, num_heads, seq_len_q, d_k)
            key: Key tensor of shape (batch, num_heads, seq_len_k, d_k)
            value: Value tensor of shape (batch, num_heads, seq_len_v, d_v)
            attn_mask: Optional mask of shape (seq_len_q, seq_len_k) or broadcastable
                      Should use additive mask format (0 for valid, -inf for masked)
            is_causal: If True, apply causal (lower triangular) mask

        Returns:
            output: Attention output of shape (batch, num_heads, seq_len_q, d_v)
            metadata: Dict containing backend info and diagnostics
        """
        # Validate inputs
        if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            raise ValueError("query, key, value must be 4D tensors")

        if key.shape[2] != value.shape[2]:
            raise ValueError(
                f"key and value sequence lengths must match, "
                f"got {key.shape[2]} and {value.shape[2]}"
            )

        if query.shape[-1] != key.shape[-1]:
            raise ValueError(
                f"query and key dimensions must match, "
                f"got {query.shape[-1]} and {key.shape[-1]}"
            )

        if (query.shape[:2] != key.shape[:2] or key.shape[:2] != value.shape[:2]
                or not query.is_floating_point() or not query.size(-1)
                or any(x.dtype != query.dtype or x.device != query.device for x in (key, value))):
            raise ValueError("Q, K, V must share batch/head counts, floating dtype and device")
        work = torch.float64 if query.dtype == torch.float64 else torch.float32
        cap = torch.finfo(work).max
        bound = 0.0
        if query.numel() and key.numel():
            qmax = query.detach().abs().max().item()
            kmax = key.detach().abs().max().item()
            if not (qmax <= cap and kmax <= cap):
                raise ValueError("Q and K must be finite")
            bound = qmax * kmax * query.size(-1)
            if bound >= cap:
                with torch.no_grad(), torch.autocast(device_type=query.device.type, enabled=False):
                    dots = query.to(work) @ key.to(work).transpose(-1, -2)
                    if not torch.isfinite(dots).all():
                        raise ValueError("nonfinite dot product in working precision")
                    del dots
        # An explicit mask is broadcast exactly to [B,H,Tq,Tk].
        blocked = None
        if attn_mask is not None:
            if attn_mask.device != query.device:
                raise ValueError("mask device differs from query")
            if attn_mask.dtype == torch.bool:
                attn_mask = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill(
                    ~attn_mask, float("-inf"))
            elif attn_mask.is_floating_point():
                dtype = torch.float32 if query.element_size() < 4 else query.dtype
                finite = torch.isfinite(attn_mask)
                attn_mask = attn_mask.to(dtype)
                if (finite & ~torch.isfinite(attn_mask)).any():
                    raise ValueError("finite bias overflows working dtype")
                if torch.isnan(attn_mask).any() or torch.isposinf(attn_mask).any():
                    raise ValueError("mask entries must be finite or -inf")
            else:
                raise ValueError("use a boolean or floating mask")
            try:
                attn_mask = attn_mask.expand(*query.shape[:-1], key.size(-2))
            except RuntimeError as error:
                raise ValueError("mask cannot broadcast to [B,H,Tq,Tk]") from error
            if is_causal:
                future = torch.ones(query.size(-2), key.size(-2), dtype=torch.bool,
                                    device=query.device).triu(1)
                attn_mask = attn_mask.masked_fill(future, -torch.inf)
                is_causal = False
            # A finite bias can turn a finite score into -inf by overflow.
            # Use an upper bound before paying for an exceptional reference pass.
            if attn_mask.numel() and query.numel():
                bias = attn_mask.masked_fill(~torch.isfinite(attn_mask), 0)
                if bound + bias.abs().max().item() >= cap:
                    with torch.no_grad(), torch.autocast(device_type=query.device.type, enabled=False):
                        scores = query.to(work) @ key.to(work).transpose(-1, -2)
                        combined = scores / (query.size(-1) ** 0.5) + attn_mask
                        if (torch.isfinite(attn_mask) & ~torch.isfinite(combined)).any():
                            raise ValueError("nonfinite visible score after adding bias")
            blocked = torch.isneginf(attn_mask).all(dim=-1, keepdim=True)
            attn_mask = attn_mask.masked_fill(blocked, 0.0)

        # Select backend
        backend, fallback_reason = self._select_backend(query, is_causal)

        metadata = {
            'backend': backend,
        }

        if fallback_reason:
            metadata['fallback_reason'] = fallback_reason

        choices = [backend]
        if backend == AttentionBackend.FLASH_ATTENTION and self.available_backends["sdpa"][0]:
            choices.append(AttentionBackend.PYTORCH_SDPA)
        if backend != AttentionBackend.STANDARD:
            choices.append(AttentionBackend.STANDARD)
        methods = {AttentionBackend.FLASH_ATTENTION: self._flash_attention,
                   AttentionBackend.PYTORCH_SDPA: self._pytorch_sdpa,
                   AttentionBackend.STANDARD: self._standard_attention}
        errors = []
        metadata["attempts"] = []
        for current in choices:
            metadata["attempts"].append(current.value)
            try:
                output = methods[current](query, key, value, attn_mask, is_causal)
                if self.enable_checks and not self.training:
                    passed = self._check_consistency(output, query, key, value, attn_mask, is_causal)
                    metadata["consistency_check_passed"] = passed
                    if not passed:
                        raise RuntimeError("reference tolerance exceeded")
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, ImportError, AttributeError, NotImplementedError) as e:
                errors.append(f"{current.value}: {e}")
                if current == AttentionBackend.STANDARD:
                    raise RuntimeError(" | ".join(errors)) from e
                continue
            metadata["backend"] = current
            if errors:
                metadata["fallback_reason"] = " | ".join(errors)
            if blocked is not None:
                output = output.masked_fill(blocked, 0.0)
            break

        return output, metadata


def flash_attention_compat(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    training: bool = True,
    force_backend: Optional[AttentionBackend] = None
) -> Tuple[torch.Tensor, dict]:
    """
    Functional interface for FlashAttention compatibility layer.

    Args:
        query: Query tensor of shape (batch, num_heads, seq_len_q, d_k)
        key: Key tensor of shape (batch, num_heads, seq_len_k, d_k)
        value: Value tensor of shape (batch, num_heads, seq_len_v, d_v)
        attn_mask: Optional mask of shape (seq_len_q, seq_len_k) or broadcastable
        dropout_p: Dropout probability
        is_causal: Whether to apply causal masking
        training: Whether in training mode
        force_backend: Force specific backend

    Returns:
        output: Attention output
        metadata: Backend metadata
    """
    attention = FlashAttentionCompat(
        dropout=dropout_p,
        force_backend=force_backend,
        enable_checks=False
    )

    if training:
        attention.train()
    else:
        attention.eval()

    return attention(query, key, value, attn_mask=attn_mask, is_causal=is_causal)
