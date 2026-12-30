"""
Q02: Special Token Addition and Embedding Resize - Reference Solution

This solution demonstrates production-grade implementation of special token addition
with proper weight preservation, initialization, and save/load consistency.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer
from typing import List, Tuple, Optional
import os
import math
import shutil


def add_special_tokens_and_resize(
    model: nn.Module,
    tokenizer: PreTrainedTokenizer,
    special_tokens: List[str],
    save_path: str
) -> Tuple[nn.Module, PreTrainedTokenizer]:
    """
    Add special tokens to tokenizer and resize model embeddings.

    This is the production-grade implementation that:
    1. Preserves existing token embeddings exactly
    2. Initializes new embeddings with matching statistics
    3. Handles both tied and untied weights
    4. Ensures save/load consistency

    Args:
        model: Pretrained model with embedding layers
        tokenizer: Pretrained tokenizer
        special_tokens: List of special tokens to add
        save_path: Directory to save updated model and tokenizer

    Returns:
        (updated_model, updated_tokenizer)
    """
    # Step 1: Store original vocab size and embedding weights
    original_vocab_size = len(tokenizer)

    # Get original embedding weights for verification
    input_embeddings = model.get_input_embeddings()
    original_input_weights = input_embeddings.weight.data.clone()

    # Also get output embeddings (LM head) if they exist
    try:
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is not None:
            original_output_weights = output_embeddings.weight.data.clone()
            has_output_embeddings = True
        else:
            has_output_embeddings = False
    except AttributeError:
        has_output_embeddings = False

    # Step 2: Add special tokens to tokenizer
    # Use add_tokens for special tokens that aren't in the standard special tokens dict
    tokenizer.add_tokens(special_tokens, special_tokens=True)
    # A token already in the vocabulary may only change designation.
    num_added = len(tokenizer) - original_vocab_size

    if num_added == 0:
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        return model, tokenizer

    # Step 3: Get new vocab size
    new_vocab_size = len(tokenizer)
    assert new_vocab_size == original_vocab_size + num_added, \
        f"Expected {original_vocab_size + num_added} tokens, got {new_vocab_size}"

    # Step 4: Resize model embeddings
    # This handles both input embeddings and output embeddings (LM head)
    model.resize_token_embeddings(new_vocab_size, mean_resizing=False)

    # Step 5: Verify weight preservation
    resized_input_embeddings = model.get_input_embeddings()

    # Check that original embeddings are preserved
    preserved = verify_embedding_preservation(
        original_input_weights,
        resized_input_embeddings.weight.data,
        original_vocab_size,
        atol=1e-6
    )

    if not preserved:
        raise RuntimeError("Original embeddings were not preserved during resize!")

    # Step 6: Initialize new token embeddings
    # Initialize using statistics from existing embeddings
    initialize_new_embeddings(
        resized_input_embeddings,
        original_vocab_size,
        new_vocab_size
    )

    # Also initialize output embeddings if they exist and are not tied
    if has_output_embeddings:
        resized_output_embeddings = model.get_output_embeddings()

        # Check if weights are tied
        are_tied = (resized_input_embeddings.weight.data_ptr() ==
                   resized_output_embeddings.weight.data_ptr())

        if not are_tied:
            # Verify preservation for output embeddings too
            preserved_output = verify_embedding_preservation(
                original_output_weights,
                resized_output_embeddings.weight.data,
                original_vocab_size,
                atol=1e-6
            )

            if not preserved_output:
                raise RuntimeError("Original output embeddings were not preserved!")

            # Initialize new output embeddings
            initialize_new_embeddings(
                resized_output_embeddings,
                original_vocab_size,
                new_vocab_size
            )

    # Step 7: Save model and tokenizer
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print(f"Successfully added {num_added} special tokens")
    print(f"Vocab size: {original_vocab_size} → {new_vocab_size}")
    print(f"Model and tokenizer saved to {save_path}")

    return model, tokenizer


def verify_embedding_preservation(
    original_embeddings: torch.Tensor,
    resized_embeddings: torch.Tensor,
    original_vocab_size: int,
    atol: float = 1e-6
) -> bool:
    """
    Verify that original embeddings are preserved after resize.

    Args:
        original_embeddings: Original embedding weights [V, d]
        resized_embeddings: Resized embedding weights [V+k, d]
        original_vocab_size: Number of original tokens V
        atol: Absolute tolerance for comparison

    Returns:
        True if preservation verified, False otherwise
    """
    # Extract the portion that should match original
    preserved_portion = resized_embeddings[:original_vocab_size]

    # Check if they match within tolerance
    max_diff = torch.max(torch.abs(original_embeddings[:original_vocab_size] - preserved_portion)).item()

    if not math.isfinite(max_diff) or max_diff > atol:
        print(f"Warning: Max difference in preserved embeddings: {max_diff:.2e} > {atol:.2e}")
        return False

    return True


def initialize_new_embeddings(
    embedding_layer: nn.Embedding,
    original_vocab_size: int,
    new_vocab_size: int
) -> None:
    """
    Initialize new token embeddings using statistics from existing embeddings.

    This ensures new embeddings have similar distribution to existing ones,
    which helps with training stability.

    Args:
        embedding_layer: The embedding layer to initialize
        original_vocab_size: Number of original tokens
        new_vocab_size: Total vocab size after adding tokens

    Implementation:
        - Calculate mean and std from existing embeddings
        - Initialize new embeddings with N(mean, std)
        - Modify in-place
    """
    num_new_tokens = new_vocab_size - original_vocab_size

    if num_new_tokens <= 0:
        return

    # Get existing embeddings
    existing_embeddings = embedding_layer.weight.data[:original_vocab_size]

    # Calculate statistics from existing embeddings
    embedding_mean = existing_embeddings.mean(dim=0, keepdim=True)  # [1, d]
    embedding_std = existing_embeddings.std(dim=0, keepdim=True, correction=int(original_vocab_size>1))    # [1, d]

    # Initialize new embeddings
    # Sample from normal distribution with matching statistics
    new_embeddings = torch.randn(
        num_new_tokens,
        embedding_layer.weight.shape[1],
        device=embedding_layer.weight.device,
        dtype=embedding_layer.weight.dtype
    )

    # Scale and shift to match statistics
    # new_embeddings = new_embeddings * std + mean
    new_embeddings = new_embeddings * embedding_std + embedding_mean

    # Assign to the embedding layer (in-place)
    embedding_layer.weight.data[original_vocab_size:new_vocab_size] = new_embeddings


def load_and_verify_consistency(
    save_path: str,
    original_model: nn.Module,
    atol: float = 1e-5
) -> bool:
    """
    Load saved model and verify consistency.

    This ensures that the save/load cycle preserves weights correctly.

    Args:
        save_path: Directory where model was saved
        original_model: The model before saving (for comparison)
        atol: Absolute tolerance for weight comparison

    Returns:
        True if loaded weights match original, False otherwise
    """
    # Load the model from save_path
    try:
        loaded_model = AutoModelForCausalLM.from_pretrained(save_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

    # Get embeddings from both models
    original_embeddings = original_model.get_input_embeddings().weight.data
    loaded_embeddings = loaded_model.get_input_embeddings().weight.data

    # Check shapes match
    if original_embeddings.shape != loaded_embeddings.shape:
        print(f"Shape mismatch: {original_embeddings.shape} vs {loaded_embeddings.shape}")
        return False

    # Check weights match within tolerance
    max_diff = torch.max(torch.abs(original_embeddings.cpu() - loaded_embeddings.cpu())).item()

    if not math.isfinite(max_diff) or max_diff > atol:
        print(f"Weight mismatch: max difference = {max_diff:.2e} > {atol:.2e}")
        return False

    # Also check output embeddings if they exist
    try:
        original_output = original_model.get_output_embeddings()
        loaded_output = loaded_model.get_output_embeddings()

        if (original_output is None) != (loaded_output is None):
            return False
        if original_output is not None and loaded_output is not None:
            original_out_weights = original_output.weight.data
            loaded_out_weights = loaded_output.weight.data

            if original_out_weights.shape != loaded_out_weights.shape:
                return False
            max_diff_out = torch.max(torch.abs(original_out_weights.cpu() - loaded_out_weights.cpu())).item()

            if not math.isfinite(max_diff_out) or max_diff_out > atol:
                print(f"Output weight mismatch: {max_diff_out:.2e} > {atol:.2e}")
                return False
    except AttributeError:
        pass  # Model doesn't have output embeddings

    return True


def get_embedding_statistics(embedding_layer: nn.Embedding) -> dict:
    """
    Helper function to get statistics of embedding layer.

    Returns:
        Dictionary with mean, std, min, max of embeddings
    """
    weights = embedding_layer.weight.data

    return {
        "mean": weights.mean().item(),
        "std": weights.std().item(),
        "min": weights.min().item(),
        "max": weights.max().item(),
        "shape": tuple(weights.shape)
    }


# Example usage and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Q02: Special Token Addition - Reference Solution")
    print("=" * 80)

    # Load a small pretrained model for testing
    model_name = "gpt2"
    print(f"\nLoading model: {model_name}")

    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Print original statistics
    print(f"\nOriginal vocab size: {len(tokenizer)}")
    original_stats = get_embedding_statistics(model.get_input_embeddings())
    print(f"Original embedding stats: {original_stats}")

    # Special tokens to add
    special_tokens = ["<image>", "<video>", "<audio>"]
    print(f"\nAdding special tokens: {special_tokens}")

    # Add tokens and resize
    import tempfile
    save_path = tempfile.mkdtemp(prefix="updated_model_")
    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    # Print updated statistics
    print(f"\nNew vocab size: {len(updated_tokenizer)}")
    new_stats = get_embedding_statistics(updated_model.get_input_embeddings())
    print(f"Updated embedding stats: {new_stats}")

    # Verify save/load consistency
    print("\nVerifying save/load consistency...")
    is_consistent = load_and_verify_consistency(save_path, updated_model, atol=1e-5)

    if is_consistent:
        print("✓ Save/load consistency verified!")
    else:
        print("✗ Save/load consistency check failed!")

    # Test tokenization with new tokens
    print("\nTesting new tokens:")
    test_text = "This is an <image> and a <video> with <audio>"
    tokens = updated_tokenizer.tokenize(test_text)
    print(f"Tokenized: {tokens}")

    # Clean up
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
        print(f"\nCleaned up: {save_path}")

    print("\n" + "=" * 80)
    print("Solution test completed successfully!")
    print("=" * 80)
