"""Pytest adaptation of the private evaluation, preserving the named scenarios.

Each test loads a fresh local model. All comparisons fail directly under pytest.
No download, cached pretrained weights or external scoring harness are required.
"""
import pytest
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel,
    GPT2TokenizerFast,
)

from solution import add_special_tokens_and_resize, load_and_verify_consistency


@pytest.fixture(scope="module")
def model_folder(tmp_path_factory):
    """Build a one-layer random GPT-2 and a byte-level tokenizer from scratch."""
    folder = tmp_path_factory.mktemp("mini_gpt")
    corpus = [
        "A small model sees a sequence. The next token may be a letter or number.",
        "This is a sample of local test data for training. An answer can have several words.",
        "Hello world! How are you today? A turn may contain a short question.",
        "Machine learning models are trained on text. A tokenizer encodes input and output.",
        "Please write an example and explain it. The number is 1234567890.",
    ]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=480, min_frequency=1,
                            special_tokens=["<|endoftext|>"])
    bpe.save_model(str(folder))
    tokenizer = GPT2TokenizerFast(
        vocab_file=str(folder / "vocab.json"), merges_file=str(folder / "merges.txt"),
        model_max_length=1024,
    )
    tokenizer.save_pretrained(folder)
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=1024, n_embd=32, n_layer=1, n_head=2,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        GPT2LMHeadModel(config).save_pretrained(folder)
    return folder


@pytest.fixture
def pair(model_folder):
    # No state sharing, even if a previous test resized its vocabulary.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        model = AutoModelForCausalLM.from_pretrained(model_folder, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_folder, local_files_only=True)
        yield model.eval(), tokenizer


def test_single_token_addition(pair, tmp_path):
    """Test adding a single special token"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    original_embedding_size = model.get_input_embeddings().weight.shape[0]

    save_path = str(tmp_path / "saved")

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, ["<image>"], save_path
    )

    new_vocab_size = len(updated_tokenizer)
    new_embedding_size = updated_model.get_input_embeddings().weight.shape[0]

    # Verify sizes
    assert new_vocab_size == original_vocab_size + 1
    assert new_embedding_size == new_vocab_size


    assert original_embedding_size == original_vocab_size


def test_multiple_token_addition(pair, tmp_path):
    """Test adding multiple special tokens at once"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    special_tokens = ["<image>", "<video>", "<audio>", "<sep>", "<cls>"]

    save_path = str(tmp_path / "saved")

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    new_vocab_size = len(updated_tokenizer)
    new_embedding_size = updated_model.get_input_embeddings().weight.shape[0]

    assert new_vocab_size == original_vocab_size + len(special_tokens)
    assert new_embedding_size == new_vocab_size

    # Verify all tokens are in tokenizer
    for token in special_tokens:
        token_id = updated_tokenizer.convert_tokens_to_ids(token)
        assert token_id != updated_tokenizer.unk_token_id, f"Token {token} not added"


def test_weight_preservation_strict(pair, tmp_path):
    """Test that original weights are preserved with strict tolerance"""
    model, tokenizer = pair

    # Clone original weights
    original_input = model.get_input_embeddings().weight.data.clone()
    original_output = model.get_output_embeddings().weight.data.clone()
    original_vocab_size = len(tokenizer)

    save_path = str(tmp_path / "saved")

    updated_model, _ = add_special_tokens_and_resize(
        model, tokenizer, ["<tok1>", "<tok2>"], save_path
    )

    # Get updated weights
    updated_input = updated_model.get_input_embeddings().weight.data
    updated_output = updated_model.get_output_embeddings().weight.data

    # Check preservation with strict tolerance (1e-5)
    input_diff = torch.max(torch.abs(
        original_input - updated_input[:original_vocab_size]
    )).item()

    output_diff = torch.max(torch.abs(
        original_output - updated_output[:original_vocab_size]
    )).item()

    strict_tolerance = 1e-5

    assert input_diff < strict_tolerance, \
        f"Input embedding diff {input_diff:.2e} exceeds {strict_tolerance:.2e}"

    assert output_diff < strict_tolerance, \
        f"Output embedding diff {output_diff:.2e} exceeds {strict_tolerance:.2e}"


def test_embedding_initialization_statistics(pair, tmp_path):
    """Test that new embeddings are initialized with correct statistics"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    original_embeddings = model.get_input_embeddings().weight.data

    # Calculate original statistics per dimension
    original_mean = original_embeddings.mean(dim=0)  # [d]
    original_std = original_embeddings.std(dim=0)    # [d]

    save_path = str(tmp_path / "saved")

    # Add 10 new tokens to get better statistics
    new_tokens = [f"<special_{i}>" for i in range(10)]
    updated_model, _ = add_special_tokens_and_resize(
        model, tokenizer, new_tokens, save_path
    )

    # Get new embeddings
    new_embeddings = updated_model.get_input_embeddings().weight.data[original_vocab_size:]

    # Calculate new statistics per dimension
    new_mean = new_embeddings.mean(dim=0)  # [d]
    new_std = new_embeddings.std(dim=0)    # [d]

    # Check that dimension-wise statistics are similar
    # We expect initialization to roughly match per-dimension statistics
    mean_diff = torch.abs(new_mean - original_mean).mean().item()
    std_diff = torch.abs(new_std - original_std).mean().item()

    # Allow some variance in initialization
    # Mean should be close, std can vary more
    assert mean_diff < 0.5, f"Mean difference {mean_diff:.4f} too large"
    assert std_diff < 1.0, f"Std difference {std_diff:.4f} too large"

    # Ten rows are noisy. Normalize by the actual per-column scales
    # instead of comparing the model's ~0.0004 variance to a fixed 0.01.
    assert new_embeddings.shape == (10, model.config.n_embd)
    assert torch.isfinite(new_embeddings).all()
    assert (new_std > 0).all()
    assert ((new_mean - original_mean).abs() / original_std).mean() < 0.5
    assert ((new_std - original_std).abs() / original_std).mean() < 0.5
    ratio = new_std.square().mean() / original_std.square().mean()
    assert 0.65 < ratio.item() < 1.35


def test_save_load_exact_consistency(pair, tmp_path):
    """Test that save/load cycle preserves weights exactly"""
    model, tokenizer = pair

    save_path = str(tmp_path / "saved")

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, ["<tok1>", "<tok2>", "<tok3>"], save_path
    )

    # Get weights before save
    weights_before = updated_model.get_input_embeddings().weight.data.clone()

    # Verify using the consistency function
    is_consistent = load_and_verify_consistency(save_path, updated_model, atol=1e-5)

    assert is_consistent, "Load/save consistency check failed"

    # Also manually load and check
    loaded_model = AutoModelForCausalLM.from_pretrained(save_path)
    loaded_tokenizer = AutoTokenizer.from_pretrained(save_path)

    weights_after = loaded_model.get_input_embeddings().weight.data

    max_diff = torch.max(torch.abs(weights_before - weights_after)).item()

    assert max_diff < 1e-5, f"Max diff after load: {max_diff:.2e}"

    # Verify tokenizer consistency
    assert len(loaded_tokenizer) == len(updated_tokenizer)


def test_empty_token_list(pair, tmp_path):
    """Test handling of empty token list"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    save_path = str(tmp_path / "saved")

    # Should handle empty list gracefully
    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, [], save_path
    )

    # Vocab size should remain unchanged
    assert len(updated_tokenizer) == original_vocab_size


def test_duplicate_tokens(pair, tmp_path):
    """Test handling of duplicate token names"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    save_path = str(tmp_path / "saved")

    # Add same token multiple times
    special_tokens = ["<image>", "<image>", "<video>"]

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    # Should only add unique tokens
    # Note: add_tokens() typically handles duplicates, adding only unique ones
    new_vocab_size = len(updated_tokenizer)

    assert new_vocab_size == original_vocab_size + 2


def test_large_batch_tokens(pair, tmp_path):
    """Test adding a large batch of tokens"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    save_path = str(tmp_path / "saved")

    # Add 100 tokens
    special_tokens = [f"<special_{i}>" for i in range(100)]

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    new_vocab_size = len(updated_tokenizer)

    assert new_vocab_size == original_vocab_size + 100

    # Verify embedding shape
    assert updated_model.get_input_embeddings().weight.shape[0] == new_vocab_size


def test_special_characters_in_tokens(pair, tmp_path):
    """Test tokens with special characters"""
    model, tokenizer = pair

    save_path = str(tmp_path / "saved")

    # Tokens with various special characters
    special_tokens = [
        "<img>",
        "[IMG]",
        "{video}",
        "|AUDIO|",
        "<<special>>"
    ]

    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    # Verify all tokens can be encoded/decoded
    for token in special_tokens:
        token_id = updated_tokenizer.convert_tokens_to_ids(token)
        decoded = updated_tokenizer.decode([token_id])
        # Token should be in the decoded string
        assert token in decoded or token.strip('<>[]{}|') in decoded


def test_tied_weights_handling(pair, tmp_path):
    """Test that tied weights between input and output embeddings are handled"""
    model, tokenizer = pair

    save_path = str(tmp_path / "saved")

    # Check if weights are tied initially
    input_emb = model.get_input_embeddings()
    output_emb = model.get_output_embeddings()

    are_tied = (input_emb.weight.data_ptr() == output_emb.weight.data_ptr())

    updated_model, _ = add_special_tokens_and_resize(
        model, tokenizer, ["<tok1>"], save_path
    )

    # Check if tying is preserved
    updated_input = updated_model.get_input_embeddings()
    updated_output = updated_model.get_output_embeddings()

    updated_tied = (updated_input.weight.data_ptr() == updated_output.weight.data_ptr())

    # Tying should be preserved
    assert are_tied == updated_tied, "Weight tying status changed"


def test_tokenization_inference(pair, tmp_path):
    """Test that model can perform inference with new tokens"""
    model, tokenizer = pair

    # Set pad token if not exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    save_path = str(tmp_path / "saved")

    special_tokens = ["<image>", "<video>"]
    updated_model, updated_tokenizer = add_special_tokens_and_resize(
        model, tokenizer, special_tokens, save_path
    )

    # Test inference with new tokens
    test_text = "This is an <image> and a <video>"
    inputs = updated_tokenizer(test_text, return_tensors="pt")

    # Should not raise an error
    with torch.no_grad():
        outputs = updated_model(**inputs)

    # Check output shape
    assert outputs.logits.shape[-1] == len(updated_tokenizer)


def test_multiple_resize_operations(pair, tmp_path):
    """Test multiple resize operations in sequence"""
    model, tokenizer = pair

    original_vocab_size = len(tokenizer)
    save_path = str(tmp_path / "saved")

    # First resize
    model, tokenizer = add_special_tokens_and_resize(
        model, tokenizer, ["<tok1>"], save_path + "_1"
    )

    # Second resize
    model, tokenizer = add_special_tokens_and_resize(
        model, tokenizer, ["<tok2>"], save_path + "_2"
    )

    # Third resize
    model, tokenizer = add_special_tokens_and_resize(
        model, tokenizer, ["<tok3>"], save_path + "_3"
    )

    final_vocab_size = len(tokenizer)

    # Should have added 3 tokens total
    assert final_vocab_size == original_vocab_size + 3


def test_memory_efficiency(pair, tmp_path):
    """Test that resize doesn't create unnecessary copies"""
    model, tokenizer = pair

    save_path = str(tmp_path / "saved")

    before = sum(p.numel() for p in model.parameters())
    width = model.get_input_embeddings().weight.shape[1]
    updated_model, _ = add_special_tokens_and_resize(
        model, tokenizer, ["<tok1>", "<tok2>"], save_path
    )
    # Two additional rows in one shared table. This checks retained
    # parameters and device placement, not peak process memory.
    assert updated_model.get_input_embeddings().weight.device.type == "cpu"
    assert sum(p.numel() for p in updated_model.parameters()) == before + 2 * width
