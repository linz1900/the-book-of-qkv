"""Pytest adaptation of the private evaluation, preserving the named scenarios.

Each test loads a fresh local model. All comparisons fail directly under pytest.
No download, cached pretrained weights or external scoring harness are required.
"""
import os
import time
from statistics import median

import pytest
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel,
    GPT2TokenizerFast,
)

from solution import MultiTurnDialogue, MultiTurnDialogueWithSystemPrompt


@pytest.fixture(scope="module", autouse=True)
def single_thread_cpu():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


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


def test_correctness_multi_turn(pair):
    """Test correctness of multi-turn generation."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=512)

    # Generate 3 turns
    responses = []
    inputs = ["Hello", "How are you?", "Tell me a joke"]

    for inp in inputs:
        response = dialogue.add_turn(inp, max_new_tokens=10)
        responses.append(response)

    # Verify all responses are non-empty strings
    assert all(isinstance(r, str) and len(r) > 0 for r in responses), \
        "All responses should be non-empty strings"

    # Verify cache info is correct
    info = dialogue.get_cache_info()
    assert info['num_turns'] == 3, f"Expected 3 turns, got {info['num_turns']}"
    assert info['current_length'] > 0, "Cache should have content"


def test_cache_length_accuracy(pair):
    """Test that cache length tracking is accurate."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=512)

    # Turn 1
    dialogue.add_turn("Test input one", max_new_tokens=5)
    cache_len_1 = dialogue.get_cache_info()['current_length']
    actual_len_1 = dialogue.input_ids_history.shape[1]

    assert cache_len_1 == actual_len_1, \
        f"Cache length mismatch: reported {cache_len_1}, actual {actual_len_1}"

    # Turn 2
    dialogue.add_turn("Test input two", max_new_tokens=5)
    cache_len_2 = dialogue.get_cache_info()['current_length']
    actual_len_2 = dialogue.input_ids_history.shape[1]

    assert cache_len_2 == actual_len_2, \
        f"Cache length mismatch: reported {cache_len_2}, actual {actual_len_2}"
    assert cache_len_2 > cache_len_1, "Cache should grow after each turn"


def test_truncation_correctness(pair):
    """Test that truncation maintains valid state."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=60)

    # Force truncation with many turns
    for i in range(10):
        response = dialogue.add_turn(f"Message number {i}", max_new_tokens=8)

        # After each turn, verify state is valid
        info = dialogue.get_cache_info()
        cache_len = info['current_length']
        history_len = dialogue.input_ids_history.shape[1]

        assert cache_len == history_len, \
            f"Turn {i}: Cache/history mismatch: {cache_len} vs {history_len}"
        assert cache_len <= info['max_length'], \
            f"Turn {i}: Cache exceeds max_length: {cache_len} > {info['max_length']}"

    # Should have triggered truncation
    final_info = dialogue.get_cache_info()
    assert final_info['truncation_count'] > 0, "Should have truncated at least once"


def test_cache_reuse_efficiency(pair):
    """Hold all turns and generated tokens constant. Check real work avoided.

    Set MLE_E62_STRICT_TIMING=1 to additionally require the original 1.5x
    speedup. Work saved and elapsed time are separate claims.
    """
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    def conversation(rebuild):
        dialogue = MultiTurnDialogue(model, tokenizer, max_length=512)
        trace = []
        for i in range(5):
            if rebuild:
                # Keep the full transcript, including the assistant's words.
                dialogue.past_key_values = None
            reply = dialogue.add_turn(f"Turn {i}", max_new_tokens=10)
            trace.append((reply, dialogue.input_ids_history))
        return trace

    def check_trace(trace, expected):
        assert len(trace) == len(expected) == 5
        for (text, ids), (gold, ref) in zip(trace, expected):
            assert text == gold
            assert torch.equal(ids, ref)

    def measure_tokens(rebuild):
        sizes = []

        def capture(module, args, kwargs):
            sizes.append(kwargs["input_ids"].shape[1])

        handle = model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            trace = conversation(rebuild)
        finally:
            handle.remove()
        return trace, sum(sizes)

    expected, full_count = measure_tokens(True)
    cached, cached_count = measure_tokens(False)
    check_trace(cached, expected)
    assert cached_count == expected[-1][1].shape[1]
    assert full_count - cached_count == sum(ids.shape[1] for _, ids in expected[:-1])
    assert cached_count < full_count
    print(f"Model input tokens: cached={cached_count}, rebuild={full_count}")

    # Keep the original threshold. Disable instrumentation, warm both
    # paths, alternate their order and compare 20 paired conversations.
    samples = {False: [], True: []}
    for i in range(24):
        for rebuild in ((True, False) if i % 2 else (False, True)):
            start = time.perf_counter()
            trace = conversation(rebuild)
            elapsed = time.perf_counter() - start
            check_trace(trace, expected)
            if i >= 4:
                samples[rebuild].append(elapsed)
    speedup = median(samples[True]) / median(samples[False])
    print(f"Cached seconds: {samples[False]}")
    print(f"Rebuilt seconds: {samples[True]}")
    print(f"Cross-turn speedup: {speedup:.3f}x")
    if os.environ.get("MLE_E62_STRICT_TIMING") == "1":
        assert speedup >= 1.5, f"Measured {speedup:.3f}x, expected at least 1.5x"


def test_very_long_single_turn(pair):
    """Test handling of single turn exceeding max_length."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=100)

    # Create a very long input
    long_input = "This is a very long input. " * 20  # ~140 tokens

    assert len(tokenizer.encode(long_input)) > 100
    response = dialogue.add_turn(long_input, max_new_tokens=10)

    assert isinstance(response, str), "Should return string response"

    info = dialogue.get_cache_info()
    assert info['current_length'] <= info['max_length'], \
        "Cache should not exceed max_length even with long input"


    assert info["truncation_count"] == 1


def test_system_prompt_survival(pair):
    """Test that system prompt survives multiple truncations."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    system_prompt = "You are a helpful assistant who answers concisely."
    dialogue = MultiTurnDialogueWithSystemPrompt(
        model, tokenizer,
        system_prompt=system_prompt,
        max_length=70
    )

    system_len = dialogue.system_prompt_length
    system_ids_original = dialogue.system_prompt_ids.clone()

    # Force multiple truncations
    for i in range(15):
        dialogue.add_turn(f"Question {i}", max_new_tokens=8)

    info = dialogue.get_cache_info()
    assert info['truncation_count'] >= 2, "Should have truncated multiple times"

    # Verify system prompt is still at start
    current_start = dialogue.input_ids_history[:, :system_len]
    assert torch.equal(system_ids_original, current_start), \
        "System prompt was corrupted during truncation"


def test_reset_complete_cleanup(pair):
    """Test that reset completely cleans up state."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=512)

    # Build up state
    for i in range(5):
        dialogue.add_turn(f"Turn {i}", max_new_tokens=5)

    # Reset
    dialogue.reset()

    # Verify everything is cleared
    assert dialogue.input_ids_history is None, "input_ids_history should be None"
    assert dialogue.past_key_values is None, "past_key_values should be None"
    assert dialogue.num_turns == 0, "num_turns should be 0"
    assert dialogue.truncation_count == 0, "truncation_count should be 0"

    # Verify can start fresh
    dialogue.add_turn("New start", max_new_tokens=5)
    assert dialogue.num_turns == 1, "Should start counting from 1 again"


def test_deterministic_generation(pair):
    """Test that generation is deterministic (for testing purposes)."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    # Run 1
    dialogue1 = MultiTurnDialogue(model, tokenizer, max_length=512)
    response1_turn1 = dialogue1.add_turn("Hello", max_new_tokens=10)
    response1_turn2 = dialogue1.add_turn("How are you?", max_new_tokens=10)

    # Run 2
    dialogue2 = MultiTurnDialogue(model, tokenizer, max_length=512)
    response2_turn1 = dialogue2.add_turn("Hello", max_new_tokens=10)
    response2_turn2 = dialogue2.add_turn("How are you?", max_new_tokens=10)

    # Should be identical
    assert response1_turn1 == response2_turn1, "Turn 1 should be deterministic"
    assert response1_turn2 == response2_turn2, "Turn 2 should be deterministic"


def test_cache_structure_validity(pair):
    """Test that past_key_values has correct structure."""
    model, tokenizer = pair
    tokenizer.pad_token = tokenizer.eos_token

    dialogue = MultiTurnDialogue(model, tokenizer, max_length=512)
    dialogue.add_turn("Test", max_new_tokens=5)

    cache = dialogue.past_key_values

    # Verify structure
    assert cache is not None, "Cache should exist after first turn"
    # Verify the same data contract on both legacy tuples and Cache objects.
    length = dialogue.input_ids_history.shape[1]
    if not isinstance(cache, tuple):
        assert cache.get_seq_length() == length
    assert len(cache) == model.config.n_layer
    expected_shape = (1, model.config.n_head, length,
                      model.config.n_embd // model.config.n_head)
    with torch.no_grad():
        full = model(dialogue.input_ids_history, use_cache=True).past_key_values
    for layer in range(model.config.n_layer):
        key, value = cache[layer]
        assert key.shape == value.shape == expected_shape
        torch.testing.assert_close(key, full[layer][0], atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(value, full[layer][1], atol=1e-6, rtol=1e-4)
