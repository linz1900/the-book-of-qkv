"""The original 13 evaluation scenarios with direct pytest assertions.

The original command-line runner injected a result collector. Here each condition
is checked at its source, so a failing operation exposes its full traceback.
"""
import torch
from solution import AttentionWithDropout


def test_correct_attention_computation():
    """Test that attention mechanism is correctly implemented."""

    torch.manual_seed(42)
    d_model = 64
    n_heads = 2
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.0, residual_dropout=0.0)
    model.eval()

    x = torch.randn(1, 3, d_model)

    # Get attention weights
    weights = model.get_attention_weights(x)

    # Check shape
    expected_shape = (1, n_heads, 3, 3)
    shape_correct = weights.shape == expected_shape

    # Check sum to 1
    sums = weights.sum(dim=-1)
    sum_correct = torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    # Check non-negative
    non_negative = (weights >= 0).all()

    passed = shape_correct and sum_correct and non_negative

    assert passed, f'Shape: {shape_correct}, Sum to 1: {sum_correct}, Non-negative: {non_negative}'


def test_attention_dropout_placement():
    """Test that attention dropout is applied to attention weights."""

    torch.manual_seed(100)
    d_model = 128
    n_heads = 4

    # High dropout to make it observable
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.5, residual_dropout=0.0)

    x = torch.randn(2, 5, d_model)

    # Training mode - attention dropout should be active
    model.train()

    # Get attention weights without dropout (from get_attention_weights)
    weights_no_dropout = model.get_attention_weights(x)

    # Multiple forward passes should give different results due to attention dropout
    outputs = [model(x) for _ in range(5)]

    # Check variance across runs
    outputs_stacked = torch.stack(outputs)
    variance = outputs_stacked.var(dim=0).mean()

    # With 0.5 attention dropout, variance should be non-trivial
    dropout_active = variance > 1e-4

    assert dropout_active, f'Variance across runs: {variance:.6f}'


def test_residual_dropout_placement():
    """Test that residual dropout is applied before residual connection."""

    torch.manual_seed(200)
    d_model = 128
    n_heads = 4

    # Only residual dropout, no attention dropout
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.0, residual_dropout=0.5)

    x = torch.randn(2, 5, d_model)

    model.train()

    # Multiple forward passes
    outputs = [model(x) for _ in range(10)]
    outputs_stacked = torch.stack(outputs)

    # Check variance
    variance = outputs_stacked.var(dim=0).mean()

    # With 0.5 residual dropout, variance should be significant
    dropout_active = variance > 1e-4

    assert dropout_active, f'Variance across runs: {variance:.6f}'


def test_train_eval_mode_switching():
    """Test that dropout respects train/eval mode."""

    torch.manual_seed(300)
    d_model = 256
    n_heads = 8
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.3, residual_dropout=0.3)

    x = torch.randn(2, 10, d_model)

    # Test training mode
    model.train()
    train_out1 = model(x)
    train_out2 = model(x)
    train_different = not torch.allclose(train_out1, train_out2, atol=1e-4)

    # Test eval mode
    model.eval()
    eval_out1 = model(x)
    eval_out2 = model(x)
    eval_same = torch.allclose(eval_out1, eval_out2, atol=1e-6)

    # Test switching back
    model.train()
    train_out3 = model(x)
    train_out4 = model(x)
    train_different_again = not torch.allclose(train_out3, train_out4, atol=1e-4)

    passed = train_different and eval_same and train_different_again

    assert passed, f'Train diff: {train_different}, Eval same: {eval_same}, Train diff again: {train_different_again}'


def test_masking_correctness():
    """Test various masking scenarios."""

    torch.manual_seed(400)
    d_model = 64
    n_heads = 2
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.0, residual_dropout=0.0)
    model.eval()

    seq_len = 5
    x = torch.randn(1, seq_len, d_model)

    # Test 1: Causal mask
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    weights_causal = model.get_attention_weights(x, causal_mask)

    # Upper triangle should be zero
    causal_correct = torch.allclose(
        weights_causal[0, 0].triu(1),
        torch.zeros_like(weights_causal[0, 0].triu(1)),
        atol=1e-6
    )

    # Test 2: Random mask
    random_mask = torch.rand(seq_len, seq_len) > 0.5
    weights_random = model.get_attention_weights(x, random_mask)

    # Masked positions should be zero
    masked_positions_zero = torch.allclose(
        weights_random[0, 0][random_mask],
        torch.zeros_like(weights_random[0, 0][random_mask]),
        atol=1e-6
    )

    # Test 3: All positions accessible (no mask)
    weights_no_mask = model.get_attention_weights(x)
    all_positive = (weights_no_mask > 0).any()

    passed = causal_correct and masked_positions_zero and all_positive

    assert passed, f'Causal: {causal_correct}, Random: {masked_positions_zero}, No mask: {all_positive}'


def test_edge_case_all_masked():
    """Test edge case where all positions are masked."""

    torch.manual_seed(500)
    d_model = 64
    n_heads = 2
    model = AttentionWithDropout(d_model, n_heads)
    model.eval()

    seq_len = 3
    x = torch.randn(1, seq_len, d_model)

    # Mask all positions for the first token
    mask = torch.ones(seq_len, seq_len).bool()

    # Should not crash, should handle gracefully
    output = model(x, mask)
    weights = model.get_attention_weights(x, mask)

    # Weights should be all zeros (or handled with nan_to_num)
    no_nans = not torch.isnan(output).any()
    no_infs = not torch.isinf(output).any()

    passed = no_nans and no_infs

    assert passed, f'No NaNs: {no_nans}, No Infs: {no_infs}'
    torch.testing.assert_close(weights, torch.zeros_like(weights))


def test_extreme_dropout_rates():
    """Test with extreme dropout rates (0.0 and 1.0)."""

    torch.manual_seed(600)
    d_model = 128
    n_heads = 4
    x = torch.randn(1, 5, d_model)

    # Test dropout = 0.0
    model_zero = AttentionWithDropout(d_model, n_heads, attention_dropout=0.0, residual_dropout=0.0)
    model_zero.train()

    out1 = model_zero(x)
    out2 = model_zero(x)
    zero_deterministic = torch.allclose(out1, out2, atol=1e-6)

    # Test dropout = 1.0
    model_one = AttentionWithDropout(d_model, n_heads, attention_dropout=1.0, residual_dropout=1.0)
    model_one.train()

    out_dropout_one = model_one(x)

    # With dropout=1.0, output should be close to input (only residual survives)
    # Since both attention and residual dropout are 1.0, the transformed part is zeroed
    # So output ≈ input (residual connection)
    dropout_one_works = not torch.isnan(out_dropout_one).any()

    passed = zero_deterministic and dropout_one_works

    assert passed, f'Dropout=0.0 deterministic: {zero_deterministic}, Dropout=1.0 valid: {dropout_one_works}'


def test_single_vs_multi_head():
    """Test both single-head and multi-head scenarios."""

    torch.manual_seed(700)
    d_model = 64
    x = torch.randn(1, 5, d_model)

    # Single head
    model_single = AttentionWithDropout(d_model, n_heads=1)
    model_single.eval()
    out_single = model_single(x)
    single_valid = out_single.shape == x.shape and not torch.isnan(out_single).any()

    # Multi head (8 heads)
    model_multi = AttentionWithDropout(d_model, n_heads=8)
    model_multi.eval()
    out_multi = model_multi(x)
    multi_valid = out_multi.shape == x.shape and not torch.isnan(out_multi).any()

    passed = single_valid and multi_valid

    assert passed, f'Single head: {single_valid}, Multi head: {multi_valid}'


def test_gradient_flow():
    """Test that gradients flow properly through the model."""

    torch.manual_seed(800)
    d_model = 128
    n_heads = 4
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.1, residual_dropout=0.1)

    x = torch.randn(2, 5, d_model, requires_grad=True)

    model.train()
    output = model(x)
    loss = output.mean()
    loss.backward()

    # Check that input has gradients
    input_grad_exists = x.grad is not None and not torch.isnan(x.grad).any()

    # Check that model parameters have gradients
    param_grads_exist = all(
        p.grad is not None and not torch.isnan(p.grad).any()
        for p in model.parameters() if p.requires_grad
    )

    passed = input_grad_exists and param_grads_exist

    assert passed, f'Input grad: {input_grad_exists}, Param grads: {param_grads_exist}'


def test_large_sequence_length():
    """Test with large sequence lengths."""

    torch.manual_seed(900)
    d_model = 256
    n_heads = 8
    model = AttentionWithDropout(d_model, n_heads)
    model.eval()

    # Test with seq_len = 512
    x = torch.randn(1, 512, d_model)
    output = model(x)

    shape_correct = output.shape == x.shape
    no_nans = not torch.isnan(output).any()
    no_infs = not torch.isinf(output).any()

    passed = shape_correct and no_nans and no_infs

    assert passed, f'Shape: {shape_correct}, No NaNs: {no_nans}, No Infs: {no_infs}'


def test_batch_independence():
    """Test that different samples in a batch are processed independently."""

    torch.manual_seed(1000)
    d_model = 64
    n_heads = 2
    model = AttentionWithDropout(d_model, n_heads, attention_dropout=0.0, residual_dropout=0.0)
    model.eval()

    seq_len = 5

    # Create two different inputs
    x1 = torch.randn(1, seq_len, d_model)
    x2 = torch.randn(1, seq_len, d_model)

    # Process separately
    out1 = model(x1)
    out2 = model(x2)

    # Process together
    x_batch = torch.cat([x1, x2], dim=0)
    out_batch = model(x_batch)

    # Results should match
    match_1 = torch.allclose(out_batch[0], out1[0], atol=1e-5)
    match_2 = torch.allclose(out_batch[1], out2[0], atol=1e-5)

    passed = match_1 and match_2

    assert passed, f'Sample 1 match: {match_1}, Sample 2 match: {match_2}'


def test_attention_pattern_sanity():
    """Test that attention patterns make sense (e.g., identity input should have uniform attention)."""

    torch.manual_seed(1100)
    d_model = 64
    n_heads = 2
    model = AttentionWithDropout(d_model, n_heads)
    model.eval()

    seq_len = 4

    # Create identical tokens
    x = torch.ones(1, seq_len, d_model)

    weights = model.get_attention_weights(x)

    # With identical tokens, attention should be relatively uniform
    # (not perfectly uniform due to random initialization, but should have low variance)
    weight_var = weights[0, 0].var(dim=-1).mean()

    # Variance should be reasonably low for identical inputs
    uniform_enough = weight_var < 0.1

    assert uniform_enough, f'Weight variance: {weight_var:.6f}'


def test_reproducibility_with_seed():
    """Test reproducibility with manual seed in eval mode."""

    d_model = 128
    n_heads = 4

    # First run
    torch.manual_seed(1234)
    model1 = AttentionWithDropout(d_model, n_heads)
    model1.eval()
    x = torch.randn(1, 5, d_model)
    out1 = model1(x)

    # Second run with same seed
    torch.manual_seed(1234)
    model2 = AttentionWithDropout(d_model, n_heads)
    model2.eval()
    x = torch.randn(1, 5, d_model)
    out2 = model2(x)

    reproducible = torch.allclose(out1, out2, atol=1e-6)

    assert reproducible, f'Outputs match: {reproducible}'
