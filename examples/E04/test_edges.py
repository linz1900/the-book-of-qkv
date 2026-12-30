import torch
from solution import initialize_new_embeddings, verify_embedding_preservation


def test_single_row_and_distinct_tables():
    for row in ([3., -2.], [8., 5.]):
        table = torch.nn.Embedding(3, 2)
        with torch.no_grad():
            table.weight[0].copy_(torch.tensor(row))
        initialize_new_embeddings(table, 1, 3)
        assert torch.equal(table.weight, torch.tensor([row] * 3))


def test_four_small_errors_accumulate():
    delta = torch.full((2, 2), 6e-6)
    assert verify_embedding_preservation(torch.zeros_like(delta), delta, 2, atol=1e-5)
    assert torch.linalg.vector_norm(delta) > 1e-5


def test_resize_keeps_two_distinct_one_row_distributions(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from solution import add_special_tokens_and_resize

    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"a": 0}, unk_token="a")),
        unk_token="a")
    cfg = GPT2Config(vocab_size=1, n_embd=2, n_head=1, n_layer=1, n_positions=8,
                     bos_token_id=0, eos_token_id=0, tie_word_embeddings=False)
    net = GPT2LMHeadModel(cfg)
    a, b = torch.tensor([[3., -2.]]), torch.tensor([[8., 5.]])
    with torch.no_grad():
        net.get_input_embeddings().weight.copy_(a)
        net.get_output_embeddings().weight.copy_(b)
    net, tok = add_special_tokens_and_resize(net, tok, ["<x>", "<y>"], str(tmp_path))
    assert len(tok) == 3
    assert torch.equal(net.get_input_embeddings().weight, a.expand(3, 2))
    assert torch.equal(net.get_output_embeddings().weight, b.expand(3, 2))
