import torch
from test_regression import tiny
from solution import ReproducibleGenerator


def test_identical_choices_different_available_steps(tmp_path, monkeypatch):
    model, tokenizer = tiny()
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    gen = ReproducibleGenerator(str(tmp_path), seed=2**32-1, device="cpu")

    def emit_four(input_ids, generation_config, **kwargs):
        n = generation_config.max_length - input_ids.size(1)
        return torch.cat([input_ids, input_ids.new_full((len(input_ids), n), 4)], dim=1)

    monkeypatch.setattr(gen.model, "generate", emit_four)
    single = gen.generate("a", max_length=5)["token_ids"]
    mixed = gen.batch_generate(["a", "a b c"], max_length=5)[0]["token_ids"]
    same = gen.batch_generate(["a", "b"], max_length=5)[0]["token_ids"]
    assert single == same == [2, 4, 4, 4, 4]
    assert mixed == single[:3]
