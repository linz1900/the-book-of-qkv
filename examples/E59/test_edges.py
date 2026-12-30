import pytest
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from solution import generate, make_fixture


def test_finished_row_and_longest_prompt(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    tok = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)

    def fixed(self, input_ids, **kwargs):
        assert input_ids.tolist() == [[1, 2], [2, 3]]
        assert kwargs["pad_token_id"] == 1
        return torch.cat([input_ids, torch.tensor([[1, 1, 1], [4, 2, 1]])], dim=1)

    with monkeypatch.context() as patch:
        patch.setattr(GPT2LMHeadModel, "generate", fixed)
        mask, ids = generate(tmp_path, ["red", "red car"])
    assert mask.tolist() == [[0, 1], [1, 1]]
    assert ids.tolist() == [[1, 1, 1], [4, 2, 1]]
    text = [tok.decode(row[:row.index(1)]) for row in ids.tolist()]
    assert text == ["", "blue red"]
    assert generate(tmp_path, ["red", "red " * 29])[0].shape == (2, 29)
    with pytest.raises(ValueError, match="Reserve"):
        generate(tmp_path, ["red", "red " * 30])
