import pytest
from solution import DataCollatorForCausalLM
from test_regression import tiny

@pytest.mark.parametrize("side", ["left", "right"])
def test_full_text_uses_only_adjacent_real_positions(side):
    _, tokenizer = tiny()
    tokenizer.padding_side = side
    rows = [{"input_ids": ids, "labels": ids, "attention_mask": [1]*len(ids)}
            for ids in ([2,3], [4,5,6])]
    batch = DataCollatorForCausalLM(tokenizer)(rows)
    targets = batch["labels"][:, 1:]
    keep = targets != -100
    assert targets[keep].tolist() == [3, 5, 6]
    assert batch["input_ids"][:, :-1][keep].tolist() == [2, 4, 5]
    assert batch["labels"][0].tolist() == ([-100,-100,3] if side == "left" else [-100,3,-100])
