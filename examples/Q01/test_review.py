import pytest
from transformers import GenerationConfig
from solution import generate, make_fixture

def test_real_eos_and_padding_share_id(tmp_path):
    make_fixture(tmp_path)
    GenerationConfig(num_beams=2, num_return_sequences=2, eos_token_id=1,
                     bos_token_id=1).save_pretrained(tmp_path)
    mask, output = generate(tmp_path, ["red", "<end> red"])
    assert mask.tolist() == [[0, 1], [1, 1]]
    assert output.size(0) == 2
    for invalid in ([], [" "], ["red " * 30]):
        with pytest.raises(ValueError):
            generate(tmp_path, invalid)
    assert generate(tmp_path, ["red " * 29])[0].shape == (1, 29)
