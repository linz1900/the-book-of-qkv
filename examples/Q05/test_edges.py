import pytest
import torch
from solution import SafeWeightLoader, SafeConfigModifier


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("size", [1000, 1001])
def test_alias_is_preserved_without_tying_equal_weights(tmp_path, tied, size):
    path = tmp_path / "model.pt"
    old = torch.arange(2000.).reshape(1000, 2)
    src = {"embed_tokens.weight": old, "lm_head.weight": old.view_as(old) if tied else old.clone()}
    torch.save(src, path)
    out, report = SafeWeightLoader(path, {"vocab_size": size}, {"vocab_size": 1000}).load_weights()
    a, b = out.values()
    assert torch.equal(a[:1000], old) and torch.equal(b[:1000], old)
    assert set(report.adapted if size > 1000 else report.loaded_directly) == set(src)
    before = b[-1].clone()
    a[-1].add_(1)
    torch.testing.assert_close(b[-1], before + int(tied))


def test_absolute_limit_and_empty_weights(tmp_path):
    path = tmp_path / "model.pt"
    path.write_text('{"vocab_size":1000}')
    config = SafeConfigModifier(path)
    config.modify_vocab_size(2001)
    assert config.get_config()["vocab_size"] == 2001
    torch.save({}, path)
    out, report = SafeWeightLoader(path, config.get_config()).load_weights()
    expected = {"embed_tokens.weight", "lm_head.weight"}
    assert not report.missing and expected - out.keys() == expected
