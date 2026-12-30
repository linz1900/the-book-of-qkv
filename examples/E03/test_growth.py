import pytest
from solution import SafeConfigModifier


def test_growth_check_before_mutation(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"vocab_size":1000}')
    config = SafeConfigModifier(path)
    with pytest.raises(ValueError, match="twice"):
        config.modify_vocab_size(2001, limit_growth=True)
    assert config.get_config()["vocab_size"] == 1000
    config.modify_vocab_size(2000, limit_growth=True)
    assert config.get_config()["vocab_size"] == 2000
