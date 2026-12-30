import pytest
from solution import SafeConfigModifier

def test_invalid_update_leaves_config_unchanged(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}")
    m = SafeConfigModifier(str(path))
    for fn in [m.modify_vocab_size, m.modify_max_position_embeddings]:
        with pytest.raises(ValueError):
            fn(2048.5)
        with pytest.raises(ValueError):
            fn(2048, strategy="unknown")
    assert m.get_config() == {} and not m.modifications
