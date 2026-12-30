import pytest
from solution import SafeConfigModifier

def test_invalid_rope_scaling(tmp_path):
    config=tmp_path/"config.json"
    config.write_text("{}")
    m=SafeConfigModifier(str(config))
    # Both fields are wrong in the original. There is no ordering contract.
    with pytest.raises(ValueError):
        m.modify_rope_scaling({"type": "invalid"})
    with pytest.raises(ValueError,match="must contain 'factor'"):
        m.modify_rope_scaling({"type":"linear"})
    with pytest.raises(ValueError,match="Unsupported"):
        m.modify_rope_scaling({"type":"invalid","factor":1.0})
    assert m.get_config() == {}
