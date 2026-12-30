import pytest
from solution import decode


def test_root_counts_and_empty_body():
    def model(path):
        return {"<end>":2., "A7":1.}
    assert decode(model,allowed=["A7"],max_nodes=1) == ("<end>",)
    assert decode(model,pattern=r"A?",max_nodes=1) == ("<end>",)
    with pytest.raises(RuntimeError):
        decode(model,pattern=r"[A-Z][0-9]",max_nodes=1)
    assert decode(model,pattern=r"[A-Z][0-9]",max_nodes=2) == ("A7","<end>")
