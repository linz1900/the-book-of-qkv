from solution import Gate, blacklist, Rule
import pytest
def test_repeated_word_and_bad_config():
    with pytest.raises(ValueError): blacklist("c","review",["hold hold"])
    with pytest.raises(ValueError): Gate(2,[Rule("a","review",lambda x:True)])
    with pytest.raises(ValueError): Gate("2",[Rule("a","review",None)])
