from solution import Mixer
import pytest
def test_sources_and_milestones():
    with pytest.raises(ValueError): Mixer({'a':'abc'},{0:{'a':1}})
    with pytest.raises(ValueError): Mixer({'a':[1]},{0:{'a':1},'2':{'a':1}})
