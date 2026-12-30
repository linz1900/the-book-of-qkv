from solution import train_step
def test_large_mean():
    v,_=train_step([1e308,1e308])
    assert list(v)==[1e308,1e308]
