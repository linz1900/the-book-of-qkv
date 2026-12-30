from solution import DynamicBatcher, calculate_padding_ratio

def test_padding_per_real_token():
    assert calculate_padding_ratio(["a"*n for n in (9,1,8,2)], DynamicBatcher(2,10)) == 2/20
