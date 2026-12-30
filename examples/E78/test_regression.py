from solution import KVCacheMemoryEstimator, ModelConfig, DType
def test_actual_unpadded_budget():
    e=KVCacheMemoryEstimator(ModelConfig(32,32,8,128,DType.FP16))
    padded=e.estimate_batch([10,20])
    actual=e.estimate_batch([10,20],padding="actual")
    assert actual.total_bytes==30*2*32*8*128*2
    assert actual.total_bytes*4==padded.total_bytes*3
    assert actual.breakdown['keys']+actual.breakdown['values']==actual.total_bytes
    assert actual.per_layer_bytes*32==actual.total_bytes
