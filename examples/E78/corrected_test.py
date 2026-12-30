from solution import KVCacheMemoryEstimator, ModelConfig, DType
def test_realistic_llama_config():
    e=KVCacheMemoryEstimator(ModelConfig(32,32,8,128,DType.FP16))
    assert e.estimate_single_sequence(2048)==268435456
    report = e.estimate_batch([2048]*8)
    assert report.total_gb == 2.0
    assert report.num_sequences == 8
    assert report.efficiency == 1.0
