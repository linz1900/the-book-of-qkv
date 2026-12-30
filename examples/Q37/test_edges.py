from solution import DType, KVCacheMemoryEstimator, ModelConfig


def test_mqa_average_cannot_reconstruct_total():
    est = KVCacheMemoryEstimator(ModelConfig(1, 8, 1, 64, DType.INT8))
    compact = est.estimate_batch([1, 1, 3], "actual")
    assert compact.total_bytes == 640
    assert compact.breakdown == dict(keys=320, values=320, per_layer=640,
                                     per_sequence_avg=213)
    padded = est.estimate_batch([1, 1, 3])
    assert (padded.total_bytes, padded.efficiency) == (1152, 5 / 9)
    for layout in ("actual", "max_length"):
        zero = est.estimate_batch([0, 0, 0], layout)
        assert (zero.total_bytes, zero.efficiency) == (0, 1)
