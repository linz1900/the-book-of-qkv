from solution import KVCacheMemoryEstimator, ModelConfig, DType
import pytest


def test_exact_budget_alias_and_length_checks():
    cfg = ModelConfig(32, 32, 8, 128, DType.BF16)
    est = KVCacheMemoryEstimator(cfg)
    assert est.estimate_single_sequence(1) == 131072
    assert est.estimate_batch([2,6],"actual").total_bytes == 2**20
    assert est.estimate_batch([2,6]).efficiency == 2/3
    assert est.max_batch_size(1, 4096) == 2
    assert est.max_batch_size(1-2**-30, 4096) == 1
    assert est.max_batch_size(-1, 4096) == est.max_batch_size(1, 0) == 0
    assert est.compare_configurations(1,[cfg])["config_0"]["dtype"] == "FP16"
    for lengths,mode in [([], "actual"), ([-1,4], "actual"), ([1],"other")]:
        with pytest.raises(ValueError):
            est.estimate_batch(lengths,mode)
