import json
import pytest
import torch
from safetensors.torch import save_file
from solution import load_checkpoint, plan_placement


def test_two_logical_devices():
    assert plan_placement({"a":8, "b":4, "c":4, "d":1}, {"A":8, "B":8}) == {
        "a":"A", "b":"B", "c":"B", "d":"disk"}


def test_actual_bytes_and_read_through(tmp_path):
    file = tmp_path / "model.safetensors"
    save_file({"q":torch.tensor([1.,2.]), "v":torch.tensor([3.])}, file)
    result = load_checkpoint(file, device_map="balanced", max_memory={"cpu":8})
    weights = result["state_dict"]
    info = result["report"]["tensor_mapping"]
    assert info["q"]["device"] == "cpu" and info["v"]["device"] == "disk"
    assert weights["q"].tolist() == [1., 2.]
    view = weights["v"]
    assert view.tolist() == [3.]
    view.zero_()
    assert weights["v"].tolist() == [3.]
    again = load_checkpoint(file, device_map="balanced", max_memory={"cpu":8}, dtype="fp16")
    assert again["metadata"]["devices"] == {"cpu":2}
    assert again["state_dict"]["q"].dtype == torch.float16


@pytest.mark.parametrize("budget", [None, {}, {"cpu":True}, {"cpu":-1}, {"disk":1}])
def test_budget_validation(tmp_path, budget):
    path = tmp_path / "weights.safetensors"
    save_file({"x":torch.tensor([1.])}, path)
    with pytest.raises(ValueError):
        load_checkpoint(path, device_map="balanced", max_memory=budget)


def test_validate_index_for_disk_entries(tmp_path):
    save_file({"q":torch.tensor([1.])}, tmp_path/"a.safetensors")
    save_file({"v":torch.tensor([2.])}, tmp_path/"b.safetensors")
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({
        "weight_map":{"q":"b.safetensors","v":"a.safetensors"}}))
    with pytest.raises(ValueError, match="Index mismatch"):
        load_checkpoint(tmp_path, device_map="balanced", max_memory={"cpu":0})
