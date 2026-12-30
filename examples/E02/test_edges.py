import json
import pytest
import torch
from safetensors.torch import save_file
from solution import load_checkpoint


@pytest.mark.parametrize("ext", ["bin", "safetensors"])
def test_distinct_sources_and_damage(tmp_path, ext):
    save = torch.save if ext == "bin" else save_file
    name = "pytorch_model.bin" if ext == "bin" else "model.safetensors"
    paths = {"q": f"a/w.{ext}", "v": f"b/w.{ext}"}
    root = tmp_path / "model"
    for i, (key, path) in enumerate(paths.items(), 1):
        (root / path).parent.mkdir(parents=True)
        save({key: torch.tensor([i])}, root / path)
    (root / (name + ".index.json")).write_text(json.dumps({"weight_map": paths}))
    a = load_checkpoint(root)
    assert a["metadata"]["discovered_files"] == list(paths.values())
    info = a["report"]["tensor_mapping"]
    assert {k: v["source_file"] for k, v in info.items()} == paths
    second = root / paths["v"]
    save({"v": torch.tensor([3])}, second)
    b = load_checkpoint(root, lazy_load=True)
    x, y = [r["report"]["file_checksums"] for r in (a, b)]
    assert len(x) == len(y) == 2
    assert x[paths["q"]] == y[paths["q"]]
    assert x[paths["v"]] != y[paths["v"]]
    second.write_bytes(b"")
    with pytest.raises(RuntimeError):
        load_checkpoint(root)
    partial = load_checkpoint(root, strict=False)
    assert set(partial["state_dict"]) == {"q"}
    assert any("Failed to load" in e for e in partial["report"]["errors"])
    assert any("Missing indexed" in e for e in partial["report"]["errors"])
    second.unlink()
    second.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="outside"):
        load_checkpoint(root)


def test_unindexed_mixed_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path)
    torch.save({"a": torch.tensor([1])}, tmp_path / "first.bin")
    save_file({"b": torch.tensor([2])}, tmp_path / "other.safetensors")
    result = load_checkpoint(tmp_path)
    assert set(result["state_dict"]) == {"b"}
    assert any("Mixed" in m for m in result["report"]["warnings"])
    for kwargs in ({"dtype": "fpp16"}, {"device_map": "balanced"}):
        with pytest.raises(ValueError):
            load_checkpoint(tmp_path, **kwargs)


def test_unconverted_complex_storage(tmp_path):
    path = tmp_path / "pytorch_model.bin"
    torch.save({"z": torch.zeros(131072, dtype=torch.complex64)}, path)
    result = load_checkpoint(path)
    assert result["metadata"]["memory_footprint_mb"] == 1.0
    assert result["report"]["tensor_mapping"]["z"]["element_size"] == 8
