import json,pytest,torch
from solution import load_checkpoint
from safetensors.torch import save_file

@pytest.mark.parametrize("fmt",["bin","safetensors"])
@pytest.mark.parametrize("lazy",[False,True])
def test_index_matches_actual_files(tmp_path,fmt,lazy):
    save=torch.save if fmt=="bin" else save_file
    name="pytorch_model.bin.index.json" if fmt=="bin" else "model.safetensors.index.json"
    for key in ["q","v"]:
        save({key:torch.tensor([1])},tmp_path/(key+"."+fmt))
    (tmp_path/name).write_text(json.dumps({"weight_map":{"v":"q."+fmt,"q":"v."+fmt}}))
    with pytest.raises(RuntimeError,match="Index mismatch"):
        load_checkpoint(tmp_path,lazy_load=lazy)
    assert not load_checkpoint(tmp_path,lazy_load=lazy,strict=False)["state_dict"]

def test_integer_buffer(tmp_path):
    f=tmp_path/"model.bin"
    torch.save({"idx":torch.tensor([65539])},f)
    assert load_checkpoint(f)["state_dict"]["idx"].dtype==torch.int64

@pytest.mark.parametrize("index", [[],{"weight_map":["a"]},{"weight_map":{"w":2}},
    {"weight_map":{"":"p.bin"}},{"weight_map":{"q":"q.bin","v":"v.safetensors"}}])
def test_malformed_but_valid_json(tmp_path,index):
    (tmp_path/"pytorch_model.bin.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path)
