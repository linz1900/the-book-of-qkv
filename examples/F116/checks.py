from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
    normal, mixed = trace(device, False), trace(device, True)
    print(device, mixed)
    assert normal["logits"] == torch.float32
    assert mixed["logits"] == (
        torch.bfloat16 if device == "cpu" else torch.float16
    )
    assert mixed["labels"] == torch.int64
    assert mixed["weight"] == mixed["loss"] == mixed["grad"] == torch.float32
