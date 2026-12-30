from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

base, _ = pretrain()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = merge(base, adapt(base)).to(device)
for mode in (False, True):
    replay(model, mode)
runs = [(mode, replay(model, mode)) for mode in (False, True, True, False)]
ref = runs[0][1]["outputs"]
assert len(ref) == 6 and all(len(s) == 16 for s in ref)
for mode, row in runs:
    assert row["outputs"] == ref and row["first_correct"] == 5
    assert row["tokens_s"] > 0 and row["ttft_ms"] >= 0
    if device == "cpu":
        assert row["peak_gpu_bytes"] is None
    else:
        assert row["peak_gpu_bytes"] > 0
    print(
        device,
        "cache",
        mode,
        {k: v for k, v in row.items() if k != "outputs"},
    )


def midpoint(metric, cached):
    return median(row[metric] for mode, row in runs if mode == cached)


print(
    "TTFT change (ms)", midpoint("ttft_ms", True) - midpoint("ttft_ms", False)
)
print(
    "throughput ratio",
    midpoint("tokens_s", True) / midpoint("tokens_s", False),
)
