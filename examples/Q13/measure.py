"""Compare cached and full greedy histories in four short dialogue turns, offline."""
from statistics import median
from time import perf_counter
import json
import torch
import transformers
from test_regression import tiny
from solution import MultiTurnDialogueWithSystemPrompt


class Uncached(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model
        self.device = model.device

    def forward(self, input_ids, **kwargs):
        return self.base(input_ids=input_ids, use_cache=False)


def measure():
    torch.set_num_threads(1)
    model, tokenizer = tiny()
    uncached = Uncached(model)
    times = {"cached": [], "full": []}
    inputs = ["c d", "e f", "a b c d e f g a b", "e"]
    for i in range(13):
        rows = {}
        order = ["cached", "full"] if i % 2 == 0 else ["full", "cached"]
        for name in order:
            d = MultiTurnDialogueWithSystemPrompt(
                model if name == "cached" else uncached, tokenizer, "a b", max_length=12)
            start = perf_counter()
            rows[name] = []
            for prompt in inputs:
                d.add_turn(prompt, 2)
                rows[name].append(d.input_ids_history[0].tolist())
            elapsed = (perf_counter() - start) * 1000.
            if i >= 3:
                times[name].append(elapsed)
        assert rows["cached"] == rows["full"]
    return dict(torch=torch.__version__, transformers=transformers.__version__, seed=96,
                device="cpu", threads=1, warmup=3, repeats=10, inputs=inputs,
                histories=rows["cached"], truncations=d.truncation_count,
                ms=times, median_ms={k: median(ts) for k, ts in times.items()})


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
