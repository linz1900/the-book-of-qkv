from test_regression import tiny
from solution import ReproducibleGenerator

def test_record_parameters_and_compare_ids(tmp_path, monkeypatch):
    m, t = tiny()
    m.save_pretrained(tmp_path)
    t.save_pretrained(tmp_path)
    g = ReproducibleGenerator(str(tmp_path), device="cpu")
    report = g.verify_reproducibility("a", n_runs=2, strategy="sampling",
                                      max_length=6, temperature=.8, top_k=4, top_p=.9)
    assert report["is_reproducible"]
    cfg = report["outputs"][0]["metadata"]["generation_config"]
    assert (cfg["temperature"], cfg["top_k"], cfg["top_p"]) == (.8, 4, .9)
    rows = g.batch_generate(["b", "c d"], max_length=5, strategy="beam_search", num_beams=2)
    assert len(rows) == 2
    assert rows[0]["metadata"]["generation_config"]["num_beams"] == 2
    scripted = iter([[3, 8, 2], [3, 7, 2], [3, 8], [3, 8, 2, 1]])
    monkeypatch.setattr(g, "generate", lambda *a, **kw: {"text":"same", "token_ids":next(scripted)})
    result = g.verify_reproducibility("x", n_runs=4)
    assert not result["is_reproducible"]
    diffs = result["mismatch_details"]["token_differences"]
    assert [d["index"] for d in diffs] == [1, 2, 3]
    assert diffs[1]["actual"] is None and diffs[2]["expected"] is None
