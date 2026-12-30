from test_regression import tiny
from transformers import AutoTokenizer, AutoModelForCausalLM
from solution import add_special_tokens_and_resize
import pytest

@pytest.mark.parametrize("tie", [False, True])
def test_reload_vocab_and_weight_identity(tmp_path, tie):
    m, t = tiny(tie)
    m, t = add_special_tokens_and_resize(m, t, ["<pic>"], str(tmp_path))
    restored = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)
    assert restored.get_vocab() == t.get_vocab()
    assert restored.convert_tokens_to_ids("<pic>") == 9
    r = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True)
    assert (r.get_input_embeddings().weight is r.get_output_embeddings().weight) == tie
