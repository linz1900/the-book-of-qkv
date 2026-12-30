from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
import pytest, torch

def tiny(tie=True):
    vocab={w:i for i,w in enumerate(["<unk>", "<eos>", "a", "b", "c", "d", "e", "f", "g"])}
    tok=Tokenizer(models.WordLevel(vocab,unk_token="<unk>"))
    tok.pre_tokenizer=pre_tokenizers.Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token="<unk>",eos_token="<eos>",pad_token="<eos>")
    tokenizer.model_input_names=["input_ids","attention_mask"]
    cfg=GPT2Config(vocab_size=len(tokenizer),n_embd=16,n_layer=1,n_head=2,
                   n_positions=64,bos_token_id=1,eos_token_id=1,pad_token_id=1,
                   tie_word_embeddings=tie)
    torch.manual_seed(96)
    return GPT2LMHeadModel(cfg).eval(),tokenizer

from solution import ReproducibleGenerator

def test_lengths_and_determinism(tmp_path):
    m,t=tiny()
    m.save_pretrained(tmp_path)
    t.save_pretrained(tmp_path)
    g=ReproducibleGenerator(str(tmp_path),device="cpu")
    side=g.tokenizer.padding_side
    rows=g.batch_generate(["a","a b c",""],max_length=6)
    assert [r["metadata"]["prompt_length"] for r in rows]==[1,3,1]
    assert g.tokenizer.padding_side==side
    assert all(r["metadata"]["generated_length"]<=6 for r in rows)
    assert g.generate("a b c d e f",max_length=5)["metadata"]["prompt_length"]==4
    assert g.verify_reproducibility("a",max_length=6,n_runs=2)["is_reproducible"]
    assert g.generate("",max_length=6)["metadata"]["prompt_length"]==1
    with pytest.raises(ValueError):g.generate("a",max_length=1)

def test_environment_and_empty_generation(tmp_path):
    m,t=tiny()
    m.save_pretrained(tmp_path)
    t.save_pretrained(tmp_path)
    g=ReproducibleGenerator(str(tmp_path),seed=42,force_deterministic=False,device="cpu")
    record=g.generate("",strategy="greedy",max_length=5)
    assert len(record["token_ids"]) == record["metadata"]["generated_length"]
    assert isinstance(record["text"],str)
    assert record["metadata"]["environment"]["device"]=="cpu"
    assert 1 <= record["metadata"]["generated_length"]<=5
    assert record["metadata"]["prompt_length"]==1
