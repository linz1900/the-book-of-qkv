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

from solution import add_special_tokens_and_resize,load_and_verify_consistency,verify_embedding_preservation

@pytest.mark.parametrize("tie",[False,True])
def test_resize_roundtrip(tmp_path,tie):
    m,t=tiny(tie)
    old=m.get_output_embeddings().weight.detach().clone()
    m,t=add_special_tokens_and_resize(m,t,["<image>","<image>"],str(tmp_path))
    assert len(t)==10
    torch.testing.assert_close(m.get_output_embeddings().weight[:9],old)
    assert load_and_verify_consistency(str(tmp_path),m)
    m,t=add_special_tokens_and_resize(m,t,["<image>"],str(tmp_path/"repeat"))
    assert load_and_verify_consistency(str(tmp_path/"repeat"),m)
    assert torch.isfinite(m.get_output_embeddings().weight).all()

def test_nonfinite_is_not_equal():
    assert not verify_embedding_preservation(torch.zeros((1,1)),torch.tensor([[float("nan")]]),1)
