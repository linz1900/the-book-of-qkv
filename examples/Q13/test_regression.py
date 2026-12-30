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

from solution import MultiTurnDialogue, MultiTurnDialogueWithSystemPrompt

@pytest.mark.parametrize("prefix",["","a b"])
def test_cache_matches_full_recomputation(prefix):
    m,t=tiny()
    dialog=MultiTurnDialogueWithSystemPrompt(m,t,prefix,max_length=10)
    for text in ["c d","e f","a b c d e f g a b",""]:
        dialog.add_turn(text,2)
        hist=dialog.input_ids_history
        assert dialog._get_cache_length()==hist.shape[1]<=10
        if prefix:assert hist[0,:2].tolist()==[2,3]
        with torch.no_grad():
            actual=dialog.past_key_values
            ref=m(hist,use_cache=True).past_key_values
            for a,b in zip(actual[0],ref[0]):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
    assert dialog.truncation_count>0
    dialog.reset()
    assert dialog._get_cache_length()==0

def test_no_room():
    m,t=tiny()
    with pytest.raises(ValueError):MultiTurnDialogue(m,t,4).add_turn("a",4)
