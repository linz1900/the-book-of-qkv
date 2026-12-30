"""Run with Python 3.12, torch, transformers 4.57.3, tokenizers.
No weights or datasets are downloaded. Pass a trusted local model directory
or use the randomly initialized tiny fixture for a batch shape test."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (AutoTokenizer, AutoModelForCausalLM,
    PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel)

def make_fixture(folder):
    vocab = {"<unk>":0, "<end>":1, "red":2, "car":3, "blue":4}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend,
                                 unk_token="<unk>", eos_token="<end>")
    tok.save_pretrained(folder)
    torch.manual_seed(42)
    config = GPT2Config(vocab_size=len(vocab), n_embd=16, n_head=2,
                        n_layer=1, n_positions=32, bos_token_id=1, eos_token_id=1)
    GPT2LMHeadModel(config).save_pretrained(folder)

def generate(folder, prompts):
    if not prompts or any(not s.strip() for s in prompts):
        raise ValueError("Provide nonempty prompts")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise ValueError("Define pad or end token before batching")
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mdl = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True).eval()
    if mdl.config.is_encoder_decoder:
        raise ValueError("This exercise expects a causal decoder")
    inputs = tok(prompts, padding=True, return_tensors="pt")
    width = inputs.input_ids.shape[1]
    if not width or not inputs.attention_mask[:, -1].all():
        raise ValueError("Each encoded prompt must be nonempty")
    limit = getattr(mdl.config, "max_position_embeddings", None)
    if limit is not None and width + 3 > limit:
        raise ValueError("Reserve three positions for generation")
    with torch.inference_mode():
        ids = mdl.generate(input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask, max_new_tokens=3,
            pad_token_id=tok.pad_token_id, do_sample=False,
            num_beams=1, num_return_sequences=1, return_dict_in_generate=False)
    width = inputs.input_ids.shape[1]
    assert torch.equal(ids[:, :width], inputs.input_ids)
    return inputs.attention_mask, ids[:, width:]

if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        if len(sys.argv) == 1:
            make_fixture(temp)
        directory = Path(sys.argv[1]) if len(sys.argv)>1 else Path(temp)
        mask, out = generate(directory, ["red car", "blue"])
        assert out.size(0)==2 and 1 <= out.size(1) <= 3
        if len(sys.argv)==1:
            assert mask.tolist()==[[1,1],[0,1]]
        print(mask.tolist(), out.tolist())

