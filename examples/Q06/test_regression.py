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

import copy,json
from solution import DataCollatorForCausalLM,preprocess_function_with_instruction_masking,create_sft_trainer

@pytest.mark.parametrize("side",["left","right"])
def test_aligned(side):
    _,t=tiny()
    t.padding_side=side
    x=preprocess_function_with_instruction_masking(
        {"output":["c","d"],"input":["a","b b"]},t,instruction_template_parts=("{instruction}","{response}"))
    assert x["input_ids"]==[[2,4],[3,3,5]]
    rows=[{k:v[i] for k,v in x.items()} for i in range(2)]
    before=copy.deepcopy(rows)
    collate=DataCollatorForCausalLM(t,4)
    for _ in range(2):
        batch=collate(rows)
        assert rows==before
        assert batch["labels"].shape==(2,4)
        mask=batch["labels"]!=-100
        assert batch["input_ids"][mask].tolist()==[4,5]
    assert collate([{"input_ids":[1],"attention_mask":[1]},rows[1]])["labels"][0].eq(-100).all()

def test_local_trainer(tmp_path):
    m,t=tiny()
    model=tmp_path/"model"
    m.save_pretrained(model)
    t.save_pretrained(model)
    f=tmp_path/"pairs.json"
    f.write_text(json.dumps([dict(instruction="a",output="b c")]*10))
    trainer=create_sft_trainer(str(model),str(f),str(tmp_path/"out"),max_length=32,
                       gradient_accumulation_steps=1,num_train_epochs=1,per_device_train_batch_size=9)
    assert trainer.train().global_step==1
    assert torch.isfinite(torch.tensor(trainer.evaluate()["eval_loss"]))

def test_one_row_no_fake_validation(tmp_path):
    from solution import train_and_evaluate
    m,t=tiny()
    model=tmp_path/"model"
    m.save_pretrained(model)
    t.save_pretrained(model)
    f=tmp_path/"one.json"
    f.write_text(json.dumps([dict(instruction="a",output="b c")]))
    trainer=create_sft_trainer(str(model),str(f),str(tmp_path/"out"),max_length=32,
                       gradient_accumulation_steps=1,num_train_epochs=1,per_device_train_batch_size=1)
    assert trainer.eval_dataset is None and trainer.args.eval_strategy=="no"
    assert not trainer.args.load_best_model_at_end
    result=train_and_evaluate(trainer)
    assert "train_loss" in result and "eval_loss" not in result

@pytest.mark.parametrize("kind",["fp16","bf16"])
def test_precision_is_real_in_cpu_loss_context(tmp_path,kind):
    if torch.accelerator.is_available():
        pytest.skip("CPU-only host test")
    model=tmp_path/"local"
    m,t=tiny()
    m.save_pretrained(model)
    t.save_pretrained(model)
    f=tmp_path/"one.json"
    f.write_text(json.dumps([dict(instruction="a",output="b c")]))
    trainer=create_sft_trainer(str(model),str(f),str(tmp_path/"out"),max_length=32,**{kind:True})
    assert trainer.args.use_cpu and getattr(trainer.args,kind)
    with trainer.compute_loss_context_manager():
        y=torch.ones((2,2)) @ torch.ones((2,2))
    assert y.dtype==(torch.bfloat16 if kind=="bf16" else torch.float16)
