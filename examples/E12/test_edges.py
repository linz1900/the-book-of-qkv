import json
import torch
from test_regression import tiny
from solution import (preprocess_function_with_instruction_masking,
                      create_sft_trainer, train_and_evaluate)


def test_only_one_answer_target():
    model, tok = tiny()

    def encode(limit, response):
        row = preprocess_function_with_instruction_masking(
            {"instruction": ["a b"], "output": [response]}, tok, limit,
            instruction_template_parts=("{instruction}", "{response}"))
        return {k: torch.tensor(v) for k, v in row.items()}

    batch = encode(3, "c d")
    assert batch["labels"].tolist() == [[-100, -100, 4]]
    out = model(**batch)
    manual = torch.nn.functional.cross_entropy(out.logits[:, 1], torch.tensor([4]))
    torch.testing.assert_close(out.loss, manual)
    assert encode(2, "c d")["labels"].tolist() == encode(3, "")["labels"].tolist() == [[-100, -100]]


def test_resume_one_more_step(tmp_path):
    model, tok = tiny()
    local = tmp_path / "local"
    model.save_pretrained(local)
    tok.save_pretrained(local)
    data = tmp_path / "row.json"
    data.write_text(json.dumps([dict(instruction="a", output="c d")]))
    out = tmp_path / "out"
    for epoch in (1, 2):
        trainer = create_sft_trainer(str(local), str(data), str(out), num_train_epochs=epoch,
            gradient_accumulation_steps=1, save_steps=1, max_length=32,
            resume_from_checkpoint=str(out / "checkpoint-1") if epoch == 2 else None)
        train_and_evaluate(trainer)
        assert trainer.state.global_step == epoch
        assert {int(v["step"]) for v in trainer.optimizer.state.values()} == {epoch}
        assert (out / f"checkpoint-{epoch}" / "optimizer.pt").is_file()
