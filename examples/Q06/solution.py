"""
Solution for Q06: SFT Training with Transformers Trainer

Key points:
1. The model shifts labels exactly once. Padding uses -100.
2. Keep the per-example response mask in a custom collator.
3. Configure TrainingArguments with gradient accumulation and mixed precision
4. Support checkpoint resume
5. Only compute loss on response tokens (mask instruction part)
"""

from typing import Dict, Any, Optional, List
import torch
from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
import os


def _pairs(examples):
    """A missing instruction falls back to input from the same row."""
    outputs = examples.get("output", [])
    instructions = examples.get("instruction", [""] * len(outputs))
    inputs = examples.get("input", [""] * len(outputs))
    if not len(outputs) == len(instructions) == len(inputs):
        raise ValueError("batch columns have different lengths")
    for instruction, alt, response in zip(instructions, inputs, outputs):
        yield (instruction or "").strip() or alt or "", response or ""


def preprocess_function(
    examples: Dict[str, List],
    tokenizer,
    max_length: int = 512,
    instruction_template: str = "### Instruction:\n{instruction}\n\n### Response:\n{response}",
) -> Dict[str, List]:
    """
    Preprocess dataset into instruction-response format with proper label shifting.

    Args:
        examples: Batch of examples from dataset
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
        instruction_template: Template for formatting instruction-response pairs

    Returns:
        Dictionary with input_ids, attention_mask, and labels
    """
    # Format texts
    texts = []
    for instruction, response in _pairs(examples):

        text = instruction_template.format(
            instruction=instruction.strip(),
            response=response.strip()
        )
        texts.append(text)

    # Tokenize
    tokenized = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding=False,  # Dynamic padding in collator
        return_tensors=None,
    )

    # Create labels with proper shifting
    # For causal LM: labels = input_ids shifted left by 1
    # We'll let the model handle the shifting internally, so labels = input_ids
    # But we need to mask padding tokens with -100
    labels = []
    for input_ids in tokenized["input_ids"]:
        # Copy input_ids as labels
        label = input_ids.copy()

        # In this implementation, we compute loss on all tokens
        # For instruction masking, we would need to find the "### Response:" position
        # and mask everything before it

        labels.append(label)

    tokenized["labels"] = labels

    return tokenized


def preprocess_function_with_instruction_masking(
    examples: Dict[str, List],
    tokenizer,
    max_length: int = 512,
    instruction_template_parts: tuple = ("### Instruction:\n{instruction}\n\n### Response:\n", "{response}"),
) -> Dict[str, List]:
    """
    Preprocess with instruction masking - only compute loss on response tokens.

    This is the CORRECT implementation for SFT where we only want to predict responses.
    """
    all_input_ids = []
    all_attention_mask = []
    all_labels = []

    for instruction, response in _pairs(examples):

        # Tokenize instruction part (to be masked)
        instruction_text = instruction_template_parts[0].format(instruction=instruction.strip())
        instruction_tokens = tokenizer(
            instruction_text,
            truncation=False,
            padding=False,
            add_special_tokens=True,  # Add BOS
        )

        # Tokenize response part (to compute loss on)
        response_text = instruction_template_parts[1].format(response=response.strip())
        response_tokens = tokenizer(
            response_text,
            truncation=False,
            padding=False,
            add_special_tokens=False,  # No BOS, continue from instruction
        )

        # Combine tokens
        input_ids = instruction_tokens["input_ids"] + response_tokens["input_ids"]
        attention_mask = instruction_tokens["attention_mask"] + response_tokens["attention_mask"]

        # Create labels: -100 for instruction, actual tokens for response
        labels = [-100] * len(instruction_tokens["input_ids"]) + response_tokens["input_ids"]

        # Truncate if needed
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]

        all_input_ids.append(input_ids)
        all_attention_mask.append(attention_mask)
        all_labels.append(labels)

    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_mask,
        "labels": all_labels,
    }


class DataCollatorForCausalLM:
    """
    Custom data collator that properly handles label shifting for causal LM.

    Key: padding tokens in labels should be -100 (ignored in loss)
    """

    def __init__(self, tokenizer, pad_to_multiple_of: Optional[int] = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.padding_token_id = tokenizer.pad_token_id
        if self.padding_token_id is None:
            self.padding_token_id = tokenizer.eos_token_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not features:
            raise ValueError("empty batch")
        # Work on copies so repeated epochs still see the original labels.
        rows = [dict(row) for row in features]
        has_labels = any("labels" in row for row in rows)
        labels = [row.pop("labels", None) for row in rows]
        batch = self.tokenizer.pad(rows, padding=True,
                                   pad_to_multiple_of=self.pad_to_multiple_of,
                                   return_tensors="pt")
        if has_labels:
            padded = torch.full_like(batch["input_ids"], -100, dtype=torch.long)
            for i, label in enumerate(labels):
                if label is None or not len(label):
                    continue
                if len(label) != len(rows[i]["input_ids"]):
                    raise ValueError(f"labels length mismatch at row {i}")
                offset = padded.size(1) - len(label) if self.tokenizer.padding_side == "left" else 0
                padded[i, offset:offset+len(label)] = torch.as_tensor(label)
            if "attention_mask" in batch:
                valid = batch["attention_mask"].bool()
            else:
                # Some tokenizers omit the mask. Real zeros can be tokens,
                # so recover spans from lengths rather than padding IDs.
                lengths = padded.new_tensor([len(row["input_ids"]) for row in rows])
                idx = torch.arange(padded.size(1), device=padded.device)
                if self.tokenizer.padding_side == "left":
                    valid = idx[None] >= padded.size(1) - lengths[:, None]
                else:
                    valid = idx[None] < lengths[:, None]
            # After the causal shift, only adjacent real tokens form a target.
            # This also removes a spurious pad -> first-token loss on the left.
            supervised = valid.clone()
            supervised[:, :1] = False
            supervised[:, 1:] &= valid[:, :-1]
            batch["labels"] = padded.masked_fill(~supervised, -100)

        return batch


def create_sft_trainer(
    model_name: str,
    dataset_name: str,
    output_dir: str,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-5,
    fp16: bool = False,
    bf16: bool = False,
    save_steps: int = 500,
    eval_steps: int = 500,
    max_length: int = 512,
    resume_from_checkpoint: Optional[str] = None,
    use_instruction_masking: bool = True,
) -> Trainer:
    """
    Create a Trainer for supervised fine-tuning with proper label shifting.

    Args:
        model_name: Pretrained model name or path
        dataset_name: Dataset name from HuggingFace Hub or local path
        output_dir: Directory to save checkpoints and outputs
        num_train_epochs: Number of training epochs
        per_device_train_batch_size: Batch size per device
        gradient_accumulation_steps: Number of gradient accumulation steps
        learning_rate: Learning rate
        fp16: Use FP16 mixed precision
        bf16: Use BF16 mixed precision
        save_steps: Save checkpoint every N steps
        eval_steps: Evaluate every N steps
        max_length: Maximum sequence length
        resume_from_checkpoint: Path to checkpoint to resume from
        use_instruction_masking: Whether to mask instruction tokens in loss

    Returns:
        Configured Trainer instance
    """
    # Preserve the requested precision. On a CPU-only host Transformers
    # otherwise checks GPU BF16 support before finding the actual device.
    if fp16 and bf16:
        raise ValueError("Choose only one mixed precision mode")
    from transformers.utils import is_torch_xla_available
    accelerator_available = (torch.accelerator.is_available() if hasattr(torch, "accelerator")
                             else torch.cuda.is_available() or torch.backends.mps.is_available()
                             or (hasattr(torch, "xpu") and torch.xpu.is_available()))
    cpu_only = not accelerator_available and not is_torch_xla_available()
    if cpu_only and (fp16 or bf16):
        requested = torch.bfloat16 if bf16 else torch.float16
        with torch.autocast("cpu", dtype=requested):
            probe = torch.ones(2, 2) @ torch.ones(2, 2)
        if probe.dtype != requested:
            raise RuntimeError(f"CPU autocast cannot provide {requested}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Set pad token if not exists (common for GPT models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # autocast is managed by Trainer
    )

    # Resize token embeddings if needed
    model.resize_token_embeddings(len(tokenizer))

    # Enable gradient checkpointing for memory efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Load dataset
    if os.path.exists(dataset_name):
        dataset = load_dataset("json", data_files=dataset_name)
    else:
        dataset = load_dataset(dataset_name)

    # Ensure we have train split
    if "train" not in dataset:
        # If only one split, use it as train
        if len(dataset) == 1:
            split_name = list(dataset.keys())[0]
            dataset = DatasetDict({"train": dataset[split_name]})
        else:
            raise ValueError("Dataset must have a 'train' split")

    # Split for validation if not exists
    if "validation" not in dataset and "test" not in dataset and len(dataset["train"]) > 1:
        split_dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)
        dataset["train"] = split_dataset["train"]
        dataset["validation"] = split_dataset["test"]

    eval_dataset_key = next((k for k in ("validation", "test") if k in dataset), None)

    # Preprocess dataset
    if use_instruction_masking:
        preprocess_fn = lambda examples: preprocess_function_with_instruction_masking(
            examples, tokenizer, max_length
        )
    else:
        preprocess_fn = lambda examples: preprocess_function(
            examples, tokenizer, max_length
        )

    tokenized_dataset = dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing dataset",
    )

    # All-ignored shifted targets would produce NaN mean losses.
    tokenized_dataset = tokenized_dataset.filter(
        lambda row: any(label != -100 for label in row["labels"][1:]))
    for key in ("train", eval_dataset_key):
        if key is not None and not len(tokenized_dataset[key]):
            raise ValueError(f"{key} contains no supervised next-token targets")

    # Create data collator
    data_collator = DataCollatorForCausalLM(tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        use_cpu=cpu_only,
        fp16=fp16,
        bf16=bf16,
        logging_steps=50,
        save_steps=save_steps,
        eval_steps=eval_steps,
        eval_strategy="steps" if eval_dataset_key else "no",
        save_strategy="steps",
        save_total_limit=3,  # Keep only last 3 checkpoints
        load_best_model_at_end=bool(eval_dataset_key),
        metric_for_best_model="eval_loss" if eval_dataset_key else None,
        greater_is_better=False,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        report_to="none",  # Disable wandb/tensorboard for simplicity
        remove_unused_columns=False,  # Keep our custom columns
        dataloader_num_workers=0,  # Set to 0 to avoid multiprocessing issues
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset[eval_dataset_key] if eval_dataset_key else None,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    if cpu_only and (fp16 or bf16):
        # Explicitly use the requested CPU AMP dtype in the loss context.
        trainer.use_cpu_amp = True
        trainer.amp_dtype = requested
    trainer._sft_resume = resume_from_checkpoint

    return trainer


def train_and_evaluate(
    trainer: Trainer,
    resume_from_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train the model and return training results.

    Args:
        trainer: Configured Trainer instance
        resume_from_checkpoint: Path to checkpoint to resume from

    Returns:
        Dictionary containing training metrics
    """
    # Train
    if resume_from_checkpoint is None:
        resume_from_checkpoint = getattr(trainer, "_sft_resume", None)
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Save final model
    trainer.save_model()

    # Evaluate
    eval_result = trainer.evaluate() if trainer.eval_dataset is not None else {}

    # Combine results
    results = {
        "train_loss": train_result.training_loss,
        "train_runtime": train_result.metrics["train_runtime"],
        "train_samples_per_second": train_result.metrics["train_samples_per_second"],
    }
    results.update({k:eval_result[k] for k in ("eval_loss", "eval_runtime", "eval_samples_per_second") if k in eval_result})
    return results


# Example usage
if __name__ == "__main__":
    # Example with a small dataset for testing
    trainer = create_sft_trainer(
        model_name="gpt2",
        dataset_name="tatsu-lab/alpaca",
        output_dir="./output_sft",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        fp16=False,  # Set to True if you have GPU with FP16 support
        save_steps=100,
        eval_steps=100,
        max_length=256,
    )

    results = train_and_evaluate(trainer)
    print("Training Results:")
    for key, value in results.items():
        print(f"  {key}: {value}")
