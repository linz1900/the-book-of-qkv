"""
Q07: Accelerate Training Loop - Reference Solution

使用 Accelerate 实现完整的训练循环，支持 DDP、多GPU、梯度裁剪、日志、检查点
"""

import os
import math
from typing import Optional, Dict, Any
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm.auto import tqdm


def train_with_accelerate(
    model,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    optimizer,
    lr_scheduler,
    num_epochs: int,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    output_dir: str = "./checkpoints",
    logging_steps: int = 10,
    save_steps: int = 500,
    resume_from_checkpoint: Optional[str] = None,
    mixed_precision: str = "no",
) -> Dict[str, Any]:
    """
    使用 Accelerate 实现完整训练循环

    Args:
        model: PyTorch 模型
        train_dataloader: 训练数据加载器
        eval_dataloader: 验证数据加载器
        optimizer: 优化器
        lr_scheduler: 学习率调度器
        num_epochs: 训练轮数
        gradient_accumulation_steps: 梯度累积步数
        max_grad_norm: 梯度裁剪阈值
        output_dir: 检查点保存目录
        logging_steps: 日志记录间隔
        save_steps: 检查点保存间隔
        resume_from_checkpoint: 从检查点恢复的路径

    Returns:
        训练日志字典
    """
    # 初始化 Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision,
        log_with=None,  # 可以设置为 "tensorboard", "wandb" 等
    )

    if logging_steps <= 0 or save_steps <= 0:
        raise ValueError("logging_steps and save_steps must be positive")
    # 创建输出目录
    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)

    # 准备模型、优化器、数据加载器
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # 计算总训练步数
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / gradient_accumulation_steps)
    max_train_steps = num_epochs * num_update_steps_per_epoch

    # 初始化日志
    logs = {
        "train_loss": [],
        "eval_loss": [],
        "learning_rates": [],
        "epochs": [],
    }

    # 恢复检查点
    starting_epoch = 0
    global_step = 0

    if resume_from_checkpoint is not None:
        if os.path.exists(resume_from_checkpoint):
            accelerator.print(f"Resuming from checkpoint: {resume_from_checkpoint}")
            accelerator.load_state(resume_from_checkpoint)

            # 从检查点目录名提取步数
            path = Path(resume_from_checkpoint)
            if path.name.startswith("checkpoint-"):
                global_step = int(path.name.split("-")[-1])
                starting_epoch = global_step // num_update_steps_per_epoch
                resume_step = (global_step % num_update_steps_per_epoch) * gradient_accumulation_steps
            else:
                resume_step = 0
        else:
            accelerator.print(f"Checkpoint {resume_from_checkpoint} not found, starting from scratch")
            resume_step = 0
    else:
        resume_step = 0

    # 训练循环
    accelerator.print("***** Running training *****")
    accelerator.print(f"  Num examples = {len(train_dataloader.dataset)}")
    accelerator.print(f"  Num Epochs = {num_epochs}")
    accelerator.print(f"  Instantaneous batch size per device = {train_dataloader.batch_size}")
    accelerator.print(f"  Gradient Accumulation steps = {gradient_accumulation_steps}")
    accelerator.print(f"  Total optimization steps = {max_train_steps}")

    # 进度条（仅主进程显示）
    progress_bar = tqdm(
        range(max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="Training",
    )

    # 更新进度条到恢复点
    progress_bar.update(global_step)

    for epoch in range(starting_epoch, num_epochs):
        model.train()
        total_loss = 0
        logged_batches = 0

        for step, batch in enumerate(train_dataloader):
            # 如果从检查点恢复，跳过已训练的步数
            if epoch == starting_epoch and step < resume_step:
                continue

            # 前向传播
            with accelerator.accumulate(model):
                outputs = model(**batch)
                loss = outputs.loss

                # 反向传播
                accelerator.backward(loss)

                # 梯度裁剪
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

                # 优化器步进
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # 累积损失（需要分离以避免内存泄漏）
            total_loss += loss.detach().float()
            logged_batches += 1

            # 更新全局步数
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                # 日志记录
                if global_step % logging_steps == 0:
                    avg_loss = accelerator.gather(total_loss).mean().item() / logged_batches
                    current_lr = lr_scheduler.get_last_lr()[0]

                    logs["train_loss"].append(avg_loss)
                    logs["learning_rates"].append(current_lr)

                    accelerator.print(
                        f"Epoch {epoch} | Step {global_step} | "
                        f"Loss: {avg_loss:.4f} | LR: {current_lr:.2e}"
                    )

                    total_loss = 0
                    logged_batches = 0

                # 保存检查点
                if global_step % save_steps == 0:
                    checkpoint_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(checkpoint_dir)
                    accelerator.print(f"Saved checkpoint to {checkpoint_dir}")

        # 每个epoch结束后评估
        eval_loss = evaluate(model, eval_dataloader, accelerator)
        logs["eval_loss"].append(eval_loss)
        logs["epochs"].append(epoch)

        accelerator.print(f"Epoch {epoch} completed | Eval Loss: {eval_loss:.4f}")

    # 训练结束，保存最终模型
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        final_dir = os.path.join(output_dir, "final_model")
        unwrapped_model.save_pretrained(final_dir, save_function=accelerator.save)
        accelerator.print(f"Training completed! Final model saved to {final_dir}")

    return logs


def evaluate(model, eval_dataloader, accelerator):
    """
    评估模型

    Args:
        model: 模型
        eval_dataloader: 评估数据加载器
        accelerator: Accelerator 实例

    Returns:
        平均评估损失
    """
    was_training = model.training
    model.eval()
    total_eval_loss = 0
    total_samples = 0

    for batch in tqdm(
        eval_dataloader,
        desc="Evaluating",
        disable=not accelerator.is_local_main_process,
    ):
        with torch.no_grad():
            outputs = model(**batch)
            loss = outputs.loss

        # Model loss is a batch mean. Count each sample once.
        weights = loss.detach().float().expand(batch["input_ids"].size(0)).contiguous()
        gather = getattr(accelerator, "gather_for_metrics", accelerator.gather)
        values = gather(weights)
        total_eval_loss += values.sum().item()
        total_samples += values.numel()

    model.train(was_training)
    if total_samples == 0:
        raise ValueError("empty evaluation dataset")
    return total_eval_loss / total_samples


# 额外功能：带混合精度训练的版本
def train_with_accelerate_mixed_precision(
    model,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    optimizer,
    lr_scheduler,
    num_epochs: int,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    output_dir: str = "./checkpoints",
    logging_steps: int = 10,
    save_steps: int = 500,
    resume_from_checkpoint: Optional[str] = None,
    mixed_precision: str = "no",  # "no", "fp16", "bf16"
) -> Dict[str, Any]:
    """
    使用混合精度训练的 Accelerate 训练循环

    Args:
        mixed_precision: 混合精度类型 ("no", "fp16", "bf16")
        其他参数同 train_with_accelerate

    Returns:
        训练日志字典
    """
    return train_with_accelerate(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        num_epochs=num_epochs,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_grad_norm=max_grad_norm,
        output_dir=output_dir,
        logging_steps=logging_steps,
        save_steps=save_steps,
        resume_from_checkpoint=resume_from_checkpoint,
        mixed_precision=mixed_precision,
    )


if __name__ == "__main__":
    """
    示例：如何使用 train_with_accelerate
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        DataCollatorWithPadding,
    )
    from torch.optim import AdamW
    from datasets import load_dataset

    # 准备模型和分词器
    model_name = "bert-base-uncased"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 准备数据集
    dataset = load_dataset("glue", "sst2")

    def tokenize_function(examples):
        return tokenizer(examples["sentence"], truncation=True, max_length=128)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # 准备数据加载器
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_dataloader = DataLoader(
        tokenized_datasets["train"].select(range(1000)),  # 仅使用1000样本做演示
        batch_size=16,
        shuffle=True,
        collate_fn=data_collator,
    )

    eval_dataloader = DataLoader(
        tokenized_datasets["validation"].select(range(100)),  # 仅使用100样本做演示
        batch_size=16,
        collate_fn=data_collator,
    )

    # 准备优化器和调度器
    optimizer = AdamW(model.parameters(), lr=5e-5)
    num_training_steps = len(train_dataloader) * 3  # 3 epochs
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps,
    )

    # 训练
    logs = train_with_accelerate(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        num_epochs=3,
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        output_dir="./output",
        logging_steps=10,
        save_steps=50,
    )

    print("\nTraining completed!")
    print(f"Final eval loss: {logs['eval_loss'][-1]:.4f}")
