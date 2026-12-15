"""
C-9B-卸载：原模型 bf16 权重放在内存里，DeepSpeed ZeRO-3 按层搬进显卡，只训练 LoRA。

用法（必须用 deepspeed 启动）：
  # 先用小模型跑通流程
  deepspeed --num_gpus 1 train_offload.py --model Qwen/Qwen3.5-0.8B --data train.jsonl --out runs/smoke --max-steps 20
  # 正式
  deepspeed --num_gpus 1 train_offload.py --model Qwen/Qwen3.5-9B --data train.jsonl --out runs/c9b-offload

每个 epoch 结束存一份：runs/c9b-offload/checkpoint-<步数>，按步数从小到大依次是第 1、2、3 个 epoch。
"""

import argparse

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

from sft_data import base_tokenizer, build_dataset, show_example

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def load_model(name):
    """Qwen3.5 带视觉编码器；先按纯文本模型加载，不行再按图文模型加载。"""
    try:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
    except (ValueError, KeyError):
        return AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16)


def language_targets(model):
    """只在语言部分挂 LoRA，跳过视觉编码器。"""
    names = [n for n, _ in model.named_modules()
             if n.split(".")[-1] in TARGETS and "visual" not in n and "vision" not in n]
    print(f"LoRA 将挂在 {len(names)} 个线性层上，例如 {names[:2]}")
    return names


def main():
    p = argparse.ArgumentParser(description="ZeRO-3 参数卸载 LoRA 训练")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ds", default="ds_offload.json")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=-1, help="试跑时设一个小数字")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--batch", type=int, default=4, help="每步多塞几条，分摊搬运权重的时间")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--local_rank", type=int, default=-1)  # deepspeed 启动器会传这个参数
    args = p.parse_args()

    # ① 先建 TrainingArguments：它会启用 DeepSpeed，
    #    之后加载模型时边读边切分到内存，不会先把整个模型读进来
    targs = TrainingArguments(
        output_dir=args.out,
        deepspeed=args.ds,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_steps=10,
        lr_scheduler_type="linear",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="epoch",
        save_only_model=True,
        report_to="none",
        seed=3407,
        remove_unused_columns=False,
    )

    # ② 加载原模型和分词器
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    model.enable_input_require_grads()   # 梯度检查点 + 冻结的词嵌入层需要它

    # ③ 挂 LoRA，参数和 C-4B 保持一致
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, bias="none",
        target_modules=language_targets(model), task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # ④ 数据
    rows = build_dataset(args.data, tok, args.max_len)
    show_example(rows[0], tok)

    # ⑤ 训练
    Trainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(rows),
        data_collator=DataCollatorForSeq2Seq(base_tokenizer(tok), padding=True, label_pad_token_id=-100),
    ).train()


if __name__ == "__main__":
    main()
