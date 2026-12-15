"""
用 Unsloth 训练 LoRA：C-4B（默认）和 C-9B-QLoRA（加 --4bit）。

用法：
  # C-4B
  python train_unsloth.py --model Qwen/Qwen3.5-4B --data train.jsonl --out runs/c4b
  # C-9B-QLoRA
  python train_unsloth.py --model Qwen/Qwen3.5-9B --4bit --data train.jsonl --out runs/c9b-qlora
  # 在上一版基础上继续训（测「更新」）
  python train_unsloth.py --model Qwen/Qwen3.5-4B --resume runs/c4b/epoch-2 --data train_m2.jsonl --out runs/c4b-m2

每个 epoch 结束存一份 adapter：runs/c4b/epoch-1、epoch-2 ……，第 6 步用开发集挑一个。
"""

import argparse
import os

from unsloth import FastLanguageModel  # 必须在 transformers 之前导入

from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
from datasets import Dataset

from sft_data import base_tokenizer, build_dataset, show_example

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class SaveEachEpoch(TrainerCallback):
    """每个 epoch 结束把 adapter 存到 out/epoch-N。"""

    def __init__(self, out, model, tok):
        self.out, self.model, self.tok = out, model, tok

    def on_epoch_end(self, args, state, control, **kw):
        path = os.path.join(self.out, f"epoch-{round(state.epoch)}")
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        print(f"已保存 {path}")


def main():
    p = argparse.ArgumentParser(description="Unsloth LoRA 训练")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--4bit", dest="four_bit", action="store_true", help="QLoRA：原模型按 4-bit 加载")
    p.add_argument("--resume", help="在已有 adapter 上继续训")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accum", type=int, default=4)
    args = p.parse_args()

    # ① 加载原模型（冻结）。--resume 时直接加载「原模型 + 已有 adapter」
    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.resume or args.model,
        max_seq_length=args.max_len,
        load_in_4bit=args.four_bit,
        load_in_16bit=not args.four_bit,
        full_finetuning=False,
    )

    # ② 挂 LoRA。参数取自 Unsloth 官方 Qwen3.5 教程
    if not args.resume:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.rank,
            lora_alpha=args.rank,
            lora_dropout=0,
            bias="none",
            target_modules=TARGETS,
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
    model.print_trainable_parameters()

    # ③ 准备数据，并打印一条样本人工检查
    rows = build_dataset(args.data, tok, args.max_len)
    show_example(rows[0], tok)
    dataset = Dataset.from_list(rows)

    # ④ 训练
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(base_tokenizer(tok), padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.accum,
            learning_rate=args.lr,
            warmup_steps=10,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            bf16=True,
            logging_steps=5,
            save_strategy="no",          # 由 SaveEachEpoch 负责保存
            report_to="none",
            seed=3407,
            remove_unused_columns=False,
        ),
        callbacks=[SaveEachEpoch(args.out, model, tok)],
    )
    trainer.train()


if __name__ == "__main__":
    main()
