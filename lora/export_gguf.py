"""
把训练好的 LoRA adapter 合并进 bf16 原模型，存成普通的 Hugging Face 模型目录，
之后用 llama.cpp 转成 GGUF。三条路线都用它，全程在 CPU 上做，不占显存。

用法：
  python export_gguf.py --base Qwen/Qwen3.5-4B --adapter runs/c4b/epoch-2 --out merged/c4b-e2
  python export_gguf.py --base Qwen/Qwen3.5-9B --adapter runs/c9b-qlora/epoch-2 --out merged/c9b-qlora-e2
  python export_gguf.py --base Qwen/Qwen3.5-9B --adapter runs/c9b-offload/checkpoint-120 --out merged/c9b-offload-e2

内存：4B 约 8GB，9B 约 18GB。
"""

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def lora_applied(model):
    """LoRA 的 B 矩阵初始为 0，训练后不为 0。全是 0 说明 adapter 没对上层名、没加载进去。"""
    total = 0.0
    for name, param in model.named_parameters():
        if "lora_B" in name:
            total += param.detach().abs().sum().item()
    return total > 0


def main():
    p = argparse.ArgumentParser(description="合并 LoRA")
    p.add_argument("--base", required=True, help="原模型，必须是 bf16 原版")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    merged = None
    # Qwen3.5 带视觉编码器；adapter 是按哪种结构训练的，就得按哪种结构加载，两种都试
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        try:
            base = cls.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cpu")
        except (ValueError, KeyError):
            continue
        model = PeftModel.from_pretrained(base, args.adapter)
        if lora_applied(model):
            print(f"用 {cls.__name__} 加载成功，adapter 已对上")
            merged = model.merge_and_unload()
            break
        print(f"用 {cls.__name__} 加载后 adapter 没对上，换一种结构再试")
        del model, base

    if merged is None:
        raise SystemExit("两种结构都没对上 adapter，检查 --base 是否和训练时同一个模型")

    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter if _has_tokenizer(args.adapter) else args.base).save_pretrained(args.out)
    print(f"已合并到 {args.out}。下一步：")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {args.out} --outtype bf16 --outfile {args.out}.bf16.gguf")
    print(f"  llama.cpp/build/bin/llama-quantize {args.out}.bf16.gguf {args.out}.Q4_K_M.gguf Q4_K_M")


def _has_tokenizer(path):
    return os.path.exists(os.path.join(path, "tokenizer_config.json"))


if __name__ == "__main__":
    main()
