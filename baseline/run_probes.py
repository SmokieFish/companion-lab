"""
批量跑探针题（方案 A 的四个变体，以及 C 组 LoRA 模型都用它答题）

前提：已用 memory_baseline.py import 灌入剧本，本文件和 memory_baseline.py 放在同一目录。

用法：
  python run_probes.py ../data/probes.jsonl --name A-9B-snippet --mode snippet
  python run_probes.py ../data/probes.jsonl --name A-9B-chunk   --mode chunk
  python run_probes.py ../data/probes.jsonl --name A-4B         --model qwen3.5:4b
  python run_probes.py ../data/probes.jsonl --name 无记忆-9B     --no-memory
  python run_probes.py ../data/probes.jsonl --name C-4B         --model xiaoyao-c4b --no-memory

结果写到 ../results/<name>.jsonl，每行一道题。中途中断后重跑同一命令会跳过已答的题。
"""

import argparse
import json
import os
import time

import memory_baseline as mb


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description="批量跑探针题")
    p.add_argument("probes", help="probes.jsonl 路径")
    p.add_argument("--name", required=True, help="组名，也是结果文件名")
    p.add_argument("--mode", choices=["snippet", "chunk"], default="snippet")
    p.add_argument("--model", default=mb.CHAT_MODEL, help="Ollama 里的模型名")
    p.add_argument("--no-memory", action="store_true", help="关掉检索，只保留最近对话")
    p.add_argument("--out-dir", default="../results")
    args = p.parse_args()

    mb.CHAT_MODEL = args.model
    if args.no_memory:
        mb.MIN_SIM = 1.1  # 余弦相似度最大为 1，检索结果永远为空

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.name}.jsonl")
    done = {r["id"] for r in load_jsonl(out_path)} if os.path.exists(out_path) else set()

    probes = load_jsonl(args.probes)
    todo = [q for q in probes if q["id"] not in done]
    print(f"{args.name}：共 {len(probes)} 题，已答 {len(done)}，本次要答 {len(todo)}")
    print(f"模型 {mb.CHAT_MODEL}，模式 {args.mode}，检索{'关' if args.no_memory else '开'}")

    db = mb.connect()
    with open(out_path, "a", encoding="utf-8") as out:
        for i, q in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                answer, memories, timing = mb.reply(db, q["question"], args.mode, save=False)
                error = None
            except Exception as e:  # 单题失败不影响其他题，记下来稍后重跑
                answer, memories, timing, error = "", [], {}, repr(e)
            timing["total"] = time.perf_counter() - t0
            row = {
                "id": q["id"],
                "type": q.get("type"),
                "group": args.name,
                "question": q["question"],
                "answer": answer,
                "memories": memories,
                "injected_chars": sum(len(m) for m in memories),
                "timing": {k: round(v, 3) for k, v in timing.items()},
                "error": error,
            }
            if error is None:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            print(f"[{i}/{len(todo)}] {q['id']} {timing['total']:.1f}s"
                  + (f"  出错：{error}" if error else ""))

    print(f"完成，结果在 {out_path}")


if __name__ == "__main__":
    main()
