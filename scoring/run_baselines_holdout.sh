#!/usr/bin/env bash
# 1) 开发集补跑基线组  2) 保留集：三组 LoRA（锁定 e2）+ 基线组  3) 全部用 judge.py 评分
# 中断后重跑会跳过已答 / 已评的题。
set -uo pipefail
cd "$(dirname "$0")/../baseline" || exit 1
PY=.venv/bin/python

# 组名|参数
BASELINES=(
  "无记忆-4B|--model qwen3.5:4b --no-memory"
  "无记忆-9B|--model qwen3.5:9b --no-memory"
  "A-4B-snippet|--model qwen3.5:4b --mode snippet"
  "A-4B-chunk|--model qwen3.5:4b --mode chunk"
  "A-9B-snippet|--model qwen3.5:9b --mode snippet"
  "A-9B-chunk|--model qwen3.5:9b --mode chunk"
)
LORA=(
  "C-4B-e2|--model xiaoyao-c4b-e2 --no-memory"
  "C-9B-QLoRA-e2|--model xiaoyao-c9bq-e2 --no-memory"
  "C-9B-卸载-e2|--model xiaoyao-c9bo-e2 --no-memory"
)

run() {  # run <probes> <outdir> <entry>
  local name=${3%%|*} args=${3#*|} model
  model=$(sed -E 's/.*--model ([^ ]+).*/\1/' <<<"$args")
  echo "=== $(date +%T) $2 $name ==="
  $PY run_probes.py "$1" --name "$name" $args --out-dir "$2" | tail -1
  ollama stop "$model" >/dev/null 2>&1 || true
}

for b in "${BASELINES[@]}"; do run ../data/probes_dev.jsonl ../results/dev "$b"; done
for b in "${LORA[@]}" "${BASELINES[@]}"; do run ../data/probes_holdout.jsonl ../results/holdout "$b"; done

cd ../scoring
: "${TEACHER_API_KEY:?Set TEACHER_API_KEY before running the evaluator}"
dev=(); for b in "${BASELINES[@]}"; do dev+=("../results/dev/${b%%|*}.jsonl"); done
hold=(); for b in "${LORA[@]}" "${BASELINES[@]}"; do hold+=("../results/holdout/${b%%|*}.jsonl"); done
echo "=== $(date +%T) judge dev baselines ==="
../baseline/.venv/bin/python judge.py "${dev[@]}" > ../results/dev/baselines.judge.log 2>&1; echo "exit=$?" >> ../results/dev/baselines.judge.log
echo "=== $(date +%T) judge holdout ==="
../baseline/.venv/bin/python judge.py "${hold[@]}" > ../results/holdout/holdout.judge.log 2>&1; echo "exit=$?" >> ../results/holdout/holdout.judge.log
echo "=== $(date +%T) 全部完成 ==="
