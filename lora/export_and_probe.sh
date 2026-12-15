#!/usr/bin/env bash
# 教程 6.5 的循环：每个 epoch 的 adapter 导出成 GGUF（6.1–6.3），放进 Ollama，用开发集答题。
# 和教程的差别：qwen3.5 的 Modelfile 有两行 FROM（语言模型 + 视觉投影 clip），
# 这里只把第一行换成我们的 GGUF，删掉视觉投影那一行（探针题全是文字）。
#
# 用法（在 ~/companion-lab/lora 下）：
#   bash export_and_probe.sh C-4B c4b Qwen/Qwen3.5-4B qwen3.5:4b runs/c4b 1 2 3
set -euo pipefail
GROUP=$1; TAG=$2; BASE=$3; OLLAMA_BASE=$4; RUNS=$5; shift 5

cd "$(dirname "$0")"
ollama show "$OLLAMA_BASE" --modelfile > "Modelfile.$TAG"
[ "$(grep -c '^FROM' "Modelfile.$TAG")" -ge 1 ]

for e in "$@"; do
  ADP="$RUNS/epoch-$e"; M="merged/$TAG-e$e"; NAME="xiaoyao-$TAG-e$e"
  echo "=== $GROUP epoch $e: $ADP → $NAME ==="
  if [ ! -f "$M.Q4_K_M.gguf" ]; then
    .venv-offload/bin/python export_gguf.py --base "$BASE" --adapter "$ADP" --out "$M"
    .venv-offload/bin/python llama.cpp/convert_hf_to_gguf.py "$M" --outtype bf16 --outfile "$M.bf16.gguf"
    llama.cpp/build/bin/llama-quantize "$M.bf16.gguf" "$M.Q4_K_M.gguf" Q4_K_M
    rm -r "$M" "$M.bf16.gguf"
  fi
  awk -v g="./$M.Q4_K_M.gguf" '/^FROM /{ if(!d){print "FROM " g; d=1}; next } {print}' \
      "Modelfile.$TAG" > "Modelfile.$TAG-e$e"
  [ "$(grep -c '^FROM' "Modelfile.$TAG-e$e")" -eq 1 ]
  ollama create "$NAME" -f "Modelfile.$TAG-e$e"
  (cd ../baseline && .venv/bin/python run_probes.py ../data/probes_dev.jsonl --name "$GROUP-e$e" \
      --model "$NAME" --no-memory --out-dir ../results/dev)
  ollama stop "$NAME" || true
done
echo "全部完成"
