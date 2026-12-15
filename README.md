# 小遥 · 对话记忆实验

比较原话片段检索、分块检索和参数微调，观察多个会话后模型能否跟上事实变化。仓库保留检索、训练、导出与评分脚本。原始对话、个人事实、评测回答、密钥和权重不入库。examples 中是另外编写的天文社虚构示例，用于验证输入格式。

## 在本地跑一次检索

需要 Python 3.10+ 和本地运行的 Ollama。先准备 bge-m3 与 qwen3.5:4b，再从仓库根目录执行以下命令。导入会向当前目录的 SQLite 库追加数据，请在空目录首次运行。

~~~sh
python -m pip install openai numpy
ollama pull bge-m3
ollama pull qwen3.5:4b
cd baseline
python memory_baseline.py import ../examples/sessions.jsonl
python run_probes.py ../examples/probes.jsonl --name demo-snippet --model qwen3.5:4b --mode snippet
python run_probes.py ../examples/probes.jsonl --name demo-chunk --model qwen3.5:4b --mode chunk
~~~

## 实验流程

- baseline 将消息原文与嵌入写入 SQLite，比较整块、原话片段和无记忆设置。示例用的题量只适合检查流程。
- lora 中的 make_fact_qa、prepare_data 和 sft_data 负责问答扩写、去重和监督标注。train_unsloth 和 train_offload 分别保留了低比特和 DeepSpeed 训练路线。训练与推理依赖应隔离安装。导出需要自行准备 llama.cpp 与模型文件，批量导出脚本会清理中间产物。
- scoring 用多次独立评分检查事实更新、时间推理等类别。judge.py 默认将待评估文本发送至外部模型服务，只有在确认内容可发送后再使用。密钥通过 TEACHER_API_KEY 传入。批处理脚本针对原实验目录，需要自行准备数据、环境和输出路径。

## 原实验记录

60 道探针题分为 39 道开发题和 21 道保留题。保留集满分 21 分，答对一部分计半分。4B 无记忆组为 4 分，4B 原话片段检索组为 17 分，9B QLoRA 组为 10 分。后两组的模型规模和方法同时变化，不能单独归因。原始语料未随代码提供，虚构示例无法重现这些分数。
