"""
两个训练脚本共用：把 train.jsonl 变成模型能吃的 token，并且只在「小遥说的话」上算误差。

做法：
1. 用模型自带的聊天模板把一条样本渲染成一整段文本。
2. 在文本里找出每段助手回复：从 "<|im_start|>assistant\n" 之后，到 "<|im_end|>"（含）为止。
   模板若在回复前插入空的 <think></think>，跳过它，不训练。
3. 分词时要每个 token 在原文里的字符位置（offsets），落在助手回复里的 token 保留标签，
   其余标签设为 -100（PyTorch 的交叉熵会忽略 -100）。
"""

import json

IGNORE = -100
ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"


def base_tokenizer(tok):
    """多模态模型返回的是 processor，里面的 .tokenizer 才是分词器。"""
    return getattr(tok, "tokenizer", tok)


def render(tok, messages):
    """用聊天模板把多轮对话渲染成文本，关掉思考模式。"""
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except Exception:
        # 有些 processor 要求 content 写成 [{"type": "text", "text": ...}]
        alt = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        return tok.apply_chat_template(
            alt, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )


def assistant_spans(text):
    """返回每段助手回复在文本里的 [开始, 结束) 字符位置。"""
    spans, pos = [], 0
    while True:
        s = text.find(ASSISTANT_START, pos)
        if s < 0:
            return spans
        start = s + len(ASSISTANT_START)
        end = text.find(TURN_END, start)
        end = len(text) if end < 0 else end + len(TURN_END)
        if text.startswith("<think>", start):          # 跳过空的思考块
            close = text.find("</think>", start)
            if 0 <= close < end:
                start = close + len("</think>")
                while start < end and text[start] in "\n ":
                    start += 1
        spans.append((start, end))
        pos = end


def encode(tok, messages, max_len):
    text = render(tok, messages)
    spans = assistant_spans(text)
    enc = base_tokenizer(tok)(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = []
    for tid, (a, b) in zip(ids, offsets):
        inside = any(s <= a and b <= e for s, e in spans) and b > a
        labels.append(tid if inside else IGNORE)
    ids, labels = ids[:max_len], labels[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def build_dataset(path, tok, max_len):
    rows, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = encode(tok, json.loads(line)["messages"], max_len)
            if all(l == IGNORE for l in item["labels"]):
                skipped += 1      # 截断后一句助手回复都不剩，没法训练
                continue
            rows.append(item)
    print(f"训练样本 {len(rows)} 条（因过长被跳过 {skipped} 条），最长 {max(len(r['input_ids']) for r in rows)} token")
    return rows


def show_example(item, tok):
    """打印第一条样本里「要训练的部分」，开训前人工看一眼。"""
    t = base_tokenizer(tok)
    kept = [i for i, l in zip(item["input_ids"], item["labels"]) if l != IGNORE]
    print("—— 完整输入 ——")
    print(t.decode(item["input_ids"]))
    print("—— 只有这些会算误差（应当只有小遥说的话）——")
    print(t.decode(kept))
