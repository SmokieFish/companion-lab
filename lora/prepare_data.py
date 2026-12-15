"""
把剧本和事实问答拼成 LoRA 训练集。

输入：
  sessions.jsonl   剧本，每行 {"session": 3, "role": "user|assistant", "content": "...", "ts": 秒级时间戳}
  facts_qa.jsonl   make_fact_qa.py 的输出
  probes.jsonl     探针题，只用来查重，防止训练数据里混进考题

输出 train.jsonl，每行一条训练样本：
  {"source": "session:3", "messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}, ...]}

用法：
  python prepare_data.py --sessions ../data/sessions.jsonl --qa ../data/facts_qa.jsonl \
      --facts ../data/facts.jsonl --probes ../data/probes.jsonl --out train.jsonl
  # 只取某段时间（测「更新」时按模拟月切）：
  python prepare_data.py ... --since 2026-11-01 --until 2026-11-30 --out train_m2.jsonl
"""

import argparse
import difflib
import json
import random
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

# 剧本时间戳按北京时间算日期，不随机器时区变（WSL 默认可能是 UTC，凌晨的会话会被算成前一天）
TZ = timezone(timedelta(hours=8))

# 必须和 memory_baseline.py 里的 PERSONA 一字不差，答题时用的就是那一份
PERSONA = (
    "你是小遥，用户的朋友。说话自然、简短，像真人聊天，不用列表和标题。"
    "如果给了你「相关回忆」，只在确实相关时自然地提起，不要每次都翻旧账。"
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def day(ts):
    return datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d")


def system_msg(date):
    return {"role": "system", "content": f"{PERSONA}\n今天是 {date}。"}


def in_range(date, since, until):
    return (since is None or date >= since) and (until is None or date <= until)


def session_samples(rows, max_msgs, since, until):
    """按会话分组；太长的会话切成若干窗口，每个窗口以用户开头、以小遥结尾。"""
    sessions = OrderedDict()
    for r in rows:
        sessions.setdefault(r["session"], []).append(r)

    samples = []
    for sid, msgs in sessions.items():
        date = day(msgs[0]["ts"])
        if not in_range(date, since, until):
            continue
        for i in range(0, len(msgs), max_msgs):
            window = msgs[i:i + max_msgs]
            while window and window[0]["role"] != "user":
                window = window[1:]
            while window and window[-1]["role"] != "assistant":
                window = window[:-1]
            if not any(m["role"] == "assistant" for m in window):
                continue
            messages = [system_msg(date)] + [
                {"role": m["role"], "content": m["content"]} for m in window
            ]
            samples.append({"source": f"session:{sid}", "messages": messages})
    return samples


def too_close(question, probe_questions, threshold):
    """和任意一道探针题的字面相似度超过阈值就算重复。"""
    for pq in probe_questions:
        sm = difflib.SequenceMatcher(None, question, pq)
        if sm.real_quick_ratio() >= threshold and sm.quick_ratio() >= threshold and sm.ratio() >= threshold:
            return pq
    return None


def replaced_ids(facts, until):
    """截止日期之前已经被新事实替换掉的旧事实，它们的问答不再训练（否则会教出过时的答案）。"""
    return {f["replaces"] for f in facts
            if f.get("replaces") and (until is None or f["date"] <= until)}


def qa_samples(rows, probe_questions, threshold, since, until, stale=()):
    samples, dropped = [], []
    for r in rows:
        if r["fact_id"] in stale:
            continue
        date = r.get("date") or "未知日期"
        if r.get("date") and not in_range(date, since, until):
            continue
        hit = too_close(r["question"], probe_questions, threshold)
        if hit:
            dropped.append((r["question"], hit))
            continue
        samples.append({
            "source": f"qa:{r['fact_id']}",
            "messages": [
                system_msg(date),
                {"role": "user", "content": r["question"]},
                {"role": "assistant", "content": r["answer"]},
            ],
        })
    return samples, dropped


def main():
    p = argparse.ArgumentParser(description="拼 LoRA 训练集")
    p.add_argument("--sessions", required=True)
    p.add_argument("--qa", help="facts_qa.jsonl，不给就只用对话")
    p.add_argument("--probes", required=True, help="探针题，用来查重")
    p.add_argument("--facts", help="facts.jsonl；给了就跳过已被替换的旧事实的问答")
    p.add_argument("--out", required=True)
    p.add_argument("--since", help="只要这一天及以后的，格式 2026-10-01")
    p.add_argument("--until", help="只要这一天及以前的")
    p.add_argument("--max-msgs", type=int, default=20, help="每个窗口最多几条消息")
    p.add_argument("--sim", type=float, default=0.7, help="和探针题相似度超过它就丢弃")
    p.add_argument("--seed", type=int, default=3407)
    args = p.parse_args()

    probe_questions = [q["question"] for q in load_jsonl(args.probes)]
    samples = session_samples(load_jsonl(args.sessions), args.max_msgs, args.since, args.until)
    n_sessions = len(samples)

    dropped = []
    if args.qa:
        stale = replaced_ids(load_jsonl(args.facts), args.until) if args.facts else set()
        if stale:
            print(f"已被替换的旧事实 {sorted(stale)}，它们的问答不训练")
        qa, dropped = qa_samples(load_jsonl(args.qa), probe_questions, args.sim, args.since, args.until, stale)
        samples += qa

    random.Random(args.seed).shuffle(samples)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"对话样本 {n_sessions} 条，问答样本 {len(samples) - n_sessions} 条，共 {len(samples)} 条 → {args.out}")
    if dropped:
        print(f"因为和探针题太像，丢弃了 {len(dropped)} 组问答，例如：")
        for q, pq in dropped[:5]:
            print(f"  训练问句「{q}」 ≈ 探针题「{pq}」")


if __name__ == "__main__":
    main()
