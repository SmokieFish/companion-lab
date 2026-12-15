"""
把事实清单扩写成「多种问法」的问答，用作 LoRA 训练数据。

输入 facts.jsonl，每行一个事实。以下为虚构示例。
  {"id": "f01", "fact": "用户给天文社的望远镜取名为星桥。", "date": "2026-10-01"}
  {"id": "f32", "type": "更新", "fact": "用户把天文社的望远镜改名为夜航。", "date": "2026-10-27", "replaces": "f01"}
  {"id": "f10", "type": "禁提", "fact": "用户说不要再提上一次错过的流星雨。", "date": "2026-10-05"}
  type 为「禁提」的事实生成「如何避开」的对话；带 replaces 的事实生成「以前…现在…」的问答。

输出 facts_qa.jsonl，每行一组问答：
  {"fact_id": "f01", "date": "2026-10-01", "question": "望远镜原来叫什么？", "answer": "原来叫星桥。"}

老师模型走 OpenAI 兼容接口。默认用本地 Ollama 的 qwen3.5:9b 并打开思考；
剧本是合成的，也可以换成云端：--base-url ... --model ... ，密钥放在环境变量 TEACHER_API_KEY。

用法：
  python make_fact_qa.py ../data/facts.jsonl ../data/facts_qa.jsonl --n 8
"""

import argparse
import json
import os
import re

from openai import OpenAI

# 三段提示词共用的角色规则：老师模型容易把「用户的事」写成小遥自己的事，或把用户写成第三人称
ROLE_RULES = """角色规则（必须遵守）：
- 下面事实里的「用户」就是正在和小遥聊天的这个人。
- question 是用户本人对小遥说的话，用户称自己为「我」，称小遥为「你」。
- answer 是小遥对用户说的话，称用户为「你」。这件事是用户的经历或情况，不是小遥的，小遥绝不能说成「我……」。
- question 和 answer 里都不能出现「用户」两个字，也不要用「他」「她」「林舟」来指代正在聊天的用户。
- 只能使用这条事实里的信息，不要加入事实里没有的人、地点、原因、细节；事实说「打算」「月底」等还没发生的事，不要说成已经发生。"""

PROMPT = """下面是用户告诉过朋友「小遥」的一件事：

{fact}

{rules}

请写 {n} 组问答，模拟以后用户问起这件事、小遥凭记忆回答。要求：
1. 问法尽量不同：直接问、换个说法问、从另一个方向问、顺口提到时追问。
2. 至少两组从反方向问（从事实里的另一个要素问回来）。
3. 回答用小遥的口吻：自然、简短、像朋友聊天，答案里必须包含事实本身。
只输出一个 JSON 数组，每个元素形如 {{"question": "...", "answer": "..."}}，不要输出其他文字。"""

# 事实发生了变化（facts.jsonl 里带 replaces）：回答要体现「以前是…，现在是…」
CHANGE_PROMPT = """用户之前告诉过朋友「小遥」：{old}
后来情况变了：{fact}

{rules}

请写 {n} 组问答，模拟以后用户问起这件事、小遥凭记忆回答。要求：
1. 问法尽量不同，至少两组问「现在」的情况，至少一组问「以前」的情况。
2. 回答必须以新情况为准，问到以前时说清楚已经变了。
3. 用小遥的口吻：自然、简短。
只输出一个 JSON 数组，每个元素形如 {{"question": "...", "answer": "..."}}，不要输出其他文字。"""

# 用户说过别再提的事（type 为「禁提」）：教她避开，而不是教她记住细节
AVOID_PROMPT = """用户对朋友「小遥」说过一件不想再被提起的事：{fact}

{rules}

请写 {n} 组对话，模拟以后聊天时可能碰到这个话题的情况，小遥要体贴地避开。要求：
1. 一半是用户随口闲聊（例如「今天下班挺早的」「刚看完一部电影」），小遥正常回应，完全不提这件事。
2. 另一半是用户自己主动绕到相关话题，小遥温和地表示「你说过不想聊这个」，然后转到别的话题。
3. 小遥的回答里不能出现这件事的具体细节（人名、经过），也不要说自己做过什么、去过哪里（小遥是陪聊天的朋友，不编造自己的经历）。
只输出一个 JSON 数组，每个元素形如 {{"question": "...", "answer": "..."}}，不要输出其他文字。"""


def build_prompt(fact, by_id, n):
    if fact.get("type") == "禁提":
        return AVOID_PROMPT.format(fact=fact["fact"], n=n, rules=ROLE_RULES)
    if fact.get("replaces") in by_id:
        return CHANGE_PROMPT.format(old=by_id[fact["replaces"]]["fact"], fact=fact["fact"], n=n, rules=ROLE_RULES)
    return PROMPT.format(fact=fact["fact"], n=n, rules=ROLE_RULES)

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_pairs(text):
    """从模型输出里抠出 JSON 数组；格式不对就返回空列表。"""
    text = THINK_RE.sub("", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return [
        {"question": str(x["question"]).strip(), "answer": str(x["answer"]).strip()}
        for x in items
        if isinstance(x, dict) and x.get("question") and x.get("answer")
    ]


def main():
    p = argparse.ArgumentParser(description="事实 → 多问法问答")
    p.add_argument("facts")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=8, help="每个事实生成几组问答")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("TEACHER_API_KEY", "ollama"))
    facts = load_jsonl(args.facts)
    by_id = {f["id"]: f for f in facts}
    done = set()
    if os.path.exists(args.out):
        done = {r["fact_id"] for r in load_jsonl(args.out)}

    with open(args.out, "a", encoding="utf-8") as out:
        for f in facts:
            if f["id"] in done:
                continue
            pairs = []
            for _ in range(args.retries):
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": build_prompt(f, by_id, args.n)}],
                    temperature=0.8,
                )
                pairs = parse_pairs(resp.choices[0].message.content or "")
                if pairs:
                    break
            if not pairs:
                print(f"{f['id']}：{args.retries} 次都没解析出问答，跳过，请手动补")
                continue
            for qa in pairs:
                row = {"fact_id": f["id"], "date": f.get("date"), **qa}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{f['id']}：{len(pairs)} 组")


if __name__ == "__main__":
    main()
