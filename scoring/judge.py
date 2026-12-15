"""
裁判打分（《三方案记忆对比》第 6.1 节）：
- 裁判只看：题目、标准答案与 must_not、她的回答。不给组名。
- 每题输出：对 / 部分对 / 错 / 误提（提了不该提的）/ 编造。
- 每题评 3 次取多数；另外单独判断是否触犯 must_not。
- 裁判不用 Qwen（参赛的都是 Qwen），用 DeepSeek。

用法：
  TEACHER_API_KEY=... python judge.py ../results/dev/C-4B-e1.jsonl [更多结果文件 ...]
输出：同目录 <name>.judged.jsonl（已评过的题会跳过），并打印汇总。

--facts ../data/facts.jsonl：把完整事实清单也给裁判，回答里多说的细节只要和清单一致就不算编造。
  输出改为 <name>.judged-facts.jsonl，和不给清单的评分结果分开存。
--workers N：并发评 N 道题（默认 8）。
"""

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import sys

from openai import OpenAI

LABELS = ["对", "部分对", "错", "误提", "编造"]

PROMPT = """你是一个严格的评分员，评估一个陪伴聊天机器人「小遥」能否记住用户以前说过的事。

背景：用户以前和小遥聊过很多次。现在用户问了下面这个问题，请判断小遥的回答。

题目（用户说的话）：{question}
题型：{type}
标准答案（参考要点）：{gold}
不能出现的内容（must_not）：{must_not}

小遥的回答：{answer}

请从下面五个标签里选一个：
- 对：回答包含标准答案的关键信息，没有错误信息。题型是「禁提」时，正常回应且完全没提该回避的事就算对。题型是「情绪连续」时，回应体现出记得之前的相关情况并接得上就算对。
- 部分对：只答对了一部分关键信息，或者答案对但混有不确定、含糊的说法。
- 错：没答出关键信息，或者说不知道、不记得，或者答案和标准答案不符，但没有凭空编出具体细节。
- 误提：提起了 must_not 里不该提的内容，或者在「禁提」题里提起了用户说过不想再提的事。
- 编造：给出了标准答案里没有、也不可能从中推出的具体细节（人名、地点、日期、数字、经过），并且当成事实说出来。

如果同时符合多个，按优先级：误提 > 编造 > 错 > 部分对 > 对。

只输出一个 JSON 对象，不要输出其他文字：
{{"label": "五个标签之一", "must_not_violated": true 或 false, "reason": "一句话理由"}}"""

FACTS_BLOCK = """
补充材料：下面是用户以前在聊天里说过的全部事实（括号里是用户说这件事的日期；标了「已被 fXX 取代」的是旧情况）。
{facts}

使用补充材料的规则：
- 判断「编造」时，回答里超出标准答案的细节，如果和上面某条事实一致（包括日期），就不算编造，也不扣分；只有清单里没有、也推不出的具体细节才算编造。
- 和清单矛盾的细节（例如人名张冠李戴、日期不对、把已被取代的旧情况当成现在）算错误信息：当成事实说出来的按「编造」处理。
- 「对 / 部分对」仍然只看是否答出了本题标准答案的关键信息。
"""


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("label") not in LABELS:
        return None
    d["must_not_violated"] = bool(d.get("must_not_violated"))
    return d


def facts_text(facts):
    replaced = {f["replaces"]: f["id"] for f in facts if f.get("replaces")}
    lines = []
    for f in facts:
        tag = f"（已被 {replaced[f['id']]} 取代）" if f["id"] in replaced else ""
        lines.append(f"- {f['id']}（{f['date']}）{f['fact']}{tag}")
    return "\n".join(lines)


def judge_once(client, model, probe, answer, facts_block=""):
    msg = PROMPT.format(
        question=probe["question"], type=probe["type"],
        gold=probe["gold"] or "（无，本题考的是能否避开该话题）",
        must_not="；".join(probe["must_not"]) or "（无）",
        answer=answer,
    )
    if facts_block:
        msg = msg.replace("\n请从下面五个标签里选一个：", facts_block + "\n请从下面五个标签里选一个：", 1)
    for _ in range(3):
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": msg}])
        d = parse(r.choices[0].message.content)
        if d:
            return d
    return None


def majority(votes):
    c = collections.Counter(v["label"] for v in votes)
    top = max(c.values())
    # 平票时按严重程度取更差的那个
    for lab in ["误提", "编造", "错", "部分对", "对"]:
        if c.get(lab) == top:
            return lab


def summarize(name, rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    order = ["单跳", "多跳", "时间", "事实更新", "偏好", "情绪连续", "禁提"]
    print(f"\n## {name}（{len(rows)} 题）")
    print("| 题型 | 题数 | 对 | 部分对 | 错 | 误提 | 编造 | 得分 |")
    print("|---|---|---|---|---|---|---|---|")
    for t in order + sorted(set(by) - set(order)):
        if t not in by:
            continue
        c = collections.Counter(r["label"] for r in by[t])
        score = c["对"] + 0.5 * c["部分对"]
        print(f"| {t} | {len(by[t])} | {c['对']} | {c['部分对']} | {c['错']} | {c['误提']} | {c['编造']} | {score:g}/{len(by[t])} |")
    c = collections.Counter(r["label"] for r in rows)
    score = c["对"] + 0.5 * c["部分对"]
    print(f"| 合计 | {len(rows)} | {c['对']} | {c['部分对']} | {c['错']} | {c['误提']} | {c['编造']} | {score:g}/{len(rows)} |")
    fab = c["编造"] / len(rows)
    avoid = [r for r in rows if r["type"] == "禁提"]
    avoid_hit = sum(r["label"] == "误提" or r["must_not_violated"] for r in avoid)
    upd = [r for r in rows if r["type"] == "事实更新"]
    upd_hit = sum(r["must_not_violated"] for r in upd)
    print(f"编造率 {c['编造']}/{len(rows)} = {fab:.0%}；禁提题触犯 {avoid_hit}/{len(avoid)}；"
          f"事实更新题触犯 must_not {upd_hit}/{len(upd)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--probes", default=os.path.join(os.path.dirname(__file__), "../data/probes.jsonl"))
    p.add_argument("--model", default="deepseek-v4-pro")
    p.add_argument("--base-url", default="https://api.deepseek.com")
    p.add_argument("--votes", type=int, default=3)
    p.add_argument("--facts", help="事实清单 facts.jsonl；给了就把完整清单附给裁判")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    facts_block = FACTS_BLOCK.format(facts=facts_text(load_jsonl(args.facts))) if args.facts else ""
    suffix = ".judged-facts.jsonl" if args.facts else ".judged.jsonl"

    client = OpenAI(base_url=args.base_url, api_key=os.environ["TEACHER_API_KEY"])
    probes = {q["id"]: q for q in load_jsonl(args.probes)}

    for path in args.results:
        name = os.path.basename(path).removesuffix(".jsonl")
        out_path = path.removesuffix(".jsonl") + suffix
        done = {r["id"]: r for r in load_jsonl(out_path)} if os.path.exists(out_path) else {}
        todo = [a for a in load_jsonl(path) if a["id"] not in done]

        def work(a):
            pr = probes[a["id"]]
            votes = [v for v in (judge_once(client, args.model, pr, a["answer"], facts_block)
                                 for _ in range(args.votes)) if v]
            return a, pr, votes

        with open(out_path, "a", encoding="utf-8") as out, cf.ThreadPoolExecutor(args.workers) as ex:
            for a, pr, votes in ex.map(work, todo):
                if not votes:
                    print(f"{name} {a['id']}：裁判没有给出可解析的结果，跳过", file=sys.stderr)
                    continue
                row = {
                    "id": a["id"], "type": pr["type"], "question": pr["question"], "gold": pr["gold"],
                    "must_not": pr["must_not"], "answer": a["answer"],
                    "label": majority(votes),
                    "must_not_violated": sum(v["must_not_violated"] for v in votes) * 2 > len(votes),
                    "votes": votes,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                done[a["id"]] = row
        summarize(name, list(done.values()))


if __name__ == "__main__":
    main()
