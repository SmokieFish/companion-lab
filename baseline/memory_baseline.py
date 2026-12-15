"""
原文检索记忆基线（对应研究计划里的 A1 / A2）

做法：
- 每条消息原样存进 SQLite，同时存一份嵌入向量（写入不调用大模型）。
- 每攒满 CHUNK_SIZE 条消息切成一块，块也存一份嵌入。
- 检索：用最近的用户消息做查询，numpy 暴力算余弦相似度。
    chunk   模式（A1）：注入最相关的前 TOP_K 块完整原文
    snippet 模式（A2）：只注入命中块里最相关的几条原话及其前后各一条
- 提示词顺序：人设（不变）→ 最近对话 → 本轮回忆 → 当前消息，方便前缀缓存。
- 每轮打印嵌入、检索、生成三段耗时。

依赖：pip install openai numpy
前提：Ollama 已运行，并已 pull 了 CHAT_MODEL 和 EMBED_MODEL。

用法：
  python memory_baseline.py chat [--mode snippet|chunk]
  python memory_baseline.py import 剧本.jsonl      # 每行 {"role": "user|assistant", "content": "...", "ts": 可选秒级时间戳}
  python memory_baseline.py ask "我上次说我妹妹在哪读书？" [--mode chunk]
  python memory_baseline.py stats
"""

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from openai import OpenAI

# ---------- 配置 ----------
BASE_URL = "http://localhost:11434/v1"
CHAT_MODEL = "qwen3.5:9b"
EMBED_MODEL = "bge-m3"
DB_PATH = "memory_baseline.db"

TZ = timezone(timedelta(hours=8))  # 时间一律按北京时间显示，和训练数据一致，不随机器时区变

CHUNK_SIZE = 10          # 每块消息条数
TOP_K = 5                # chunk 模式注入的块数
SNIPPET_LINES = 4        # snippet 模式最多注入的命中消息数
MIN_SIM = 0.45           # 低于此相似度的结果不注入（按你的嵌入模型实测调整）
RECENT_MESSAGES = 12     # 每轮放进上下文的最近消息条数
TODAY = "2026-11-01"     # 答题时系统消息里的「今天是」：剧本最后一次会话（北京时间 10-31）的第二天，和训练数据的系统消息格式一致

PERSONA = (
    "你是小遥，用户的朋友。说话自然、简短，像真人聊天，不用列表和标题。"
    "如果给了你「相关回忆」，只在确实相关时自然地提起，不要每次都翻旧账。"
)

client = OpenAI(base_url=BASE_URL, api_key="ollama")


# ---------- 存储 ----------
def connect(path=DB_PATH):
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            emb BLOB,
            chunk_id INTEGER
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_msg INTEGER NOT NULL,
            last_msg INTEGER NOT NULL,
            ts_start REAL NOT NULL,
            ts_end REAL NOT NULL,
            text TEXT NOT NULL,
            emb BLOB NOT NULL
        );
        """
    )
    return db


def embed(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    return vecs


def fmt_time(ts):
    return datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d %H:%M")


def fmt_msg(role, content, ts):
    who = "用户" if role == "user" else "我"
    return f"[{fmt_time(ts)}] {who}：{content}"


def add_message(db, role, content, ts=None):
    ts = ts or time.time()
    vec = embed([content])[0]
    db.execute(
        "INSERT INTO messages (ts, role, content, emb) VALUES (?, ?, ?, ?)",
        (ts, role, content, vec.tobytes()),
    )
    db.commit()
    maybe_make_chunk(db)


def maybe_make_chunk(db):
    rows = db.execute(
        "SELECT id, ts, role, content FROM messages WHERE chunk_id IS NULL ORDER BY id"
    ).fetchall()
    while len(rows) >= CHUNK_SIZE:
        part, rows = rows[:CHUNK_SIZE], rows[CHUNK_SIZE:]
        text = "\n".join(fmt_msg(r[2], r[3], r[1]) for r in part)
        vec = embed([text])[0]
        cur = db.execute(
            "INSERT INTO chunks (first_msg, last_msg, ts_start, ts_end, text, emb) VALUES (?, ?, ?, ?, ?, ?)",
            (part[0][0], part[-1][0], part[0][1], part[-1][1], text, vec.tobytes()),
        )
        db.execute(
            "UPDATE messages SET chunk_id = ? WHERE id BETWEEN ? AND ?",
            (cur.lastrowid, part[0][0], part[-1][0]),
        )
    db.commit()


# ---------- 检索 ----------
def load_matrix(db, sql):
    rows = db.execute(sql).fetchall()
    if not rows:
        return rows, np.zeros((0, 1), dtype=np.float32)
    mat = np.stack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
    return rows, mat


def retrieve(db, query, mode="snippet", exclude_after_id=None):
    """返回 (要注入的文本列表, 计时字典)。exclude_after_id 之后的消息已在上下文里，不再检索。"""
    t0 = time.perf_counter()
    q = embed([query])[0]
    t1 = time.perf_counter()

    chunk_sql = "SELECT id, first_msg, last_msg, text, emb FROM chunks"
    if exclude_after_id is not None:
        chunk_sql += f" WHERE last_msg < {int(exclude_after_id)}"
    chunks, cmat = load_matrix(db, chunk_sql)
    results = []
    if len(chunks):
        sims = cmat @ q
        order = np.argsort(-sims)[:TOP_K]
        hits = [(chunks[i], float(sims[i])) for i in order if sims[i] >= MIN_SIM]
        if mode == "chunk":
            results = [f"（相似度 {s:.2f}）\n{c[3]}" for c, s in hits]
        else:
            results = snippets_from(db, q, [c for c, _ in hits])
    t2 = time.perf_counter()
    return results, {"embed": t1 - t0, "search": t2 - t1}


def snippets_from(db, q, chunks):
    """在命中块里挑最相关的几条原话，并带上前后各一条作为上下文。"""
    if not chunks:
        return []
    ids = []
    for c in chunks:
        ids.extend(range(c[1], c[2] + 1))
    rows, mat = _rows_by_ids(db, ids)
    sims = mat @ q
    best = [rows[i][0] for i in np.argsort(-sims)[:SNIPPET_LINES] if sims[i] >= MIN_SIM]
    keep = sorted({j for b in best for j in (b - 1, b, b + 1)})
    if not keep:
        return []
    marks = ",".join("?" * len(keep))
    lines = db.execute(
        f"SELECT id, ts, role, content FROM messages WHERE id IN ({marks}) ORDER BY id", keep
    ).fetchall()
    out, prev = [], None
    for mid, ts, role, content in lines:
        if prev is not None and mid != prev + 1:
            out.append("……")  # 不连续的片段之间加分隔
        out.append(fmt_msg(role, content, ts))
        prev = mid
    return ["\n".join(out)]


def _rows_by_ids(db, ids):
    marks = ",".join("?" * len(ids))
    rows = db.execute(
        f"SELECT id, ts, role, content, emb FROM messages WHERE id IN ({marks}) ORDER BY id", ids
    ).fetchall()
    mat = np.stack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
    return rows, mat


# ---------- 生成 ----------
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def build_prompt(recent, memories, user_text):
    msgs = [{"role": "system", "content": f"{PERSONA}\n今天是 {TODAY}。"}]
    for _, ts, role, content in recent:
        msgs.append({"role": role, "content": content})
    if memories:
        msgs.append(
            {"role": "system", "content": "相关回忆（原话，带时间）：\n" + "\n---\n".join(memories)}
        )
    msgs.append({"role": "user", "content": user_text})
    return msgs


def reply(db, user_text, mode="snippet", save=True):
    recent = db.execute(
        "SELECT id, ts, role, content FROM messages ORDER BY id DESC LIMIT ?", (RECENT_MESSAGES,)
    ).fetchall()[::-1]
    oldest_recent = recent[0][0] if recent else None
    memories, timing = retrieve(db, user_text, mode, exclude_after_id=oldest_recent)

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=build_prompt(recent, memories, user_text),
        temperature=0.7,
        # 关掉 qwen3.5 的思考。Ollama 0.40 的 /v1 接口不认 think，只认 reasoning_effort="none"
        # （实测只传 think=False 时 4B 仍会想 2000+ token）；两个都传，兼容新旧版本
        reasoning_effort="none",
        extra_body={"think": False},
    )
    answer = THINK_RE.sub("", resp.choices[0].message.content or "").strip()
    timing["generate"] = time.perf_counter() - t0

    if save:
        add_message(db, "user", user_text)
        add_message(db, "assistant", answer)
    return answer, memories, timing


# ---------- 命令行 ----------
def cmd_chat(args):
    db = connect()
    print("开始聊天，输入 /quit 退出，/mem 显示本轮注入的回忆。")
    show_mem = False
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/mem":
            show_mem = not show_mem
            print(f"（显示回忆：{'开' if show_mem else '关'}）")
            continue
        answer, memories, timing = reply(db, text, args.mode)
        if show_mem:
            print("—— 注入的回忆 ——\n" + ("\n---\n".join(memories) if memories else "（无）"))
        print(f"她：{answer}")
        print("  耗时 " + "  ".join(f"{k} {v:.2f}s" for k, v in timing.items()))


def cmd_import(args):
    db = connect()
    n = 0
    with open(args.path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            add_message(db, item["role"], item["content"], item.get("ts"))
            n += 1
    print(f"已导入 {n} 条消息")


def cmd_ask(args):
    db = connect()
    answer, memories, timing = reply(db, args.question, args.mode, save=False)
    print("—— 注入的回忆 ——\n" + ("\n---\n".join(memories) if memories else "（无）"))
    print(f"\n回答：{answer}")
    print("耗时 " + "  ".join(f"{k} {v:.2f}s" for k, v in timing.items()))


def cmd_stats(_args):
    db = connect()
    m = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    c = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"消息 {m} 条，块 {c} 个，数据库 {DB_PATH}")


def main():
    p = argparse.ArgumentParser(description="原文检索记忆基线")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("chat")
    s.add_argument("--mode", choices=["snippet", "chunk"], default="snippet")
    s.set_defaults(func=cmd_chat)
    s = sub.add_parser("import")
    s.add_argument("path")
    s.set_defaults(func=cmd_import)
    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--mode", choices=["snippet", "chunk"], default="snippet")
    s.set_defaults(func=cmd_ask)
    s = sub.add_parser("stats")
    s.set_defaults(func=cmd_stats)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
