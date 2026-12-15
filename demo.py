"""用内存数据库和本地 Ollama 比较三种上下文。只加载随仓库提供的虚构示例。"""
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

from baseline import memory_baseline as mb

EXAMPLES = Path(__file__).resolve().parent / "examples"


def rows(name):
    lines = (EXAMPLES / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main():
    conversation = rows("sessions.jsonl")
    probe = rows("probes.jsonl")[0]
    recent = conversation[-mb.RECENT_MESSAGES:]
    assert all("星桥" not in m["content"] and "夜航" not in m["content"] for m in recent)
    print(f"虚构会话共 {len(conversation)} 条，最近 {len(recent)} 条不含望远镜的新旧名字。")
    print("问题", probe["question"])
    with closing(mb.connect(":memory:")) as db, patch.object(mb, "CHAT_MODEL", "qwen3.5:4b"):
        for row in conversation:
            mb.add_message(db, row["role"], row["content"], row["ts"])
        for label, mode, minimum in [
            ("仅近期消息", "snippet", 1.1),
            ("整块检索", "chunk", mb.MIN_SIM),
            ("原话片段检索", "snippet", mb.MIN_SIM),
        ]:
            with patch.object(mb, "MIN_SIM", minimum):
                answer, memories, _ = mb.reply(db, probe["question"], mode, save=False)
            print(f"\n{label} · 注入 {sum(map(len, memories))} 个字符")
            print("\n".join(memories) or "（未注入历史片段）")
            print("回答", answer)
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == len(conversation)
    print("\n参考答案", probe["gold"])


if __name__ == "__main__":
    main()
