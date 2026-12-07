"""从真实轨迹日志导出评估候选用例。

真实对话要进评估集，必须有人给金标准——否则就是拿抽取器给自己打分。
所以这里只负责**导出候选 + 自动标出可疑点**，金标准留空给人填。

自动标的 flag（都是确定性检查，不需要模型）：
- persona_break：回复里出现 chatbot / AI / 语言模型这类词
- reply_duplicate：和上一轮的回复一字不差
- language_mismatch：用户用中文，回复几乎没有中文
"""

from __future__ import annotations

import json
from pathlib import Path

from ..memory.runner import iter_records, parse_ts

CJK = range(0x4E00, 0xA000)
PERSONA_BREAK_WORDS = ("chatbot", "as an ai", "language model", "i'm an ai", "我是ai", "作为ai", "语言模型")


def _cjk_ratio(text: str) -> float:
    compact = "".join(str(text or "").split())
    if not compact:
        return 0.0
    return sum(1 for ch in compact if ord(ch) in CJK) / len(compact)


def _similarity(a: str, b: str) -> float:
    """归一化后的字符二元组 Jaccard。用来抓「内容一样、只有空白或标点不同」的重复。"""
    def grams(text: str) -> set[str]:
        compact = "".join(ch for ch in str(text or "") if not ch.isspace() and ch not in "，。！？、,.!?")
        return {compact[i : i + 2] for i in range(len(compact) - 1)} if len(compact) >= 2 else set()

    x, y = grams(a), grams(b)
    if not x or not y:
        return 0.0
    return len(x & y) / len(x | y)


def detect_flags(user: str, reply: str, previous_reply: str | None = None) -> list[str]:
    flags: list[str] = []
    lowered = reply.lower()
    if any(word in lowered for word in PERSONA_BREAK_WORDS):
        flags.append("persona_break")
    # 精确相等不够：实测两条回复内容相同、只差几个空白字符，精确比对会漏掉
    if previous_reply is not None and reply.strip() and _similarity(reply, previous_reply) >= 0.9:
        flags.append("reply_near_duplicate")
    if _cjk_ratio(user) > 0.2 and _cjk_ratio(reply) < 0.05:
        flags.append("language_mismatch")
    return flags


def import_cases(
    log_dir: Path | str,
    *,
    since: str = "",
    clients: tuple[str, ...] = ("node-fetch",),
    limit: int = 0,
) -> list[dict]:
    """把轨迹日志里的成功轮次转成评估候选。金标准字段留空。"""
    since_dt = parse_ts(since) if since else None
    cases: list[dict] = []
    previous_reply: str | None = None
    for record in iter_records(Path(log_dir)):
        if clients and (record.get("client") or {}).get("ua") not in clients:
            continue
        if since_dt is not None:
            ts = parse_ts(record.get("ts_start", ""))
            if ts is None or ts < since_dt:
                continue
        status = (record.get("upstream") or {}).get("status")
        if status != 200 or record.get("error"):
            continue
        if (record.get("signals") or {}).get("safety"):
            continue  # 安全事件不该进抽取评估

        messages = record.get("request", {}).get("messages") or []
        users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        user = users[-1].get("content") if users else ""
        if not isinstance(user, str):
            user = json.dumps(user, ensure_ascii=False)
        reply = (record.get("response") or {}).get("content") or ""
        if not user.strip() or not reply.strip():
            continue

        cases.append(
            {
                "id": f"real_{record['turn_id'][:8]}",
                "source": "real",
                "turn_id": record["turn_id"],
                "ts": record["ts_start"],
                "category": "real",
                "user": user,
                "assistant": reply,
                "facts": [],
                "loops": [],
                "forbidden": [],
                "forbidden_loops": [],
                "safety": None,
                "flags": detect_flags(user, reply, previous_reply),
                "note": "",
            }
        )
        previous_reply = reply
        if limit and len(cases) >= limit:
            break
    return cases


def write_draft(cases: list[dict], path: Path | str) -> None:
    payload = {
        "version": 1,
        "note": "真实对话导出的评估候选。facts / loops / forbidden 是**金标准**，必须人工填写并复核；flags 是自动标的可疑点。",
        "cases": cases,
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
