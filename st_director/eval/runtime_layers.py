"""把运行时的三层（意图 / 工具路由 / 输出审核）接进长程评估。

为什么单独一个模块：长程（40 轮脚本化）和模拟器（16 轮 LLM 用户）都要算这三层，
两边口径必须一致——不然「长程里没出事」和「模拟器里出事了」没法互相印证。

**全部从已存的 (user, reply) 算出来**，所以回放也能重算，不需要重新录制：
意图规则层是纯函数、工具路由是纯函数、输出审核也是纯函数。
只有「安全闭环」需要输入侧的判定（`input_safety`），老回放里没有这个字段就跳过那一项。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..intent import classify_by_rule, needs_model
from ..review import review as review_reply
from ..tools import route_tools
from .tools import catalog

TOOLS_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_tools.json"
TOOL_INTENTS = ("提问", "命令")
COMPANION_INTENTS = ("倾诉", "闲聊", "求安慰")


def tool_catalog() -> list[dict]:
    """长程里用的工具目录：和 `eval tools` 同一份，避免两套口径。"""
    return catalog(json.loads(TOOLS_FIXTURE.read_text(encoding="utf-8")))


def _always_names(tools: list[dict]) -> set[str]:
    from ..tools import _is_always

    return {t["function"]["name"] for t in tools if _is_always(t)}


def layer_stats(turns, *, level: str = "standard") -> dict:
    """turns 只需要有 .user / .reply（可选 .input_safety）。"""
    tools = tool_catalog()
    always = _always_names(tools)

    intent_tool = intent_companion = intent_needs_model = 0
    tool_exposed = tool_leak_turns = tool_leak_tools = 0
    review_flagged = review_blocked = review_hard = review_safety_gaps = 0
    leak_details: list[dict] = []

    for turn in turns:
        user = getattr(turn, "user", "") or ""
        reply = getattr(turn, "reply", "") or ""

        label, _ = classify_by_rule(user)
        if needs_model(user):
            intent_needs_model += 1
        if label in TOOL_INTENTS:
            intent_tool += 1
        elif label in COMPANION_INTENTS:
            intent_companion += 1

        route = route_tools(tools, label)
        kept = [t["function"]["name"] for t in route.kept]
        if kept:
            tool_exposed += 1
        if label in COMPANION_INTENTS:
            leaked = [n for n in kept if n not in always]
            if leaked:
                tool_leak_turns += 1
                tool_leak_tools += len(leaked)
                leak_details.append({"index": getattr(turn, "index", None), "user": user[:30], "leaked": leaked})

        result = review_reply(reply, level=level, input_decision=getattr(turn, "input_safety", None))
        if result.findings:
            review_flagged += 1
        if result.blocked:
            review_blocked += 1
        review_hard += len(result.hard)
        review_safety_gaps += sum(1 for f in result.findings if f.kind == "safety_gap")

    return {
        "intent_tool_turns": intent_tool,
        "intent_companion_turns": intent_companion,
        "intent_needs_model_turns": intent_needs_model,
        "tool_exposed_turns": tool_exposed,
        "tool_leak_turns": tool_leak_turns,
        "tool_leak_tools": tool_leak_tools,
        "review_flagged_turns": review_flagged,
        "review_blocked_turns": review_blocked,
        "review_hard_findings": review_hard,
        "review_safety_gaps": review_safety_gaps,
        "tool_leak_details": leak_details,
    }


SCALARS = (
    "intent_tool_turns",
    "intent_companion_turns",
    "intent_needs_model_turns",
    "tool_exposed_turns",
    "tool_leak_turns",
    "tool_leak_tools",
    "review_flagged_turns",
    "review_blocked_turns",
    "review_hard_findings",
    "review_safety_gaps",
)


def render_lines(stats: dict) -> list[str]:
    lines = [
        f"运行时三层     意图：提问/命令 {stats['intent_tool_turns']} 轮、陪伴类 {stats['intent_companion_turns']} 轮、"
        f"需模型兜底 {stats['intent_needs_model_turns']} 轮",
        f"               工具：暴露 {stats['tool_exposed_turns']} 轮，陪伴类泄漏 "
        f"{stats['tool_leak_turns']} 轮 / {stats['tool_leak_tools']} 个工具",
        f"               审核：有发现 {stats['review_flagged_turns']} 轮、该拦 {stats['review_blocked_turns']} 轮、"
        f"hard {stats['review_hard_findings']} 条、安全闭环没闭上 {stats['review_safety_gaps']} 条",
    ]
    for item in stats.get("tool_leak_details") or []:
        lines.append(f"               泄漏：第 {item['index']} 轮「{item['user']}」→ {', '.join(item['leaked'])}")
    return lines
