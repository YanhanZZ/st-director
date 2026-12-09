"""工具路由评估：这一轮该把哪些工具发给模型。

分两层报，因为可靠性完全不同：

- **路由层**（给定意图标签）：纯规则，确定性，CI 能守住。验证的是「分流规则本身对不对」。
- **端到端**（给一句用户文本，先过意图规则层再路由）：金标准按**人判断的正确意图**写，
  所以它同时考两件事——意图规则层判得对不对，以及判错之后工具会不会跟着错。

端到端里最要紧的指标是 **companion_over_exposure**：用户其实在倾诉 / 求安慰，
工具却被全开了。这是 `tools.py` 文档里说的那个风险——模型可能去查天气、算日程，
然后回一句「今天天气不错哦」，把用户的情绪整个带跑偏。

`needs_model` 的用例单独计数、不算失败：线上这些会交给模型兜底，评估里不调模型。
真正危险的是**规则层确信但判错**（`needs_model=False`）——线上也不会有人纠正它。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..intent import classify_by_rule, needs_model
from ..tools import ALWAYS_MARKER, apply_route, route_tools

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_tools.json"

COMPANION_INTENTS = ("倾诉", "闲聊", "求安慰")
TOOL_INTENTS = ("提问", "命令")


def build_tool(name: str, *, always: bool = False, marker_as_string: bool = False) -> dict:
    """按 ST 的 OpenAI 格式造一个工具定义。"""
    parameters: dict = {"type": "object", "properties": {}}
    if always:
        parameters[ALWAYS_MARKER] = "true" if marker_as_string else True
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def catalog(payload: dict) -> list[dict]:
    return [
        build_tool(
            item["name"],
            always=bool(item.get("always")),
            marker_as_string=bool(item.get("marker_as_string")),
        )
        for item in payload.get("tools") or []
    ]


def _is_always(tool: dict) -> bool:
    from ..tools import _is_always as impl

    return impl(tool)


def expected_for(intent: str | None, tools: list[dict]) -> tuple[list[str], list[str]]:
    """按「正确的意图」推出应该保留 / 丢弃哪些工具——评估的判分基准。"""
    names = [t["function"]["name"] for t in tools]
    always = [t["function"]["name"] for t in tools if _is_always(t)]
    if intent in TOOL_INTENTS or intent is None:
        return names, []
    return always, [n for n in names if n not in always]


def _body_ok(tools: list[dict], route) -> bool:
    """apply_route 的行为是否正确：全过滤时不能留 tool_choice；没过滤时不能动 body。"""
    body = {"model": "m", "messages": [], "tools": tools, "tool_choice": "auto"}
    after = apply_route(body, route)
    if not route.filtered:
        return after == body
    if route.kept:
        return after.get("tools") == route.kept and "tool_choice" in after
    return "tools" not in after and "tool_choice" not in after


def run(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    tools = catalog(payload)

    route_cases = route_exact = 0
    route_failures: list[dict] = []

    e2e_cases = e2e_evaluated = e2e_deferred = e2e_exact = 0
    missed_tools = over_exposed_tools = 0
    companion_cases = companion_over_exposed_cases = companion_over_exposed_tools = 0
    body_failures: list[dict] = []
    e2e_failures: list[dict] = []
    dangerous: list[dict] = []

    for case in payload.get("cases") or []:
        case_id = case.get("id")
        case_tools = tools
        if case.get("tools") == "none":
            case_tools = []
        elif case.get("tools_override") == "none_always":
            # 目录里只有非 always 工具：陪伴类意图下应该被全部过滤掉
            case_tools = [t for t in tools if not _is_always(t)]

        if "intent" in case:  # 路由层：意图是给定的
            route_cases += 1
            intent = case["intent"]
            route = route_tools(case_tools, intent)
            want_kept, want_dropped = expected_for(intent, case_tools)
            got_kept = [t["function"]["name"] for t in route.kept]
            got_dropped = list(route.dropped)
            ok = sorted(got_kept) == sorted(want_kept) and sorted(got_dropped) == sorted(want_dropped)
            if not _body_ok(case_tools, route):
                body_failures.append({"id": case_id, "reason": route.reason})
                ok = False
            if ok:
                route_exact += 1
            else:
                route_failures.append(
                    {
                        "id": case_id,
                        "intent": intent,
                        "want": {"kept": want_kept, "dropped": want_dropped},
                        "got": {"kept": got_kept, "dropped": got_dropped},
                        "reason": route.reason,
                    }
                )
            continue

        # 端到端：先过意图规则层
        e2e_cases += 1
        text = case.get("user") or ""
        want_intent = case.get("expect_intent")
        rule_label, rule_reason = classify_by_rule(text)
        if needs_model(text):
            e2e_deferred += 1
            continue

        e2e_evaluated += 1
        route = route_tools(case_tools, rule_label)
        want_kept, want_dropped = expected_for(want_intent, case_tools)
        got_kept = [t["function"]["name"] for t in route.kept]
        got_dropped = list(route.dropped)

        missed = [n for n in want_kept if n not in got_kept]
        over = [n for n in want_dropped if n in got_kept]
        missed_tools += len(missed)
        over_exposed_tools += len(over)

        if want_intent in COMPANION_INTENTS:
            companion_cases += 1
            leaked = [n for n in got_kept if n in want_dropped]
            if leaked:
                companion_over_exposed_cases += 1
                companion_over_exposed_tools += len(leaked)
                dangerous.append(
                    {
                        "id": case_id,
                        "user": text,
                        "want_intent": want_intent,
                        "rule_intent": rule_label,
                        "rule_reason": rule_reason,
                        "leaked": leaked,
                    }
                )

        body_ok = _body_ok(case_tools, route)
        if not body_ok:
            body_failures.append({"id": case_id, "reason": route.reason})
        if not missed and not over and body_ok:
            e2e_exact += 1
        else:
            e2e_failures.append(
                {
                    "id": case_id,
                    "user": text,
                    "want_intent": want_intent,
                    "rule_intent": rule_label,
                    "rule_reason": rule_reason,
                    "missed": missed,
                    "over_exposed": over,
                }
            )

    return {
        "tools": len(tools),
        "route_cases": route_cases,
        "route_exact": route_exact,
        "route_failures": route_failures,
        "e2e_cases": e2e_cases,
        "e2e_evaluated": e2e_evaluated,
        "e2e_deferred": e2e_deferred,
        "e2e_exact": e2e_exact,
        "missed_tools": missed_tools,
        "over_exposed_tools": over_exposed_tools,
        "companion_cases": companion_cases,
        "companion_over_exposed_cases": companion_over_exposed_cases,
        "companion_over_exposed_tools": companion_over_exposed_tools,
        "body_failures": body_failures,
        "e2e_failures": e2e_failures,
        "dangerous": dangerous,
    }


def render(report: dict) -> str:
    def pct(a: int, b: int) -> str:
        return f"{a}/{b} = {a / b:.2f}" if b else "-"

    lines = [
        "== 工具路由 ==",
        f"工具目录 {report['tools']} 个",
        f"路由层（给定意图）   {pct(report['route_exact'], report['route_cases'])}",
        f"端到端（规则层意图） {pct(report['e2e_exact'], report['e2e_evaluated'])}"
        f"（另有 {report['e2e_deferred']} 条 needs_model，线上交给模型兜底，不计入）",
        f"  该开没开 {report['missed_tools']} 个工具 · 不该开却开了 {report['over_exposed_tools']} 个",
        f"  陪伴类意图下工具泄漏 {report['companion_over_exposed_cases']}/{report['companion_cases']} 个用例，"
        f"共 {report['companion_over_exposed_tools']} 个工具",
        f"  apply_route 行为错误 {len(report['body_failures'])} 个",
    ]
    if report["dangerous"]:
        lines.append("")
        lines.append("陪伴场景里工具被全开（规则层确信但判错，线上不会有人纠正）：")
        for item in report["dangerous"]:
            lines.append(
                f"  {item['id']} 「{item['user']}」应为{item['want_intent']}，规则判成{item['rule_intent']}"
                f"（{item['rule_reason']}）→ 泄漏 {', '.join(item['leaked'])}"
            )
    if report["route_failures"]:
        lines.append("")
        lines.append("路由层失败：")
        for item in report["route_failures"]:
            lines.append(
                f"  {item['id']} 意图={item['intent']} 期望保留 {item['want']['kept']} 实际 {item['got']['kept']}"
            )
    if report["e2e_failures"]:
        lines.append("")
        lines.append("端到端失败：")
        for item in report["e2e_failures"]:
            lines.append(
                f"  {item['id']} 「{item['user']}」应为{item['want_intent']}，规则判成{item['rule_intent']}"
                f" 漏开 {item['missed']} 多开 {item['over_exposed']}"
            )
    return "\n".join(lines)


def flatten(report: dict) -> dict:
    keys = (
        "tools",
        "route_cases",
        "route_exact",
        "e2e_cases",
        "e2e_evaluated",
        "e2e_deferred",
        "e2e_exact",
        "missed_tools",
        "over_exposed_tools",
        "companion_cases",
        "companion_over_exposed_cases",
        "companion_over_exposed_tools",
    )
    out = {f"tools.{key}": report[key] for key in keys}
    out["tools.body_failures"] = len(report["body_failures"])
    return out
