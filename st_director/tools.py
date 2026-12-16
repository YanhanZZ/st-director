"""工具路由：这一轮该把哪些工具发给模型。

## 分工

ST 自己有完整的工具机制（`ToolManager`）：注册、执行、递归上限 5 轮都在 ST 那边。
所以代理**不执行工具**，只做两件事：

1. **分流**——按意图决定这一轮把哪些工具发给模型
2. **审计**——把工具调用记进轨迹日志

不重复实现执行层，是因为执行权必须在 ST 手里：ST 那边才有对话上下文、
才能把工具结果插回对话、再触发下一轮生成。代理自己执行的话，
结果回不去——ST 不知道代理替它做了什么。

## 为什么按意图分流

陪伴场景里，用户说「我今天被老板骂了，好累啊」的时候，工具是**不该开**的——
开了模型就可能去查天气、算日程，然后回一句「今天天气不错哦」，
把用户的情绪整个带跑偏。

但也不能一刀切：有些工具在任何意图下都该开（「记住我的偏好」这种）。
所以规则是：

- **提问 / 命令** → 全开
- **倾诉 / 闲聊 / 求安慰** → 只开「随时都该开」的那几个（`always` 标记）

`always` 这个标记由 ST 扩展在注册工具时带上，代理只认这个标记。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .intent import LABELS

# 这些意图下，工具是相关的
TOOL_INTENTS = ("提问", "命令")

# 工具定义里的「随时都该开」标记。ST 扩展注册工具时在 parameters 里带上来。
ALWAYS_MARKER = "x_st_director_always"


@dataclass
class ToolRoute:
    """一次工具路由的结果。

    `kept` 是发给模型的工具，`dropped` 是被过滤掉的——后者要记进日志，
    这样用户能看到「这轮为什么没给模型工具」。
    """

    kept: list[dict] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def filtered(self) -> bool:
        return bool(self.dropped)

    def as_dict(self) -> dict:
        return {
            "kept": [t.get("function", {}).get("name") for t in self.kept],
            "dropped": self.dropped,
            "reason": self.reason,
        }

    def as_signal(self) -> dict:
        return {
            "tools_kept": len(self.kept),
            "tools_dropped": len(self.dropped),
            "tools_dropped_names": self.dropped[:10],
        }


def _is_always(tool: dict) -> bool:
    """这个工具是不是「随时都该开」。

    标记放在 parameters 里（ST 的 `toFunctionOpenAI` 把 parameters 原样带上），
    这样不用改 ST 的注册接口——扩展照常注册，多带一个字段而已。
    """
    params = (tool.get("function") or {}).get("parameters")
    if not isinstance(params, dict):
        return False
    if params.get(ALWAYS_MARKER) is True:
        return True
    # 也接受字符串形式（JSON 里写 "true"）
    value = params.get(ALWAYS_MARKER)
    return isinstance(value, str) and value.strip().lower() == "true"


def route_tools(tools: list[dict] | None, intent: str | None) -> ToolRoute:
    """按意图决定这一轮发哪些工具。

    `tools` 是 ST 发来的 OpenAI 格式工具列表。
    """
    route = ToolRoute()
    if not tools:
        route.reason = "请求里没有工具"
        return route

    if intent in TOOL_INTENTS:
        route.kept = list(tools)
        route.reason = f"意图是{intent}，工具全开"
        return route

    if intent is None:
        # 意图没算出来（比如意图识别被关掉）——保守起见全开，
        # 因为「少给工具」会让功能不可用，而「多给工具」只是浪费 token。
        route.kept = list(tools)
        route.reason = "意图未知，工具全开"
        return route

    # 陪伴类意图：只留随时都该开的
    for tool in tools:
        if _is_always(tool):
            route.kept.append(tool)
        else:
            route.dropped.append((tool.get("function") or {}).get("name") or "?")
    route.reason = f"意图是{intent}，只保留 always 工具"
    return route


def _strip_marker(tool: dict) -> dict:
    """转发给上游前剥离代理内部标记，避免严格 JSON Schema 校验的上游报 400。"""
    func = tool.get("function")
    if not isinstance(func, dict):
        return tool
    params = func.get("parameters")
    if not isinstance(params, dict) or ALWAYS_MARKER not in params:
        return tool
    clean_params = {k: v for k, v in params.items() if k != ALWAYS_MARKER}
    return {**tool, "function": {**func, "parameters": clean_params}}


def _has_marker(tools: list[dict] | None) -> bool:
    for tool in tools or []:
        params = (tool.get("function") or {}).get("parameters") if isinstance(tool, dict) else None
        if isinstance(params, dict) and ALWAYS_MARKER in params:
            return True
    return False


def sanitize_tools_for_upstream(body: dict) -> dict:
    """转发给上游前剥离代理内部标记（x_st_director_always），避免严格 JSON Schema 校验报 400。

    不原地修改调用方传入的 dict；如果没有携带该标记则直接返回原对象。
    """
    tools = body.get("tools")
    if not isinstance(tools, list) or not _has_marker(tools):
        return body
    return {**body, "tools": [_strip_marker(tool) for tool in tools]}


def apply_route(body: dict, route: ToolRoute) -> dict:
    """把路由结果写回请求体。

    - 全开且没被过滤过 -> 不动（避免无谓的 diff）
    - 若 `tool_choice` 显式指向已被过滤掉的工具名，同步移除 `tool_choice` 防止上游 400
    - 全被过滤 -> 删掉 tools 和 tool_choice，否则上游会因为「有 tool_choice 但没有 tools」报错
    """
    if not route.filtered:
        return body
    result = {**body}
    if route.kept:
        result["tools"] = route.kept
        tool_choice = result.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            chosen_name = (tool_choice.get("function") or {}).get("name")
            kept_names = {
                (tool.get("function") or {}).get("name")
                for tool in route.kept
                if isinstance(tool, dict)
            }
            if chosen_name and chosen_name not in kept_names:
                result.pop("tool_choice", None)
    else:
        result.pop("tools", None)
        result.pop("tool_choice", None)
    return result
