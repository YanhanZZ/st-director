"""长对话滚动上下文压缩（纯确定性、零额外模型调用、零延迟）。

背景：本机 Ollama 默认 `CONTEXT=4096`，聊 12~15 轮后整段历史逼近上下文上限，
容易引发模型遗忘早先剧情、风格退化或截断。SillyTavern 的默认做法是直接把早期
消息整条裁掉；本模块在历史对话超过阈值时，把较早的轮次压缩成一条紧凑的
「【前情提要】」system 消息，保留：
  1. 开头全部 system 消息（角色卡、世界书、示范对话）
  2. 最近 `keep_recent_turns` 轮完整对话（绝不拆开 tool_calls 与对应的 tool 回复）
  3. 末尾已注入的 system 消息（如有）

默认关闭（`CONTEXT_MAX_HISTORY_CHARS=0`），按需开启。
"""

from __future__ import annotations

import re

from .memory.extract import content_to_text

_WS_RE = re.compile(r"\s+")
_STAR_ACTION_RE = re.compile(r"\*[^*\n]{2,160}\*")
_PAREN_ACTION_RE = re.compile(r"(?:（[^（）\n]{4,100}）|\([^()\n]{4,100}\))")
SUMMARY_HEADER = "【前情提要】以下是本场较早对话的压缩摘要，用于保持剧情连贯，不要逐条复述："


def strip_stage_actions(text: str) -> str:
    """剥离角色扮演回复里的 `*动作描写*` / `（舞台说明）`，仅保留实际台词与剧情事实。

    若剥离后剩余内容不足 4 字（说明整句本身就是纯动作描写），回退保留原文，避免丢失整轮信息。
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = _STAR_ACTION_RE.sub(" ", raw)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    if len(cleaned) >= 4:
        without_paren = _WS_RE.sub(" ", _PAREN_ACTION_RE.sub(" ", cleaned)).strip()
        if len(without_paren) >= 4:
            cleaned = without_paren
        return cleaned
    return _WS_RE.sub(" ", raw)


def _compact_snippet(text: str, limit: int = 44) -> str:
    cleaned = _WS_RE.sub(" ", str(text or "")).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)].rstrip() + "…"


def _is_near_duplicate(a: str, b: str) -> bool:
    if not a or not b:
        return False
    na = re.sub(r"[\s，。！？、,.!?;:*\"'“”‘’]+", "", a).lower()
    nb = re.sub(r"[\s，。！？、,.!?;:*\"'“”‘’]+", "", b).lower()
    if not na or not nb:
        return False
    if na == nb:
        return True
    if len(na) >= 16 and len(nb) >= 16 and (na[:16] == nb[:16]):
        return True
    return False


def compress_history(
    messages: list,
    *,
    max_history_chars: int = 0,
    keep_recent_turns: int = 6,
    summary_max_chars: int = 500,
) -> tuple[list, dict | None]:
    """当对话历史正文字符超过 `max_history_chars` 时，把较早轮次压成一条「前情提要」。

    不原地修改入参；未触发压缩时返回 `(messages, None)`。
    """
    if max_history_chars <= 0 or not isinstance(messages, list) or not messages:
        return messages, None

    # 1. 分离头部 system（角色卡/世界书/示例）和尾部 system（若已存在）
    prefix_end = 0
    while prefix_end < len(messages):
        msg = messages[prefix_end]
        if isinstance(msg, dict) and msg.get("role") == "system":
            prefix_end += 1
        else:
            break

    suffix_start = len(messages)
    while suffix_start > prefix_end:
        msg = messages[suffix_start - 1]
        if isinstance(msg, dict) and msg.get("role") == "system":
            suffix_start -= 1
        else:
            break

    prefix = messages[:prefix_end]
    convo = messages[prefix_end:suffix_start]
    suffix = messages[suffix_start:]

    if not convo:
        return messages, None

    def _msg_chars(msg) -> int:
        if not isinstance(msg, dict):
            return 0
        return len(content_to_text(msg.get("content")))

    convo_chars = sum(_msg_chars(m) for m in convo)
    if convo_chars <= max_history_chars:
        return messages, None

    # 2. 找到保留最近 keep_recent_turns 轮（按 user 消息计数）的切分点
    keep_turns = max(1, int(keep_recent_turns or 1))
    user_indices = [
        idx for idx, msg in enumerate(convo) if isinstance(msg, dict) and msg.get("role") == "user"
    ]
    if len(user_indices) <= keep_turns:
        return messages, None

    split_idx = user_indices[-keep_turns]
    # 若切分点刚好落在 tool 响应上，前移以保证不拆开 tool_calls / tool 对
    while split_idx > 0 and isinstance(convo[split_idx], dict) and convo[split_idx].get("role") == "tool":
        split_idx -= 1
    if split_idx <= 0:
        return messages, None

    older = convo[:split_idx]
    recent = convo[split_idx:]

    # 3. 从 older 提取紧凑条目（助手侧剥离 *动作描写* 仅留台词，并去重相邻重复回复，防止套路动作被钉死在摘要里）
    bullets: list[str] = []
    last_asst = ""
    actions_stripped = 0
    for msg in older:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = content_to_text(msg.get("content")).strip()
        if not text:
            continue
        if role == "assistant":
            dialogue = strip_stage_actions(text)
            if dialogue != _WS_RE.sub(" ", text):
                actions_stripped += 1
            if _is_near_duplicate(dialogue, last_asst) or _is_near_duplicate(text, last_asst):
                continue
            last_asst = dialogue
            bullets.append(f"- 角色：{_compact_snippet(dialogue, 44)}")
        else:
            bullets.append(f"- 对方：{_compact_snippet(text, 44)}")

    if not bullets:
        return messages, None

    # 在预算内优先保留较近的早期条目（按时间顺序输出）
    budget = max(80, int(summary_max_chars or 500))
    header = SUMMARY_HEADER
    selected_rev: list[str] = []
    used = len(header)
    for line in reversed(bullets):
        cost = len(line) + 1
        if used + cost > budget:
            break
        selected_rev.append(line)
        used += cost
    selected = list(reversed(selected_rev))
    if not selected:
        selected = [bullets[-1][: max(20, budget - len(header) - 1)]]

    summary_text = header + "\n" + "\n".join(selected)
    summary_msg = {"role": "system", "content": summary_text}
    new_messages = [*prefix, summary_msg, *recent, *suffix]
    new_convo_chars = len(summary_text) + sum(_msg_chars(m) for m in recent)

    meta = {
        "compressed_messages": len(older),
        "kept_messages": len(recent),
        "original_chars": convo_chars,
        "new_chars": new_convo_chars,
        "saved_chars": max(0, convo_chars - new_convo_chars),
        "summary_chars": len(summary_text),
        **({"actions_stripped": actions_stripped} if actions_stripped else {}),
    }
    return new_messages, meta
