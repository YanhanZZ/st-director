"""长对话上下文压缩与 KV-Cache 前缀稳定化（纯确定性、零额外模型调用、零延迟）。

背景：
1. **前缀抖动击穿 KV-Cache**：SillyTavern 的关键词触发 World Info（世界书）常插在
   `messages[1]`（角色卡之前），导致每次触发切换都在 Prompt 最前端变动，整段角色卡与
   聊天历史无法复用本地 Ollama / vLLM 的 KV-Cache。`stabilize_prefix` 通过跨轮差异追踪，
   自动识别跨轮变化的易变 system 块并移至尾部，保持静态角色卡前缀逐字节不变。
2. **滑窗压缩每轮失效**：当长对话超过 `CONTEXT_MAX_HISTORY_CHARS` 时，若每轮都重算
   `【前情提要】` 并把最近对话左移，同样会每轮击穿 KV-Cache。传入 `session_key` 时，
   `compress_history` 启用 **Epoch 分段冻结压缩**：触顶压缩一次后冻结该段摘要与切分锚点，
   在后续多轮总字数未再次超限时逐字节复用同一份 `【前情提要】`，仅在尾部追加新轮次。

压缩默认关闭（`CONTEXT_MAX_HISTORY_CHARS=0`），按需开启；前缀稳定化默认开启。
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from .memory.extract import content_to_text

_WS_RE = re.compile(r"\s+")
_STAR_ACTION_RE = re.compile(r"\*[^*\n]{2,160}\*")
_PAREN_ACTION_RE = re.compile(r"(?:（[^（）\n]{4,100}）|\([^()\n]{4,100}\))")
SUMMARY_HEADER = "【前情提要】以下是本场较早对话的压缩摘要，用于保持剧情连贯，不要逐条复述："

_MAX_CACHE_SESSIONS = 64
_PROMOTE_STABLE_STREAK = 3
DEFAULT_MAX_RELOCATE_CHARS = 800
DEFAULT_MULTISLOT_THRESHOLD = 2
_CACHE_LOCK = threading.Lock()


@dataclass
class _PrefixSessionState:
    prev_hashes: list[str] = field(default_factory=list)
    stable_hashes: set[str] = field(default_factory=set)
    volatile_hashes: set[str] = field(default_factory=set)
    streaks: dict[str, int] = field(default_factory=dict)


@dataclass
class _CompactionEpoch:
    split_idx: int
    older_hash: str
    summary_text: str
    summary_budget: int
    actions_stripped: int


_PREFIX_CACHE: OrderedDict[str, _PrefixSessionState] = OrderedDict()
_COMPACTION_CACHE: OrderedDict[str, _CompactionEpoch] = OrderedDict()


def clear_context_caches() -> None:
    """清空前缀稳定化与分段压缩缓存（供测试隔离使用）。"""
    with _CACHE_LOCK:
        _PREFIX_CACHE.clear()
        _COMPACTION_CACHE.clear()


def _lru_put(cache: OrderedDict, key: str, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_SESSIONS:
        cache.popitem(last=False)


def _msg_digest(msg) -> str:
    if isinstance(msg, dict):
        role = str(msg.get("role") or "")
        content = msg.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, sort_keys=True)
        raw = f"{role}\0{text}"
    else:
        raw = repr(msg)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _messages_digest(msgs: list) -> str:
    h = hashlib.sha1()
    for msg in msgs:
        h.update(_msg_digest(msg).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:20]


def context_session_key(messages: list | None, *, scope: str = "") -> str:
    """为同一角色/会话生成稳定的缓存键（只依赖 scope 与首条非注入 system 消息）。"""
    first_sys = ""
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "system":
            break
        text = content_to_text(msg.get("content")).strip()
        if text:
            first_sys = _msg_digest(msg)
            break
    ns = " ".join(str(scope or "default").split()) or "default"
    return f"{ns}:{first_sys}" if first_sys else ns


def stabilize_prefix(
    messages: list,
    *,
    session_key: str,
    inject_position: str = "tail_system",
    max_relocate_chars: int = DEFAULT_MAX_RELOCATE_CHARS,
    multislot_threshold: int = DEFAULT_MULTISLOT_THRESHOLD,
) -> tuple[list, dict | None]:
    """跨轮追踪头部 system 消息稳定性，将抖动块（如 SillyTavern 动态世界书）移至尾部以保护 KV-Cache。

    - 不原地修改入参；未发生重排时返回 `(messages, None)`。
    - `inject_position == "merge_first_system"` 时自动跳过，避免破坏只认首位 system 的上游模板。
    - 仅根据跨轮真实观察判定易变块，不硬编码特定客户端文案；角色卡被永久修改连续 3 轮后自动重新晋升为稳定前缀。
    - **多 Slot 感知自适应门控**：当本轮待尾移块超过 `max_relocate_chars`（默认 800 字，设 0 表示不限制）
      且累计观测到的易变变体不超过 `multislot_threshold`（默认 2 种）时，保留原位以利用 Ollama 并行
      KV-Cache Slot 分别缓存，避免每轮在尾部重算超大世界书；一旦变体数超过槽位数（确认击穿多 Slot）
      或易变块较小，则立即尾移保护长对话前缀。
    """
    if (
        not session_key
        or inject_position == "merge_first_system"
        or not isinstance(messages, list)
        or len(messages) < 3
    ):
        return messages, None

    prefix_end = 0
    while prefix_end < len(messages):
        msg = messages[prefix_end]
        if isinstance(msg, dict) and msg.get("role") == "system":
            prefix_end += 1
        else:
            break

    if prefix_end < 2 or prefix_end >= len(messages):
        return messages, None

    prefix = messages[:prefix_end]
    rest = messages[prefix_end:]
    cur_hashes = [_msg_digest(m) for m in prefix]
    cur_set = set(cur_hashes)

    with _CACHE_LOCK:
        state = _PREFIX_CACHE.get(session_key)
        if state is None:
            state = _PrefixSessionState(
                prev_hashes=list(cur_hashes),
                streaks={h: 1 for h in cur_set},
            )
            _lru_put(_PREFIX_CACHE, session_key, state)
            return messages, None

        _PREFIX_CACHE.move_to_end(session_key)
        prev_set = set(state.prev_hashes)

        # 更新连续出现次数
        new_streaks: dict[str, int] = {}
        for h in cur_set:
            new_streaks[h] = state.streaks.get(h, 0) + 1
        state.streaks = new_streaks

        # 上一轮出现但本轮消失的头部 system -> 确认为易变块
        for gone in prev_set - cur_set:
            state.stable_hashes.discard(gone)
            state.volatile_hashes.add(gone)

        # 连续两轮以上保留的块 -> 稳定；若曾标记易变，需连续稳定达 _PROMOTE_STABLE_STREAK 轮才重新晋升
        for stayed in cur_set & prev_set:
            if stayed not in state.volatile_hashes or state.streaks.get(stayed, 0) >= _PROMOTE_STABLE_STREAK:
                state.stable_hashes.add(stayed)
                state.volatile_hashes.discard(stayed)

        # 本轮新冒出的头部 system（例如刚被关键词激活的世界书）-> 标记易变
        for appeared in cur_set - prev_set:
            if appeared not in state.stable_hashes:
                state.volatile_hashes.add(appeared)

        state.prev_hashes = list(cur_hashes)

        kept_prefix: list = []
        relocated: list = []
        for msg, h in zip(prefix, cur_hashes):
            if h in state.volatile_hashes and h not in state.stable_hashes:
                relocated.append(msg)
            else:
                kept_prefix.append(msg)

        # 如果整个头部全部换掉了（例如换了全新提示词），直接重置状态而不做重排
        if not kept_prefix:
            state.stable_hashes.clear()
            state.volatile_hashes.clear()
            state.streaks = {h: 1 for h in cur_set}
            return messages, None

        volatile_variant_count = len(state.volatile_hashes)

    if not relocated:
        return messages, None

    relocated_chars = sum(len(content_to_text(m.get("content"))) for m in relocated if isinstance(m, dict))
    # 多 Slot 感知自适应门控：仅 2 种以内超大易变块交替时，原位可命中 Ollama 并行 Slot；
    # 尾移反倒每轮要在尾部重算大段世界书，故暂缓尾移直到变体数超出 Slot 上限。
    if (
        max_relocate_chars > 0
        and relocated_chars > max_relocate_chars
        and volatile_variant_count <= max(0, int(multislot_threshold))
    ):
        return messages, None

    if inject_position == "before_last_user":
        last_user_idx = -1
        for idx in range(len(rest) - 1, -1, -1):
            msg = rest[idx]
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user_idx = idx
                break
        if last_user_idx >= 0:
            new_messages = [*kept_prefix, *rest[:last_user_idx], *relocated, *rest[last_user_idx:]]
        else:
            new_messages = [*kept_prefix, *rest, *relocated]
    else:
        new_messages = [*kept_prefix, *rest, *relocated]

    meta = {
        "relocated": len(relocated),
        "kept_prefix": len(kept_prefix),
        "relocated_chars": relocated_chars,
        "volatile_variants": volatile_variant_count,
    }
    return new_messages, meta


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
    session_key: str = "",
) -> tuple[list, dict | None]:
    """当对话历史正文字符超过 `max_history_chars` 时，把较早轮次压成一条「前情提要」。

    - 不原地修改入参；未触发压缩时返回 `(messages, None)`。
    - 传入 `session_key` 时启用 **Epoch 分段冻结缓存**：首次触顶压缩后冻结该摘要与切分点，
      后续多轮只要 `摘要 + 切分点之后的新消息 <= max_history_chars` 且早期历史未改动，
      直接逐字节复用同一份「前情提要」与切分点，最大化 KV-Cache 前缀命中率。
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

    budget = max(80, int(summary_max_chars or 500))

    # 1.5 分段冻结复用：在预算范围内沿用上一轮的切分点与逐字节一致的前情提要，保住 KV-Cache
    if session_key:
        with _CACHE_LOCK:
            cached = _COMPACTION_CACHE.get(session_key)
            if cached is not None:
                _COMPACTION_CACHE.move_to_end(session_key)
        if (
            cached is not None
            and cached.summary_budget == budget
            and 0 < cached.split_idx < len(convo)
            and _messages_digest(convo[: cached.split_idx]) == cached.older_hash
        ):
            recent_cached = convo[cached.split_idx :]
            projected_chars = len(cached.summary_text) + sum(_msg_chars(m) for m in recent_cached)
            if projected_chars <= max_history_chars:
                summary_msg = {"role": "system", "content": cached.summary_text}
                new_messages = [*prefix, summary_msg, *recent_cached, *suffix]
                meta = {
                    "compressed_messages": cached.split_idx,
                    "kept_messages": len(recent_cached),
                    "original_chars": convo_chars,
                    "new_chars": projected_chars,
                    "saved_chars": max(0, convo_chars - projected_chars),
                    "summary_chars": len(cached.summary_text),
                    "epoch_reused": True,
                    **({"actions_stripped": cached.actions_stripped} if cached.actions_stripped else {}),
                }
                return new_messages, meta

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

    if session_key:
        epoch = _CompactionEpoch(
            split_idx=split_idx,
            older_hash=_messages_digest(older),
            summary_text=summary_text,
            summary_budget=budget,
            actions_stripped=actions_stripped,
        )
        with _CACHE_LOCK:
            _lru_put(_COMPACTION_CACHE, session_key, epoch)

    meta = {
        "compressed_messages": len(older),
        "kept_messages": len(recent),
        "original_chars": convo_chars,
        "new_chars": new_convo_chars,
        "saved_chars": max(0, convo_chars - new_convo_chars),
        "summary_chars": len(summary_text),
        **({"epoch_reused": False} if session_key else {}),
        **({"actions_stripped": actions_stripped} if actions_stripped else {}),
    }
    return new_messages, meta
