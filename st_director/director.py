"""Director 钩子层。

后续所有编排逻辑都挂在这两个函数里，代理本身不用改：
    before_request  —— 注入记忆 / 世界状态 / 导演指令，可改写 messages
    after_response  —— 抽取事实、判定是否写入记忆、算奖励信号

Phase 2 起 before_request 负责把检索到的长期记忆注入请求：
未闭合事件优先 + 情感显著度 + 时间衰减 + 语义相关，详见 memory/retrieve.py。

设计约定：Director 只决定「发生什么」，不生成角色台词，
台词仍由 ST 里的角色卡 + 上游模型负责（导演 / 演员分离）。
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from datetime import datetime

INJECT_POSITIONS = ("tail_system", "before_last_user", "merge_first_system")

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_SKIP_PERSONA_TAGS = (
    "【长期记忆】",
    "【核心记忆简报】",
    "【历史演进】",
    "【关系状态】",
    "【安全边界",
    "【前情提要】",
    "【当前时间】",
    "【表达微调】",
)

# SillyTavern 默认首条主提示词格式：「Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne.」
_ST_CHAR_NAME_RE = re.compile(r"\bWrite\s+([^\r\n']{1,40}?)'s\s+next\s+reply\b", re.IGNORECASE)
_OPENING_STAR_ACTION_RE = re.compile(r"^\s*\*([^*\n]{6,160})\*")
_OPENING_PAREN_ACTION_RE = re.compile(r"^\s*(?:（([^（）\n]{6,120})）|\(([^()\n]{6,120})\))")
_ACTION_FILLER_RE = re.compile(
    r"(?:轻轻地|悄悄地|突然间|一下子|忍不住|轻轻|悄悄|突然|忽然|微微|慢慢|缓缓|悄悄咪咪|小心翼翼|软乎乎|"
    r"了一|一颗|一道|一个|一只|一团|几颗|那颗|这颗|小|的|地|得|了|着)"
)
_ACTION_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;:*\"'“”‘’()（）\[\]【】~～…—·-]+")
_ANTICLICHE_HINT = (
    "【表达微调】前两轮回复的开头动作与意象已出现套路化重复。"
    "本轮请换一种全新的开场动作与表达方式，直接紧扣对方最新这句话自然接话，"
    "不要照搬上一轮的固定动作描写或口头禅。"
)


def inject_system_messages(
    messages: list, extra_texts: list[str], *, position: str = "tail_system"
) -> list:
    """按可配置策略将系统提示文本注入 messages（不原地修改入参）。

    - `tail_system`：追加在末尾（默认，压过前面角色卡与预设指令）
    - `before_last_user`：插在最后一条 user 消息之前（兼容要求末尾必须是 user 的模板）
    - `merge_first_system`：合并进首条 system 消息，若无则插在索引 0（兼容只允许首位 system 的上游）
    """
    texts = [str(t) for t in extra_texts if t]
    result = [dict(m) if isinstance(m, dict) else m for m in messages]
    if not texts:
        return result

    mode = position if position in INJECT_POSITIONS else "tail_system"
    if mode == "merge_first_system":
        merged = "\n\n".join(texts)
        for index, msg in enumerate(result):
            if isinstance(msg, dict) and msg.get("role") == "system":
                existing = msg.get("content")
                if isinstance(existing, str):
                    msg["content"] = f"{existing}\n\n{merged}" if existing else merged
                    return result
                if isinstance(existing, list):
                    msg["content"] = [*existing, {"type": "text", "text": merged}]
                    return result
        result.insert(0, {"role": "system", "content": merged})
        return result

    extra_msgs = [{"role": "system", "content": text} for text in texts]
    if mode == "before_last_user":
        for index in range(len(result) - 1, -1, -1):
            msg = result[index]
            if isinstance(msg, dict) and msg.get("role") == "user":
                return [*result[:index], *extra_msgs, *result[index:]]
    return [*result, *extra_msgs]


def fingerprint(body: dict) -> str:
    """会话指纹：ST 不会传 conversation id，这里用开头两条消息做哈希。

    只用于把同一条对话的多个 turn 归到一起，是启发式，跨会话可能碰撞。
    """
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list):
        messages = []
    parts = []
    for message in messages[:2]:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        parts.append(f"{message.get('role')}:{text}")
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def summarize_request(body: dict) -> dict:
    """不记录完整 prompt 时，用它代替 messages 做统计。"""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list):
        messages = []
    roles: dict[str, int] = {}
    chars = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role"))
        roles[role] = roles.get(role, 0) + 1
        content = message.get("content")
        chars += len(content) if isinstance(content, str) else len(json.dumps(content, ensure_ascii=False))
    last_user = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None
    )
    if last_user is None:
        last_user_chars = 0
    else:
        content = last_user.get("content")
        last_user_chars = (
            len(content) if isinstance(content, str) else len(json.dumps(content, ensure_ascii=False))
        )
    return {
        "message_count": len(messages),
        "roles": roles,
        "prompt_chars": chars,
        "last_user_chars": last_user_chars,
    }


def _detect_intent(body: dict, config) -> dict | None:
    """识别这一轮的意图，只返回结论，不改请求。

    放在 before_request 最前面算：意图决定这轮走哪条路（后面要开工具通路、
    要不要换注入策略），所以得先知道意图。

    算不出来就返回 None——**意图识别不能挡住对话**。
    """
    try:
        if config is None or not getattr(config, "intent_enabled", False):
            return None

        from .intent import classify
        from .memory.extract import content_to_text

        messages = body.get("messages") or []
        text = ""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                text = content_to_text(message.get("content"))
                break
        if not text.strip():
            return None

        result = classify(config, text)
        note = result.as_signal()
        note["intent_reason"] = result.reason
        return note
    except Exception as err:  # 意图识别出错不能影响对话
        return {"intent_error": f"{type(err).__name__}: {err}"}


def _time_period_zh(hour: int) -> str:
    if hour < 5:
        return "凌晨"
    if hour < 8:
        return "清晨"
    if hour < 11:
        return "上午"
    if hour < 13:
        return "中午"
    if hour < 17:
        return "下午"
    if hour < 19:
        return "傍晚"
    if hour < 22:
        return "晚上"
    return "深夜"


def render_current_time(now: datetime | None = None) -> tuple[str, dict]:
    """生成轻量当前本地时间 system 提示及日志元数据（零延迟、零模型依赖）。"""
    dt = now if now is not None else datetime.now().astimezone()
    weekday = _WEEKDAYS_ZH[dt.weekday()]
    period = _time_period_zh(dt.hour)
    date_str = dt.strftime("%Y-%m-%d")
    hm_str = dt.strftime("%H:%M")
    text = (
        f"【当前时间】现在是 {date_str} {weekday} {hm_str}（{period}）。"
        "如对方询问当前时间、日期或星期，请直接按此准确告知；未询问时无需刻意主动报时。"
    )
    return text, {"local": f"{date_str} {hm_str}", "weekday": weekday, "period": period}


def extract_character_name(messages: list | None) -> str:
    """从 SillyTavern 首条主系统提示提取角色名，与扩展请求头 `X-St-Director-Character` 对齐。

    例如：`Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne.` -> `鼠宝`。
    匹配不到时返回空串，由 `resolve_scope` 回退到 `persona:<sha1>` 哈希。
    """
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if any(tag in text for tag in _SKIP_PERSONA_TAGS):
            continue
        match = _ST_CHAR_NAME_RE.search(text)
        if match:
            name = " ".join(match.group(1).split()).strip(" \"'“”‘’「」")
            if name:
                return name
    return ""


def resolve_scope(body: dict, config=None, header_scope: str = "") -> str:
    """解析这一轮的角色 / 会话隔离命名空间。

    优先级：
    1. 显式请求头（`X-St-Director-Character` / `X-St-Director-Scope`）
    2. 开启 `MEMORY_SCOPE_BY_CHARACTER` 时：
       - 优先提取 SillyTavern 首条 system 里的可读角色名（使聊天、扩展面板与 `st_remember` 对齐）
       - 否则按首条角色卡 system 消息做确定性哈希（`persona:<sha1>`）
    3. 默认 `"default"`（完全兼容既有单角色用法）
    """
    explicit = " ".join(str(header_scope or "").split())
    if explicit:
        return explicit
    if config is not None and getattr(config, "memory_scope_by_character", False):
        messages = body.get("messages") if isinstance(body, dict) else None
        char_name = extract_character_name(messages)
        if char_name:
            return char_name
        for message in messages or []:
            if not isinstance(message, dict) or message.get("role") != "system":
                continue
            content = message.get("content")
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            if any(tag in text for tag in _SKIP_PERSONA_TAGS):
                continue
            cleaned = text.strip()
            if cleaned:
                digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]
                return f"persona:{digest}"
    return "default"


def _extract_repeated_phrase(a: str, b: str, *, min_len: int = 6, max_len: int = 24) -> str:
    """从两条重复回复的开头或正文中抽出最具代表性的公共套话片段（用于动态禁用提示）。"""
    head_a = " ".join(str(a or "").split())[:80]
    head_b = " ".join(str(b or "").split())[:80]
    if not head_a or not head_b:
        return ""
    match = difflib.SequenceMatcher(None, head_a, head_b, autojunk=False).find_longest_match(
        0, len(head_a), 0, len(head_b)
    )
    if match.size < min_len:
        return ""
    phrase = head_a[match.a : match.a + match.size].strip(" \t\r\n*\"'“”‘’()（）[]【】，。！？、；：~～…—·-")
    if len(phrase) < min_len:
        return ""
    if len(phrase) > max_len:
        phrase = phrase[:max_len].rstrip("，。！？、；：* ")
    return phrase


def _build_anticliche_hint(groove: dict) -> str:
    """按检测结果生成「表达微调」导演提示，命中具体套话片段时明确点名禁用。"""
    phrases = [p for p in (groove.get("repeated_phrases") or []) if isinstance(p, str) and p.strip()]
    if not phrases and groove.get("repeated_phrase"):
        phrases = [str(groove["repeated_phrase"]).strip()]
    pair_gap = int(groove.get("pair_gap") or 1)
    if phrases:
        quoted = "、".join(f"「{p}」" for p in phrases[:2])
        if pair_gap > 1:
            return (
                f"【表达微调】最近几轮回复已出现隔轮循环的套路化重复（尤其反复使用{quoted}等固定开场/意象）。"
                "本轮严禁再使用上述动作描写或句式，请换一种全新的表达方式，直接紧扣对方最新这句话自然接话。"
            )
        return (
            f"【表达微调】前几轮回复的开头动作与意象已出现套路化重复（如{quoted}）。"
            "本轮严禁再使用上述动作描写或口头禅，请换一种全新的表达方式，直接紧扣对方最新这句话自然接话。"
        )
    return _ANTICLICHE_HINT


def _extract_opening_action(text: str) -> str:
    """提取助手回复开头的舞台动作描写（`*...*` 或 `（...）`），供动作骨架抗套路检测。"""
    raw = str(text or "")
    match = _OPENING_STAR_ACTION_RE.match(raw)
    if match:
        return match.group(1).strip()
    match = _OPENING_PAREN_ACTION_RE.match(raw)
    if match:
        return (match.group(1) or match.group(2) or "").strip()
    return ""


def _action_skeleton(action: str) -> str:
    """剥离副词/量词/助词等修饰成分，保留动作骨架（部位 + 动作 + 场景）。"""
    cleaned = _ACTION_PUNCT_RE.sub("", str(action or "")).lower()
    return _ACTION_FILLER_RE.sub("", cleaned)


def _bigram_dice(a: str, b: str) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ga = {a[i : i + 2] for i in range(len(a) - 1)}
    gb = {b[i : i + 2] for i in range(len(b) - 1)}
    if not ga or not gb:
        return 0.0
    return 2.0 * len(ga & gb) / (len(ga) + len(gb))


def detect_cliche_groove(
    messages: list | None,
    *,
    overall_threshold: float = 0.48,
    opening_threshold: float = 0.45,
    opening_chars: int = 34,
    min_opening_chars: int = 16,
    action_threshold: float = 0.42,
    min_action_chars: int = 8,
    window: int = 4,
) -> dict | None:
    """检测最近几轮助手回复是否陷入相邻或隔轮（A-B-A）开场动作/句式套路化（零模型、零延迟）。

    扫描最后一条 user 之前的最近 `window`（默认 4）条非空助手回复，对窗口内所有配对做两两比对：
    - 整体 3-gram 相似度 >= `overall_threshold`，或
    - 归一化后的前 `opening_chars` 字开场白 3-gram 相似度 >= `opening_threshold`，或
    - 剥离修饰词后的开场 `*舞台动作*` 骨架 2-gram Dice 相似度 >= `action_threshold`（防换个道具名绕过字面阈值）
    命中时返回诊断 dict（含 `pair_gap` 与抽出的 `repeated_phrases`），供 `before_request` 注入针对性微调提示。
    """
    if not isinstance(messages, list) or len(messages) < 3:
        return None
    from .memory.extract import content_to_text
    from .review import _char_ngrams, _normalize_for_repetition, repetition_similarity

    last_user_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user_idx = idx
            break
    if last_user_idx < 0:
        return None

    limit = max(2, int(window))
    assts: list[str] = []
    for idx in range(last_user_idx - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            text = content_to_text(msg.get("content")).strip()
            if text:
                assts.append(text)
                if len(assts) >= limit:
                    break
    if len(assts) < 2:
        return None

    actions = [_extract_opening_action(t) for t in assts]
    skeletons = [_action_skeleton(act) for act in actions]

    best_hit: tuple[float, int, int, float, float, float] | None = None
    phrases: list[str] = []
    for i in range(len(assts)):
        for j in range(i + 1, len(assts)):
            a, b = assts[i], assts[j]
            overall = repetition_similarity(a, b, prefix_mode=False)
            n1 = _normalize_for_repetition(a)[:opening_chars]
            n2 = _normalize_for_repetition(b)[:opening_chars]
            opening = 0.0
            if len(n1) >= min_opening_chars and len(n2) >= min_opening_chars:
                g1, g2 = _char_ngrams(n1), _char_ngrams(n2)
                union = g1 | g2
                if union:
                    opening = len(g1 & g2) / len(union)
            action_sim = 0.0
            if len(skeletons[i]) >= min_action_chars and len(skeletons[j]) >= min_action_chars:
                action_sim = _bigram_dice(skeletons[i], skeletons[j])
            if overall >= overall_threshold or opening >= opening_threshold or action_sim >= action_threshold:
                score = max(overall, opening, action_sim)
                phrase = ""
                if action_sim >= action_threshold and actions[i] and actions[j]:
                    phrase = _extract_repeated_phrase(actions[i], actions[j], min_len=5)
                if not phrase:
                    phrase = _extract_repeated_phrase(a, b)
                if phrase and not any(phrase in existing or existing in phrase for existing in phrases):
                    phrases.append(phrase)
                if best_hit is None or score > best_hit[0] or (score == best_hit[0] and i < best_hit[1]):
                    best_hit = (score, i, j, overall, opening, action_sim)

    if best_hit is not None:
        _, bi, bj, best_overall, best_opening, best_action = best_hit
        result: dict = {
            "triggered": True,
            "similarity": round(best_overall, 3),
            "opening_similarity": round(best_opening, 3),
            "pair_gap": bj - bi,
        }
        if best_action > 0:
            result["action_similarity"] = round(best_action, 3)
        if phrases:
            result["repeated_phrase"] = phrases[0]
            result["repeated_phrases"] = phrases[:2]
        return result
    return None


def before_request(*, body: dict, turn_id: str, config=None, scope: str = "") -> dict:
    """转发前调用。返回 {"body": ..., "notes": [...]}；body 可以是改写后的请求体。

    记忆注入：把检索到的长期记忆作为一条 system 消息追加到请求末尾。
    安全边界指令在它之后由 server 追加，所以顺序是「原消息 → 记忆 → 边界」。

    意图识别：只算不改。结论进 notes（进而进轨迹日志的 signals），
    供后面的路由用——**不改台词、不改记忆、不动工具通路**。
    """
    notes: list[dict] = []
    # KV-Cache 前缀稳定化：优先于压缩与注入执行，将跨轮抖动的动态世界书移至尾部，保住静态前缀缓存
    stabilize_enabled = (
        bool(getattr(config, "cache_stabilize_prefix", False)) if config is not None else False
    )
    cache_session_key = ""
    if stabilize_enabled and isinstance(body.get("messages"), list):
        try:
            from .context import context_session_key, stabilize_prefix

            cache_session_key = context_session_key(
                body["messages"], scope=scope or resolve_scope(body, config)
            )
            stabilized_msgs, prefix_meta = stabilize_prefix(
                body["messages"],
                session_key=cache_session_key,
                inject_position=getattr(config, "inject_position", "tail_system"),
                max_relocate_chars=int(getattr(config, "cache_stabilize_max_relocate_chars", 800)),
            )
            if prefix_meta is not None:
                body = {**body, "messages": stabilized_msgs}
                notes.append({"prefix_cache": prefix_meta})
        except Exception as err:  # 前缀稳定化出错不能影响对话
            notes.append({"hook": "prefixCache", "error": str(err)})

    # 长对话滚动上下文压缩：在记忆注入之前处理，把超预算的早期轮次压成紧凑「前情提要」
    # 开启前缀稳定化时启用 Epoch 分段冻结复用，避免每轮滑窗重算击穿 KV-Cache
    try:
        max_hist = int(getattr(config, "context_max_history_chars", 0) or 0) if config is not None else 0
        if max_hist > 0 and isinstance(body.get("messages"), list):
            from .context import compress_history

            compressed_msgs, compress_meta = compress_history(
                body["messages"],
                max_history_chars=max_hist,
                keep_recent_turns=int(getattr(config, "context_keep_recent_turns", 6) or 6),
                summary_max_chars=int(getattr(config, "context_summary_max_chars", 500) or 500),
                session_key=cache_session_key if stabilize_enabled else "",
            )
            if compress_meta is not None:
                body = {**body, "messages": compressed_msgs}
                notes.append({"context_compress": compress_meta})
    except Exception as err:  # 压缩出错不能影响对话
        notes.append({"hook": "contextCompress", "error": str(err)})

    intent_note = _detect_intent(body, config)
    if intent_note is not None:
        notes.append(intent_note)

    # 工具路由：用刚算出的意图决定这轮发哪些工具。
    # 放在意图识别之后、记忆注入之前——工具是发给模型的上下文的一部分，
    # 记忆注入追加在后面，所以顺序是「原消息 → 工具 → 记忆 → 边界」。
    try:
        if config is not None and getattr(config, "tool_routing_enabled", False):
            from .tools import apply_route, route_tools

            intent = intent_note.get("intent") if intent_note else None
            route = route_tools(body.get("tools"), intent)
            if route.filtered:
                body = apply_route(body, route)
            notes.append({"tool_route": route.as_dict()})
    except Exception as err:  # 路由出错不能影响对话
        notes.append({"hook": "toolRouting", "error": str(err)})

    # 当前本地时间注入：放在记忆注入之前，让角色既能准确回答当前时间，也能对照待办日期与昼夜时段
    try:
        if config is not None and getattr(config, "time_inject", False):
            time_text, time_meta = render_current_time()
            inject_pos = getattr(config, "inject_position", "tail_system")
            body = {
                **body,
                "messages": inject_system_messages(
                    body.get("messages") or [], [time_text], position=inject_pos
                ),
            }
            notes.append({"time": time_meta})
    except Exception as err:  # 时间注入出错不能影响对话
        notes.append({"hook": "timeInject", "error": str(err)})

    if config is not None and getattr(config, "memory_inject", False):
        try:
            from .memory.extract import content_to_text
            from .memory.retrieve import (
                contextualize_query,
                render,
                select,
                should_skip_retrieval,
                vector_scores_for,
            )
            from .memory.store import MemoryStore

            messages = body.get("messages") or []
            raw_query = ""
            for message in reversed(messages):
                if isinstance(message, dict) and message.get("role") == "user":
                    raw_query = content_to_text(message.get("content"))
                    break
            if raw_query.strip():
                intent_label = intent_note.get("intent") if intent_note else None
                adaptive_rag = bool(getattr(config, "memory_adaptive_rag", False))
                skip_heavy = adaptive_rag and should_skip_retrieval(raw_query, intent=intent_label)
                query = (
                    contextualize_query(messages)
                    if (not skip_heavy and getattr(config, "memory_contextual_query", False))
                    else raw_query
                )

                scope_val = resolve_scope(body, config, scope)
                # 仅在显式隔离（非 default）时按 scope 过滤；default 沿用全库检索以兼容历史数据
                query_scope = scope_val if scope_val != "default" else ""

                rerank_fn = None
                if not skip_heavy and getattr(config, "rerank_enabled", False):
                    from .rerank import rerank_scores

                    rerank_fn = lambda q, docs: rerank_scores(config, q, docs)

                relationship_text = ""
                compiled_card = None
                card_text = ""
                card_stale = False
                use_compiled_card = bool(getattr(config, "sleeptime_card_inject", False))
                strict_scope = bool(getattr(config, "memory_scope_strict", False))
                with MemoryStore(config.memory_db) as store:
                    if use_compiled_card:
                        from .memory.sleeptime import render_compiled_card

                        card_scope_used = scope_val
                        compiled_card = store.get_compiled_card(scope_val)
                        if compiled_card is None and scope_val != "default" and not strict_scope:
                            compiled_card = store.get_compiled_card("default")
                            card_scope_used = "default"
                        if compiled_card is not None:
                            card_query_scope = "" if card_scope_used == "default" else card_scope_used
                            live_fp = store.memory_fingerprint(
                                scope=card_query_scope, strict_scope=strict_scope
                            )
                            if compiled_card.get("source_hash") and compiled_card.get("source_hash") != live_fp:
                                # 记忆库已变动（如待办刚闭合或事件归档），跳过过期缓存卡，无缝退回实时检索
                                card_stale = True
                                compiled_card = None
                            else:
                                card_budget = int(getattr(config, "sleeptime_card_max_chars", 320) or 320)
                                card_text = render_compiled_card(compiled_card, max_chars=card_budget + 120) or ""

                    # Adaptive RAG 命中纯寒暄时跳过查询向量计算，省去单卡 embedding 开销
                    embed_status: dict = {}
                    vectors = {} if skip_heavy else vector_scores_for(store, query, config, status=embed_status)

                    # 若已命中预编译记忆卡，静态核心画像由卡片承载，动态检索只补待办、当前相关事实/事件与历史回溯
                    eff_core_facts = 0 if card_text else config.memory_core_facts
                    eff_profile_facts = 0 if card_text else config.memory_profile_facts
                    selection = select(
                        store,
                        query,
                        vector_scores=vectors,
                        embedding_weight=getattr(config, "embedding_weight", 0.5),
                        core_facts=eff_core_facts,
                        top_k=config.memory_top_k,
                        open_loops=config.memory_open_loops,
                        open_loop_max_stale_days=int(
                            getattr(config, "memory_open_loop_max_stale_days", 0) or 0
                        ),
                        half_life_days=config.memory_half_life_days,
                        min_score=config.memory_min_score,
                        weights=config.memory_weights,
                        profile_predicates=tuple(
                            keyword.strip()
                            for keyword in config.memory_profile_predicates.split(",")
                            if keyword.strip()
                        ),
                        profile_facts=eff_profile_facts,
                        scope=query_scope,
                        strict_scope=strict_scope,
                        adaptive_rag=adaptive_rag,
                        intent=intent_label,
                        graph_expand=bool(getattr(config, "memory_graph_expand", False)),
                        graph_boost=float(getattr(config, "memory_graph_boost", 0.25)),
                        rerank_fn=rerank_fn,
                        rerank_top_n=int(getattr(config, "rerank_top_n", 15)),
                        rerank_weight=float(getattr(config, "rerank_weight", 0.6)),
                        rerank_min_score=float(getattr(config, "rerank_min_score", 0.0)),
                    )
                    text = render(selection, max_chars=config.memory_inject_max_chars)
                    if getattr(config, "relationship_inject", False):
                        # 关系状态和长期记忆是两条独立的 system 消息：前者管语气，后者管内容，
                        # 分开放是为了改其中一条时不用重跑另一条的评估
                        from .memory.relationship import render as render_relationship

                        relationship_text = (
                            render_relationship(
                                store.get_relationship(scope=scope_val),
                                max_chars=getattr(config, "relationship_max_chars", 220),
                            )
                            or ""
                        )

                extra_texts: list[str] = []
                if card_text:
                    extra_texts.append(card_text)
                if text:
                    extra_texts.append(text)
                if relationship_text:
                    extra_texts.append(relationship_text)
                if extra_texts:
                    inject_pos = getattr(config, "inject_position", "tail_system")
                    body = {
                        **body,
                        "messages": inject_system_messages(messages, extra_texts, position=inject_pos),
                    }
                    note = selection.as_note()
                    note["chars"] = len(text or "") + len(card_text or "")
                    if card_text and compiled_card is not None:
                        note["compiled_card"] = {
                            "chars": len(card_text),
                            "mode": compiled_card.get("mode"),
                            "updated_at": compiled_card.get("updated_at"),
                        }
                    elif card_stale:
                        note["compiled_card_stale"] = True
                    if query != raw_query:
                        note["contextual_query_used"] = True
                    if embed_status.get("fallback"):
                        note["embedding_fallback"] = True
                        note["embedding_fallback_reason"] = embed_status.get("reason") or "unavailable"
                    notes.append({"memory": note})
                    if relationship_text:
                        notes.append({"relationship": {"chars": len(relationship_text)}})
                elif embed_status.get("fallback"):
                    notes.append(
                        {
                            "embedding_fallback": {
                                "model": embed_status.get("model"),
                                "reason": embed_status.get("reason") or "unavailable",
                            }
                        }
                    )
        except Exception as err:  # 注入失败不能影响对话
            notes.append({"memory_error": f"{type(err).__name__}: {err}"})

    # 抗套路微调：最近几轮回复出现相邻或隔轮（A-B-A）相似开场动作/句式时，注入针对性导演提示打断复读惯性
    try:
        if config is not None and getattr(config, "director_anticliche_enabled", True):
            groove = detect_cliche_groove(body.get("messages"))
            if groove is not None:
                inject_pos = getattr(config, "inject_position", "tail_system")
                hint = _build_anticliche_hint(groove)
                body = {
                    **body,
                    "messages": inject_system_messages(
                        body.get("messages") or [], [hint], position=inject_pos
                    ),
                }
                notes.append({"anti_cliche": groove})
    except Exception as err:  # 防套路出错不能影响对话
        notes.append({"hook": "antiCliche", "error": str(err)})

    return {"body": body, "notes": notes}


def _already_reviewed(notes: list) -> bool:
    """server 有没有审过这条回复。

    server 在把响应发给客户端之前就会审（可能还重试一次），审核结果写进
    record["signals"]。after_response 再审一遍会覆盖掉重试后的结论——
    重试后 response 已经是新的，但 notes 里记的是重试前的判断。
    """
    for note in notes or []:
        if isinstance(note, dict) and note.get("hook") == "outputReview":
            return True
    return False


def after_response(*, request: dict, response: dict | None, notes: list) -> dict:
    """响应拼装完成后、写日志前调用。

    返回值会原样存进 record["signals"] —— 之后的奖励信号都放这里。

    现在做输出侧审核：出戏、内容边界、以及安全闭环（输入侧触发了危机但回复没接住）。
    **只检测不改台词** —— 导演 / 演员分离，台词归上游模型和角色卡。

    审核结果进 signals，是两件事：
    - 以后的 RL 奖励信号（出戏率、安全闭环率）
    - 面板上的「这次回复有问题」标记

    判定用确定性规则（`st_director/review.py`），不调模型：这一层每轮都要跑，
    而且结果要可复现、能进 CI。
    """
    content = ""
    tool_names: list[str] = []
    if isinstance(response, dict):
        content = response.get("content") or ""
        tool_calls = response.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                name = function.get("name") if isinstance(function, dict) else None
                if name:
                    tool_names.append(str(name))
    if not isinstance(content, str):
        content = ""

    # 工具调用先记进信号：模型到底调了什么工具，是后面做 RL 奖励信号的原料。
    # 放在 _already_reviewed 判断之前，避免 server 审过回复后漏记工具审计信号。
    tool_signal = {}
    if tool_names:
        tool_signal = {
            "tool_called": True,
            "tool_names": tool_names,
            "tool_count": len(tool_names),
        }

    # server 已经在 _finalize 之前审过（还可能重试过），信号已经在 record["signals"] 里。
    # 这里**不要**再审一遍：避免重复执行审核或覆盖重试后的结论。
    if _already_reviewed(notes):
        return tool_signal

    if not content.strip():
        return tool_signal or {}

    try:
        from .review import review as review_output

        # 输入侧的安全判定：从 notes 里取（server 在转发前判定过）
        input_decision = None
        level = "standard"
        for note in notes or []:
            if isinstance(note, dict) and "safety" in note:
                input_decision = note["safety"]
            if isinstance(note, dict) and "safety_level" in note:
                level = note["safety_level"]

        result = review_output(content, level=level, input_decision=input_decision)
    except Exception as err:  # 审核出错不能影响主链路
        return {"review_error": f"{type(err).__name__}: {err}"}

    if not result.findings:
        signal = {"review_clean": True}
        signal.update(tool_signal)
        return signal

    signal = result.as_signal()
    signal["review_detail"] = [f.as_dict() for f in result.findings][:5]
    signal.update(tool_signal)
    return signal
