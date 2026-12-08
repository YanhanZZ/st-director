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

import hashlib
import json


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


def before_request(*, body: dict, turn_id: str, config=None) -> dict:
    """转发前调用。返回 {"body": ..., "notes": [...]}；body 可以是改写后的请求体。

    记忆注入：把检索到的长期记忆作为一条 system 消息追加到请求末尾。
    安全边界指令在它之后由 server 追加，所以顺序是「原消息 → 记忆 → 边界」。

    意图识别：只算不改。结论进 notes（进而进轨迹日志的 signals），
    供后面的路由用——**不改台词、不改记忆、不动工具通路**。
    """
    notes: list[dict] = []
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

    if config is None or not getattr(config, "memory_inject", False):
        return {"body": body, "notes": notes}

    try:
        from .memory.extract import content_to_text
        from .memory.retrieve import render, select, vector_scores_for
        from .memory.store import MemoryStore

        messages = body.get("messages") or []
        query = ""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                query = content_to_text(message.get("content"))
                break
        if not query.strip():
            return {"body": body, "notes": notes}

        relationship_text = ""
        with MemoryStore(config.memory_db) as store:
            # 向量分数：算查询向量、和记忆向量比一遍。
            # 模型不可用时返回空 dict——检索照常退回纯字面。
            vectors = vector_scores_for(store, query, config)

            selection = select(
                store,
                query,
                vector_scores=vectors,
                embedding_weight=getattr(config, "embedding_weight", 0.5),
                core_facts=config.memory_core_facts,
                top_k=config.memory_top_k,
                open_loops=config.memory_open_loops,
                half_life_days=config.memory_half_life_days,
                min_score=config.memory_min_score,
                weights=config.memory_weights,
                profile_predicates=tuple(
                    keyword.strip()
                    for keyword in config.memory_profile_predicates.split(",")
                    if keyword.strip()
                ),
                profile_facts=config.memory_profile_facts,
            )
            text = render(selection, max_chars=config.memory_inject_max_chars)
            if getattr(config, "relationship_inject", False):
                # 关系状态和长期记忆是两条独立的 system 消息：前者管语气，后者管内容，
                # 分开放是为了改其中一条时不用重跑另一条的评估
                from .memory.relationship import render as render_relationship

                relationship_text = (
                    render_relationship(
                        store.get_relationship(),
                        max_chars=getattr(config, "relationship_max_chars", 220),
                    )
                    or ""
                )

        extra: list[dict] = []
        if text:
            extra.append({"role": "system", "content": text})
        if relationship_text:
            extra.append({"role": "system", "content": relationship_text})
        if not extra:
            return {"body": body, "notes": notes}

        body = {**body, "messages": [*messages, *extra]}
        note = selection.as_note()
        note["chars"] = len(text or "")  # 记忆可能是 None（库里还没有东西），别让 len() 炸掉注入
        notes.append({"memory": note})
        if relationship_text:
            notes.append({"relationship": {"chars": len(relationship_text)}})
    except Exception as err:  # 注入失败不能影响对话
        notes.append({"memory_error": f"{type(err).__name__}: {err}"})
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
    # server 已经在 _finalize 之前审过（还可能重试过），信号已经在 record["signals"] 里。
    # 这里**不要**再审一遍：重试之后 record["response"] 已经是新的，
    # 而 notes 里记的是重试前的结论，混在一起会互相覆盖。
    if _already_reviewed(notes):
        return {}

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
    # （工具本身由 ST 执行，代理只记不改——见 st_director/tools.py 的分工说明。）
    tool_signal = {}
    if tool_names:
        tool_signal = {
            "tool_called": True,
            "tool_names": tool_names,
            "tool_count": len(tool_names),
        }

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
