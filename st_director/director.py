"""Director 钩子层（当前是空实现，只做「观察」）。

后续所有编排逻辑都挂在这两个函数里，代理本身不用改：
    before_request  —— 注入记忆 / 世界状态 / 导演指令，可改写 messages
    after_response  —— 抽取事实、判定是否写入记忆、算奖励信号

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


def before_request(*, body: dict, turn_id: str) -> dict:
    """转发前调用。返回 {"body": ..., "notes": [...]}；body 可以是改写后的请求体。"""
    return {"body": body, "notes": []}


def after_response(*, request: dict, response: dict | None, notes: list) -> dict:
    """响应拼装完成后、写日志前调用。

    返回值会原样存进 record["signals"] —— 之后的奖励信号都放这里。
    """
    return {}
