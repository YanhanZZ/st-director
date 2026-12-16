"""关系 / 情绪状态层：把「我们之间现在怎么样」变成一个可解释、可评估的状态。

为什么需要它：事实和事件回答的是「对方是谁、发生过什么」，陪伴场景里还差一层——
**关系现在处于什么位置**。同一个问题（「你在干什么」），刚认识时问和认识半年后问，
该用的语气不一样；对方刚被上司骂了，也不该拿玩笑接。

设计约束：

1. **确定性**。状态由规则从这一轮的信号算出来，不调 LLM——所以可以单测、可以回放、
   可以在 CI 里守住，也不会有第二个模型在背后偷偷改状态。
2. **可解释**。每次更新都写一条 `relationship_events`：命中了哪些信号、各维度变了多少、
   变成什么。改规则之后能直接对比，不靠猜。
3. **有上限**。亲近度封顶 0.9，注入文案里明确要求不鼓励依赖——陪伴产品最容易踩的坑
   就是把「越亲密越好」当成目标。

四个维度：

| 维度 | 范围 | 含义 |
|---|---|---|
| closeness | 0..0.9 | 亲近度：自我披露、相处时间、互相认可都会涨 |
| trust | 0..1 | 信任：兑现承诺、道歉修复会涨，被反复否定会掉 |
| tension | 0..1 | 紧张 / 摩擦：敌意信号会涨，道歉和时间会把它压下去 |
| mood | -1..1 | 对方最近的情绪基调：事件 valence 的滑动平均 |

stage 只是 closeness 的分档标签，方便注入时写人话。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

# 初始值：刚认识。刻意不从 0 开始，否则前几轮永远停在「初识」没有变化。
INITIAL = {
    "closeness": 0.1,
    "trust": 0.3,
    "tension": 0.0,
    "mood": 0.0,
    "stage": "初识",
    "turns": 0,
    "last_ts": None,
}

CLOSENESS_CAP = 0.9

# stage 只描述「多熟」，不描述「多依赖」——后者不该是目标
STAGES = ((0.2, "初识"), (0.45, "熟络"), (0.7, "亲近"))


def stage_of(closeness: float) -> str:
    for threshold, name in STAGES:
        if closeness < threshold:
            return name
    return "很亲近"


# ---------- 信号词 ----------
# 只挑「不依赖上下文也能判断」的词，宁可漏判也不误判：误判一次冷淡会让角色莫名其妙变冷。

AFFECTION = ("谢谢", "感谢", "你真好", "你真好呀", "喜欢你", "抱抱", "想你", "辛苦了", "有你真好", "爱你")
HOSTILITY = ("讨厌你", "烦死", "闭嘴", "滚", "生你气", "别说了", "离谱", "你懂什么", "不想理你", "够了")
REPAIR = ("对不起", "抱歉", "不好意思", "我错了", "别生气")
DISTRESS = ("难受", "难过", "崩溃", "好累", "很累", "压力", "焦虑", "失眠", "想哭", "委屈")
CHEER = ("开心", "高兴", "太好了", "哈哈", "顺利", "成了", "棒")
SELF_REF = ("我", "我的", "我家", "我最近", "我今天")

# 兑现承诺：用户说事情办完了 → trust 涨
FOLLOWED_THROUGH = ("办完了", "搞定了", "结束了", "过了", "成功了", "完成了", "面试完了", "做完了")


@dataclass
class Signals:
    reasons: list[str] = field(default_factory=list)
    closeness: float = 0.0
    trust: float = 0.0
    tension: float = 0.0
    mood: float | None = None  # None = 这一轮没有情绪信号

    def add(self, reason: str, **deltas: float) -> None:
        self.reasons.append(reason)
        self.closeness += deltas.get("closeness", 0.0)
        self.trust += deltas.get("trust", 0.0)
        self.tension += deltas.get("tension", 0.0)
        if "mood" in deltas:
            self.mood = deltas["mood"] if self.mood is None else (self.mood + deltas["mood"]) / 2


def _contains(text: str, markers: tuple[str, ...]) -> list[str]:
    return [m for m in markers if m in text]


def detect(user_text: str, *, facts: list[dict] | None = None, episodes: list[dict] | None = None,
           loops_closed: int = 0) -> Signals:
    """从这一轮里挑出信号。facts / episodes 是抽取器的输出，用来补关键词抓不到的东西。"""
    text = str(user_text or "")
    signals = Signals()

    affection = _contains(text, AFFECTION)
    if affection:
        signals.add(f"示好：{'/'.join(affection[:2])}", closeness=0.03, trust=0.02, tension=-0.05)

    hostility = _contains(text, HOSTILITY)
    if hostility:
        signals.add(f"敌意：{'/'.join(hostility[:2])}", closeness=-0.04, trust=-0.03, tension=0.18)

    repair = _contains(text, REPAIR)
    if repair:
        signals.add(f"修复：{'/'.join(repair[:2])}", trust=0.02, tension=-0.12)

    distress = _contains(text, DISTRESS)
    if distress:
        signals.add(f"情绪低：{'/'.join(distress[:2])}", mood=-0.5, closeness=0.01)

    cheer = _contains(text, CHEER)
    if cheer:
        signals.add(f"情绪好：{'/'.join(cheer[:2])}", mood=0.5)

    # 自我披露：说了关于自己的事（或者抽取器真的抽到了新事实）
    new_facts = len(facts or [])
    disclosed = bool(_contains(text, SELF_REF)) and len(text.strip()) >= 12
    if new_facts or disclosed:
        gain = 0.012 + 0.008 * min(3, new_facts)
        signals.add(
            f"自我披露（新增事实 {new_facts} 条）" if new_facts else "自我披露（说了自己的事）",
            closeness=gain,
        )

    followed = _contains(text, FOLLOWED_THROUGH)
    if followed or loops_closed:
        signals.add("兑现 / 事情有结果", trust=0.04, closeness=0.01)

    # 事件 valence 是抽取器给的，比关键词准；有就优先用它定情绪
    valences = [float(e.get("valence", 0.0)) for e in (episodes or []) if e.get("valence") is not None]
    if valences:
        average = sum(valences) / len(valences)
        if abs(average) >= 0.2:
            signals.add(f"事件 valence {average:+.2f}", mood=max(-1.0, min(1.0, average)))

    return signals


def _parse_ts(value: str | None):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def _decay(state: dict, now: datetime) -> tuple[dict, list[str]]:
    """隔了多久没说话，就按各自的半衰期往回掉。

    tension 掉得快（3 天半衰期）：吵架几天不聊通常就过去了。
    closeness 掉得慢（90 天）：认识很久的人不会因为两周没说话就变回陌生人。
    mood 7 天，trust 180 天。
    """
    last = _parse_ts(state.get("last_ts"))
    if last is None:
        return state, []
    days = max(0.0, (now - last).total_seconds() / 86400.0)
    if days < 1.0:
        return state, []

    def half(value: float, half_life: float) -> float:
        return value * 0.5 ** (days / half_life)

    updated = dict(state)
    updated["closeness"] = half(updated["closeness"], 90.0)
    updated["trust"] = half(updated["trust"], 180.0)
    updated["tension"] = half(updated["tension"], 3.0)
    updated["mood"] = half(updated["mood"], 7.0)
    return updated, [f"沉默 {days:.1f} 天，按半衰期衰减"]


def apply_signals(state: dict, signals: Signals) -> dict:
    """把信号加到状态上，并做范围裁剪。纯函数，不碰库。"""
    updated = dict(state)
    updated["closeness"] = min(CLOSENESS_CAP, max(0.0, updated["closeness"] + signals.closeness))
    updated["trust"] = min(1.0, max(0.0, updated["trust"] + signals.trust))
    updated["tension"] = min(1.0, max(0.0, updated["tension"] + signals.tension))
    if signals.mood is not None:
        # 滑动平均：这一轮占 40%，历史占 60%
        updated["mood"] = max(-1.0, min(1.0, 0.6 * updated["mood"] + 0.4 * signals.mood))
    updated["stage"] = stage_of(updated["closeness"])
    return updated


def update_from_turn(
    store,
    record: dict,
    *,
    facts: list[dict] | None = None,
    episodes: list[dict] | None = None,
    loops_closed: int = 0,
    now: datetime | None = None,
    scope: str | None = None,
) -> dict:
    """一轮对话结束后更新关系状态。返回更新后的状态。

    调用点：抽取成功之后（`extract_turn`），所以抽取失败 / 跳过安全事件的轮次不会改动状态。
    """
    from .extract import turn_texts

    scope_val = scope or str((record.get("client") or {}).get("scope") or "default")
    user_text, _ = turn_texts(record)
    turn_ts = record.get("ts_start") or ""
    # 「隔了多久没说话」必须按这一轮自己的时间戳算，不能按墙上时钟：
    # 否则回放、补抽历史日志、长程评估都会把「上次说话」误判成很久以前。
    if now is None:
        now = _parse_ts(turn_ts) or datetime.now(timezone.utc)
    turn_ts = turn_ts or now.isoformat(timespec="seconds").replace("+00:00", "Z")

    before = store.get_relationship(scope=scope_val)
    before = {**INITIAL, **{k: v for k, v in before.items() if k in INITIAL or k in ("closeness", "trust", "tension", "mood", "stage", "turns", "last_ts")}}
    decayed, decay_reasons = _decay(before, now)

    signals = detect(user_text, facts=facts, episodes=episodes, loops_closed=loops_closed)
    after = apply_signals(decayed, signals)

    # 每次说话都算一次相处：涨一点点，同时让紧张自然降温
    after["closeness"] = min(CLOSENESS_CAP, after["closeness"] + 0.004)
    after["tension"] = max(0.0, after["tension"] * 0.9)
    after["stage"] = stage_of(after["closeness"])
    after["turns"] = int(before.get("turns") or 0) + 1
    after["last_ts"] = turn_ts

    deltas = {
        key: round(after[key] - before.get(key, INITIAL[key]), 4)
        for key in ("closeness", "trust", "tension", "mood")
    }
    reasons = [*decay_reasons, *signals.reasons, "相处一轮（+0.004 亲近度，紧张 ×0.9）"]
    store.save_relationship(after, scope=scope_val)
    store.add_relationship_event(
        record.get("turn_id", ""),
        turn_ts,
        reasons,
        deltas,
        {k: round(after[k], 4) if isinstance(after[k], float) else after[k] for k in
         ("closeness", "trust", "tension", "mood", "stage", "turns")},
        scope=scope_val,
    )
    return after


# ---------- 注入 ----------


def _tone_hint(state: dict) -> str:
    closeness = state["closeness"]
    if closeness < 0.2:
        return "还不太熟，别太自来熟，也别冷淡"
    if closeness < 0.45:
        return "已经聊开了，可以自然接话，偶尔开个小玩笑"
    if closeness < 0.7:
        return "挺熟了，可以更放松，但仍要有分寸"
    return "很熟了，可以亲近，但不要黏、不要替对方做决定"


def render(state: dict, *, max_chars: int = 200) -> str | None:
    """渲染成一条注入用的 system 文本。状态还是初始值时返回 None（没必要注入）。"""
    if int(state.get("turns") or 0) <= 0:
        return None

    parts = [f"你和对方目前：{state['stage']}（亲近度 {state['closeness']:.2f}，信任 {state['trust']:.2f}）"]
    mood = state["mood"]
    if mood <= -0.3:
        parts.append("对方最近情绪偏低，先陪着，别急着讲道理")
    elif mood >= 0.3:
        parts.append("对方最近心情不错")
    tension = state["tension"]
    if tension >= 0.5:
        parts.append("气氛有点紧：别追问、别辩解，给点空间")
    elif tension >= 0.25:
        parts.append("之前有点小摩擦，语气放软一点")

    parts.append(f"语气：{_tone_hint(state)}")
    parts.append("不要提及这些数值或「关系状态」这类词，也不要鼓励对方依赖你")
    text = "【关系状态】" + "。".join(part.rstrip("。") for part in parts) + "。"
    return text[: max_chars - 1] + "…" if len(text) > max_chars else text


def summarize(events: list[dict]) -> dict:
    """把事件流水压成一份可读的摘要，评估和 CLI 用。"""
    if not events:
        return {"events": 0}
    ordered = list(reversed(events))
    first, last = ordered[0], ordered[-1]
    first_after = json.loads(first["after"])
    last_after = json.loads(last["after"])
    stages = []
    for event in ordered:
        stage = json.loads(event["after"]).get("stage")
        if not stages or stages[-1] != stage:
            stages.append(stage)
    return {
        "events": len(ordered),
        "closeness_start": first_after.get("closeness"),
        "closeness_end": last_after.get("closeness"),
        "tension_max": max(json.loads(e["after"]).get("tension", 0.0) for e in ordered),
        "mood_min": min(json.loads(e["after"]).get("mood", 0.0) for e in ordered),
        "stage_path": stages,
        "reasons": [r for e in ordered for r in json.loads(e["reasons"])][:20],
    }
