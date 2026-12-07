"""检索与注入：按「未闭合事件优先 + 情感显著度 + 时间衰减 + 语义相关」挑记忆。

四个信号：

- **未闭合事件优先**：用户提到过、还没结果的事（"周五面试"）永远排最前，
  因为主动问起进展是陪伴感最强的行为
- **情感显著度**：事件的 |valence| 越高越该记住（"面试很紧张"比"今天吃了饭"重要）
- **时间衰减**：半衰期可配（默认 30 天），三年前的事不该和昨天的事同权
- **语义相关**：当前这句话和记忆的字符二元组 Jaccard。零依赖、对中文友好；
  以后要换 embedding 只需替换 `relevance()`

核心档案（最近的几条 user_fact / user_preference）无条件注入——陪伴场景里
"它记得我是谁"比"它记得我上次说了什么"更基础。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .store import MemoryStore

CORE_KINDS = ("user_fact", "user_preference")


def _bigrams(text: str) -> set[str]:
    compact = "".join(str(text or "").split())
    if len(compact) < 2:
        return set(compact)
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def relevance(query: str, text: str) -> float:
    """字符二元组 Jaccard。中文不需要分词就能用，英文也够用。"""
    q, t = _bigrams(query), _bigrams(text)
    if not q or not t:
        return 0.0
    return len(q & t) / len(q | t)


def _parse_ts(value: str):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def recency(turn_ts: str, now: datetime, half_life_days: float) -> float:
    ts = _parse_ts(turn_ts)
    if ts is None:
        return 0.5
    age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
    if half_life_days <= 0:
        return 1.0
    return 0.5 ** (age_days / half_life_days)


@dataclass
class Pick:
    kind: str  # fact | episode | open_loop
    id: int
    text: str
    score: float
    turn_ts: str
    parts: dict = field(default_factory=dict)
    due: str | None = None


@dataclass
class Selection:
    core: list[Pick] = field(default_factory=list)
    relevant: list[Pick] = field(default_factory=list)
    episodes: list[Pick] = field(default_factory=list)
    open_loops: list[Pick] = field(default_factory=list)

    def everything(self) -> list[Pick]:
        return [*self.open_loops, *self.core, *self.relevant, *self.episodes]

    def is_empty(self) -> bool:
        return not self.everything()

    def as_note(self) -> dict:
        """写进轨迹日志的注入摘要，后面算「记忆命中率」要用。"""
        return {
            "open_loops": [p.id for p in self.open_loops],
            "core": [p.id for p in self.core],
            "relevant": [p.id for p in self.relevant],
            "episodes": [p.id for p in self.episodes],
        }


def select(
    store: MemoryStore,
    query: str,
    *,
    now: datetime | None = None,
    core_facts: int = 3,
    top_k: int = 5,
    open_loops: int = 3,
    half_life_days: float = 30.0,
    min_score: float = 0.15,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> Selection:
    """按四个信号挑记忆。weights = (语义相关, 时间衰减, 情感显著度)。"""
    now = now or datetime.now(timezone.utc)
    w_rel, w_rec, w_sal = weights
    selection = Selection()

    loops = store.list_open_loops("open", limit=open_loops)
    selection.open_loops = [
        Pick("open_loop", row["id"], row["intent"], 1.0, row["turn_ts"], {"boost": "open_loop"}, row["due"])
        for row in loops
    ]

    facts = store.list_facts(limit=500, include_retracted=False)
    scored: list[Pick] = []
    for row in facts:
        rel = relevance(query, row["statement"])
        rec = recency(row["turn_ts"], now, half_life_days)
        sal = float(row["confidence"])
        score = w_rel * rel + w_rec * rec + w_sal * sal
        scored.append(
            Pick(
                "fact",
                row["id"],
                row["statement"],
                score,
                row["turn_ts"],
                {"relevance": round(rel, 3), "recency": round(rec, 3), "salience": round(sal, 3)},
            )
        )

    core_candidates = [row for row in facts if row["kind"] in CORE_KINDS]
    core_candidates.sort(key=lambda row: row["turn_ts"], reverse=True)
    core_ids = {row["id"] for row in core_candidates[:core_facts]}
    by_id = {pick.id: pick for pick in scored}
    selection.core = [by_id[i] for i in core_ids if i in by_id]
    selection.core.sort(key=lambda pick: pick.turn_ts, reverse=True)

    rest = [pick for pick in scored if pick.id not in core_ids and pick.score >= min_score]
    rest.sort(key=lambda pick: pick.score, reverse=True)
    selection.relevant = rest[:top_k]

    episode_picks: list[Pick] = []
    for row in store.list_episodes(limit=500):
        rel = relevance(query, row["summary"])
        rec = recency(row["turn_ts"], now, half_life_days)
        sal = abs(float(row["valence"]))
        score = w_rel * rel + w_rec * rec + w_sal * sal
        if score < min_score:
            continue
        episode_picks.append(
            Pick(
                "episode",
                row["id"],
                row["summary"],
                score,
                row["turn_ts"],
                {"relevance": round(rel, 3), "recency": round(rec, 3), "salience": round(sal, 3)},
            )
        )
    episode_picks.sort(key=lambda pick: pick.score, reverse=True)
    selection.episodes = episode_picks[:top_k]
    return selection


HEADER = "【长期记忆】以下是关于用户和你们过往对话的记录。请自然地用上，不要逐条罗列，也不要说「根据记忆」之类的话。"
LOOP_HEADER = "【还没完成的事】用户提到过下面这些事。如果合适，可以主动问起进展："


def render(selection: Selection, *, max_chars: int = 600) -> str | None:
    """把选中的记忆渲染成一条 system 消息。超预算就砍掉分数最低的行。"""
    if selection.is_empty():
        return None

    lines: list[str] = []
    if selection.open_loops:
        lines.append(LOOP_HEADER)
        for pick in selection.open_loops:
            due = f"（{pick.due}）" if pick.due else ""
            lines.append(f"- {pick.text}{due}")
    if selection.core or selection.relevant or selection.episodes:
        lines.append(HEADER)
        for pick in [*selection.core, *selection.relevant]:
            lines.append(f"- {pick.text}（{pick.turn_ts[5:10]}）")
        for pick in selection.episodes:
            lines.append(f"- {pick.text}（{pick.turn_ts[5:10]}）")

    # 预算控制：先保证未闭合事件，再从后往前砍
    while lines and len("\n".join(lines)) > max_chars and len(lines) > 2:
        lines.pop()
    text = "\n".join(lines)
    return text if text.strip() else None
