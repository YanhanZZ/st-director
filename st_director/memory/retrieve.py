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

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .store import MemoryStore

CORE_KINDS = ("user_fact", "user_preference")


def _bigrams(text: str) -> set[str]:
    compact = "".join(str(text or "").split())
    if len(compact) < 2:
        return set(compact)
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def build_idf(texts: list[str]) -> dict[str, float]:
    """在当前记忆库上算字符二元组的 IDF。

    没有 IDF 的话，「用户喜欢咖啡」和「用户喜欢茶」共享的「用户/喜欢」这些高频片段
    会把不相关的两条拉到很高；有了 IDF，区分性片段（「咖啡」vs「茶」）权重才大。
    """
    document_frequency: Counter = Counter()
    for text in texts:
        for gram in _bigrams(text):
            document_frequency[gram] += 1
    total = len(texts) or 1
    return {
        gram: math.log((total + 1) / (count + 1)) + 1.0
        for gram, count in document_frequency.items()
    }


def relevance(query: str, text: str, idf: dict[str, float] | None = None) -> float:
    """字符二元组的（IDF 加权）Jaccard。中文不需要分词就能用，英文也够用。

    idf 为 None 时退回普通 Jaccard——单元测试和没有语料的场景用它。
    """
    q, t = _bigrams(query), _bigrams(text)
    if not q or not t:
        return 0.0
    if idf is None:
        return len(q & t) / len(q | t)
    shared = sum(idf.get(gram, 1.0) for gram in (q & t))
    total = sum(idf.get(gram, 1.0) for gram in (q | t))
    return shared / total if total else 0.0


def _parse_ts(value: str):
    """解析时间戳，统一成**带时区**的 UTC 时间。

    为什么必须统一：时间戳是拿来做时间衰减的，要和 `datetime.now(timezone.utc)`
    相减。库里可能混着几种格式——
    - `2026-12-07T08:10:31.797Z`（带 Z，正常路径）
    - `2026-12-08T00:00:00`（不带时区，导入角色卡之类会带进来）

    不带时区的那条解析出来是 naive，和 aware 的 now 相减会抛
    TypeError: can't subtract offset-naive and offset-aware datetimes。
    这里按 UTC 补上——**没时区信息时按 UTC 处理**比猜本地时间更稳，
    猜错了会让时间衰减算错，而衰减错了只是排序偏一点。
    """
    try:
        raw = str(value).replace("Z", "+00:00")
        parsed = datetime.fromisoformat(raw)
    except (AttributeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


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
    key: tuple | None = None  # 事实的 (kind, subject, object)，用来抓「同一件事不同措辞」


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


DEDUPE_THRESHOLD = 0.8


def _is_duplicate(pick: Pick, other: Pick) -> bool:
    """两条是不是在说同一件事。

    三种判据，从强到弱：
    1. (kind, subject, object) 完全相同——抽取器对同一件事换了谓语措辞
    2. 语句的二元组重合度 ≥ 0.8
    3. 一条是未闭合事件、另一条是事实，且事实的 object 出现在事件描述里
       （「完成项目整合」和「用户正在完成项目整合」是同一件事）
    """
    if pick.key is not None and other.key is not None and pick.key == other.key:
        return True
    if relevance(pick.text, other.text) >= DEDUPE_THRESHOLD:
        return True
    if pick.key is not None and other.kind == "open_loop":
        obj = str(pick.key[2] or "")
        if obj and (obj in other.text or other.text in obj or other.text in pick.text):
            return True
    if other.key is not None and pick.kind == "open_loop":
        obj = str(other.key[2] or "")
        if obj and (obj in pick.text or pick.text in obj or pick.text in other.text):
            return True
    return False


def _dedupe(candidates: list[Pick], kept: list[Pick], limit: int) -> list[Pick]:
    """丢掉和已选内容说的是同一件事的条目。

    抽取器对同一件事会给出措辞略有不同的几条（「用户正在完成这个项目整合」/
    「用户提到要完成项目整合」），入库时按 (kind, subject, predicate, object) 去重挡不住，
    结果同一条事实被注入三遍——既浪费预算，也让模型更容易照着啰嗦。
    """
    chosen = list(kept)
    result: list[Pick] = []
    for pick in candidates:
        if any(_is_duplicate(pick, other) for other in chosen):
            continue
        chosen.append(pick)
        result.append(pick)
        if len(result) >= limit:
            break
    return result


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
    profile_predicates: tuple[str, ...] = (),
    profile_facts: int = 5,
) -> Selection:
    """按四个信号挑记忆。weights = (语义相关, 时间衰减, 情感显著度)。

    核心档案分两块：
    - **身份档案**：predicate 命中 profile_predicates 的事实（职业 / 城市 / 年龄 / 家人…），
      每个 (subject, predicate) 取最新一条。「它记得我是谁」比「它记得我上次说了什么」更基础，
      而身份事实往往很旧——只按时间取最近 N 条永远轮不到它们。
    - **近期偏好**：其余 user_fact / user_preference，同样每个 (subject, predicate) 取最新一条。
    """
    now = now or datetime.now(timezone.utc)
    w_rel, w_rec, w_sal = weights
    selection = Selection()

    loops = store.list_open_loops("open", limit=open_loops)
    selection.open_loops = [
        Pick("open_loop", row["id"], row["intent"], 1.0, row["turn_ts"], {"boost": "open_loop"}, row["due"])
        for row in loops
    ]

    facts = store.list_facts(limit=500, include_retracted=False)
    episodes = store.list_episodes(limit=500)
    idf = build_idf([row["statement"] for row in facts] + [row["summary"] for row in episodes])

    scored: list[Pick] = []
    for row in facts:
        rel = relevance(query, row["statement"], idf)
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
                key=(row["kind"], row["subject"], row["object"]),
            )
        )

    def latest_per_key(rows: list[dict]) -> list[dict]:
        """每个 (subject, predicate) 只留最新的一条，避免同一个属性注入好几遍。"""
        newest: dict[tuple[str, str], dict] = {}
        for row in rows:
            key = (row["subject"], row["predicate"])
            current = newest.get(key)
            if current is None or row["turn_ts"] > current["turn_ts"]:
                newest[key] = row
        return sorted(newest.values(), key=lambda row: row["turn_ts"], reverse=True)

    core_rows = [row for row in facts if row["kind"] in CORE_KINDS]
    profile_rows = [
        row
        for row in core_rows
        if profile_predicates and any(keyword and keyword in row["predicate"] for keyword in profile_predicates)
    ]
    profile = latest_per_key(profile_rows)[:profile_facts] if profile_predicates else []
    profile_ids = {row["id"] for row in profile}
    recent = [row for row in latest_per_key(core_rows) if row["id"] not in profile_ids][:core_facts]

    by_id = {pick.id: pick for pick in scored}
    selection.core = [by_id[row["id"]] for row in [*profile, *recent] if row["id"] in by_id]
    for pick in selection.core:
        pick.parts["boost"] = "profile" if pick.id in profile_ids else "recent"

    core_ids = {pick.id for pick in selection.core}
    rest = [pick for pick in scored if pick.id not in core_ids and pick.score >= min_score]
    rest.sort(key=lambda pick: pick.score, reverse=True)
    selection.core = _dedupe(selection.core, selection.open_loops, len(selection.core))
    selection.relevant = _dedupe(rest[: top_k * 3], [*selection.open_loops, *selection.core], top_k)

    episode_picks: list[Pick] = []
    for row in episodes:
        rel = relevance(query, row["summary"], idf)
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
    selection.episodes = _dedupe(
        episode_picks[: top_k * 3],
        [*selection.open_loops, *selection.core, *selection.relevant],
        top_k,
    )
    return selection


HEADER = (
    "【长期记忆】以下是关于**对方**（正在和你聊天的那个人）的记录，不是关于你自己的。\n"
    "你是角色本身，请始终以角色身份说话，绝不能说「我是用户」「我就是你」之类的话。\n"
    "请自然地用上这些信息，不要逐条罗列，也不要说「根据记忆」之类的话。\n"
    "带日期的记录是**当时**的情况，可能已经过去：除非对方主动提起，不要假设它现在还成立，"
    "也不要拿它当话题开头。"
)
LOOP_HEADER = "【还没完成的事】对方提到过下面这些事。如果合适，可以主动问起进展："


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
