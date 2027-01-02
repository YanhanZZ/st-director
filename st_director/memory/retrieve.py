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
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from .store import MemoryStore

CORE_KINDS = ("user_fact", "user_preference")

# Adaptive RAG：纯寒暄短句不需要向量/事件召回，只保留核心档案和未闭合事件即可
_ADAPTIVE_GREETING_RE = re.compile(
    r"^(你好|嗨|哈喽|哈啰|hi|hello|在吗|在么|早|早安|晚安|嗯+|哦+|哈+|嘿+|嘿嘿|好的|好呀|好哒|行|ok|拜拜|再见)"
    r"[呀啊呢吧啦嘛噢喔咯]*[\s~!！。.？?]*$",
    re.IGNORECASE,
)

# 上下文指代补全：当前话含代词或追问词时，从前 1-2 轮用户发言里补全检索主题（不看助手回复）
_ANAPHORA_RE = re.compile(
    r"(他|她|它|他们|她们|这件事|那件事|这事|那事|那个|这个|上次|之前|刚才|那次|后来|进展|搞定了|办完了|怎么样了|好点了吗|还行吗)"
)
# 双时态回溯意图：询问过去/曾经/变化前的情况时，额外召回已演进（superseded）的历史事实
_RETROSPECTIVE_RE = re.compile(
    r"(以前|之前|曾经|过去|原来|原本|原先|起初|最早|从前|换工作前|搬家前|转行前|改行前|以前做|以前住|以前喜欢|"
    r"什么时候换|什么时候搬|变过|历史|used\s+to|previously|formerly|before\s+i\s+moved)",
    re.IGNORECASE,
)
_GENERIC_ENTITIES = frozenset(
    {"用户", "助手", "对方", "自己", "我", "你", "他", "她", "它", "东西", "事情", "工作", "生活", "最近", "今天", "明天"}
)


def is_retrospective_query(query: str) -> bool:
    """判断用户是否在回溯过去或询问事实变化（触发双时态历史演进召回）。"""
    return bool(_RETROSPECTIVE_RE.search(str(query or "")))


def should_skip_retrieval(query: str, intent: str | None = None) -> bool:
    """Adaptive RAG：判断这一轮是否纯寒暄短句，从而跳过向量检索 / 事件召回 / 重排。"""
    text = str(query or "").strip()
    if not text:
        return True
    if _ADAPTIVE_GREETING_RE.match(text):
        return True
    if intent == "闲聊" and len(text) <= 4 and "?" not in text and "？" not in text:
        return True
    return False


def contextualize_query(
    messages: list,
    *,
    max_prev_user_turns: int = 2,
    max_context_chars: int = 80,
) -> str:
    """对话指代补全：当前轮含指代/追问且前文有用户消息时，拼接前 1-2 轮用户文本辅助检索。

    **严格只看 user 消息，不看 assistant 消息**，延续项目「防幻觉自强化」铁律。
    """
    from .extract import content_to_text

    user_texts: list[str] = []
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            text = content_to_text(msg.get("content")).strip()
            if text:
                user_texts.append(text)
    if not user_texts:
        return ""
    current = user_texts[-1]
    if len(user_texts) == 1:
        return current
    if should_skip_retrieval(current):
        return current

    needs_context = bool(_ANAPHORA_RE.search(current)) or len(current) <= 8
    if not needs_context:
        return current

    prev_snippets: list[str] = []
    budget = max_context_chars
    for prev in reversed(user_texts[:-1]):
        if len(prev_snippets) >= max_prev_user_turns or budget <= 0:
            break
        if should_skip_retrieval(prev):
            continue
        snippet = prev[:budget]
        prev_snippets.append(snippet)
        budget -= len(snippet) + 1
    if not prev_snippets:
        return current
    prev_snippets.reverse()
    return f"{current} {' '.join(prev_snippets)}"


def _valid_entity(value: str) -> str | None:
    text = "".join(str(value or "").split()).strip("《》「」『』“”\"'()（） 。，！!？?")
    if len(text) < 2 or len(text) > 20:
        return None
    if text in _GENERIC_ENTITIES:
        return None
    return text


def _apply_graph_expansion(
    query: str,
    facts: list[dict],
    fact_picks: list[Pick],
    episode_picks: list[Pick],
    *,
    min_score: float,
    graph_boost: float,
) -> int:
    """轻量 1-Hop 实体图扩展：直接利用 SQLite facts 的 (subject, predicate, object) 三元组。

    若查询或第一阶段命中的事实提到实体 E（如「豆豆」），自动沿三元组向 E 的一跳关联事实
    与提及 E 的事件卡片注入有界加分，零外部依赖。返回获得图扩展加分的条目数。
    """
    if graph_boost <= 0 or not facts:
        return 0

    fact_entities: dict[int, set[str]] = {}
    adjacency: dict[str, set[str]] = {}
    all_entities: set[str] = set()

    for row in facts:
        ents: set[str] = set()
        s_ent = _valid_entity(row.get("subject", ""))
        o_ent = _valid_entity(row.get("object", ""))
        if s_ent:
            ents.add(s_ent)
        if o_ent:
            ents.add(o_ent)
        if ents:
            fact_entities[int(row["id"])] = ents
            all_entities.update(ents)
        if s_ent and o_ent and s_ent != o_ent:
            adjacency.setdefault(s_ent, set()).add(o_ent)
            adjacency.setdefault(o_ent, set()).add(s_ent)

    if not all_entities:
        return 0

    # 种子实体：直接出现在查询中的实体 + 第一阶段真正语义/字面命中的事实中的实体
    # 不能拿纯靠 recency/salience 过 min_score 的零相关事实当种子，否则无关实体会扩散
    seed_entities: set[str] = {ent for ent in all_entities if ent in query}
    for pick in fact_picks:
        if pick.parts.get("relevance", 0.0) >= 0.15:
            seed_entities.update(fact_entities.get(pick.id, ()))

    if not seed_entities:
        return 0

    expanded_entities: set[str] = set(seed_entities)
    for ent in seed_entities:
        expanded_entities.update(adjacency.get(ent, ()))

    hits = 0
    for pick in fact_picks:
        ents = fact_entities.get(pick.id)
        if not ents:
            continue
        matched = sorted(ents & expanded_entities)
        if not matched:
            continue
        # 已经靠字面/向量高分命中的条目不必重复强加，重点拉起一跳关联但字面弱的条目
        if pick.parts.get("relevance", 0.0) < 0.15:
            pick.score += graph_boost
            pick.parts["graph_hop"] = matched[0]
            hits += 1

    for pick in episode_picks:
        if pick.parts.get("relevance", 0.0) >= 0.15:
            continue
        matched = [ent for ent in sorted(expanded_entities) if ent in pick.text]
        if matched:
            pick.score += graph_boost
            pick.parts["graph_hop"] = matched[0]
            hits += 1

    return hits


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
    history: list[Pick] = field(default_factory=list)
    adaptive_skipped: bool = False
    reranked: bool = False
    graph_hits: int = 0

    def everything(self) -> list[Pick]:
        return [*self.open_loops, *self.core, *self.relevant, *self.episodes, *self.history]

    def is_empty(self) -> bool:
        return not self.everything()

    def as_note(self) -> dict:
        """写进轨迹日志的注入摘要，后面算「记忆命中率」要用。"""
        note: dict = {
            "open_loops": [p.id for p in self.open_loops],
            "core": [p.id for p in self.core],
            "relevant": [p.id for p in self.relevant],
            "episodes": [p.id for p in self.episodes],
        }
        if self.history:
            note["history"] = [p.id for p in self.history]
        if self.adaptive_skipped:
            note["adaptive_skipped"] = True
        if self.reranked:
            note["reranked"] = True
        if self.graph_hits:
            note["graph_hits"] = self.graph_hits
        return note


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


# 向量余弦和字面 Jaccard 的量纲差很多，直接加权会让向量彻底压过字面。
# 实测（bge-m3，评估集）：
#   字面 Jaccard：97% 的对是 0，最大 0.54
#   向量余弦：    中位 0.49，相关对中位 0.71，无关对 p90 0.57
# 所以把余弦**重标定**到字面的量纲：
#   0.40 以下 -> 0（够不着，视为不相关）
#   0.40~0.72 -> 线性映射到 0~0.55（相关对的中位落在 0.55 附近）
# 上界取 0.55 而不是 1.0，是为了让「相关但字面为零」的对拿到 0.4 左右的分，
# 刚好够过 min_score 又不至于压过字面强匹配的 0.54。
# 事件卡片（episodes）的向量门槛。
#
# 为什么单独设门槛：episodes 的陈述是「用户说X了」「用户提到X」——**句式高度雷同**，
# bge-m3 会把「用户说」这部分当成主要相似信号，于是
# 「用户说面试很紧张」和「用户说和老板吵架了」都很像。
#
# 实测（查询「我工作上出了点问题」）：
#   命中 用户说和老板吵架了    原始余弦 0.712
#   噪声 用户说今天加班到十点  原始余弦 0.685
#   噪声 用户说面试很紧张      原始余弦 0.664
#
# facts 那边没这个问题——「用户喜欢手冲咖啡」这种陈述里「用户」只是主语，
# 不构成主要相似信号。所以只有 episodes 需要门槛。
#
# 0.65 卡在命中(0.712)和噪声(0.685)之间。
EPISODE_VECTOR_FLOOR = 0.70
DEFAULT_EPISODE_VECTOR_FLOOR = 0.70

VECTOR_FLOOR = 0.40
VECTOR_CEIL = 0.72
VECTOR_TARGET = 0.55


def normalize_vector_score(cosine: float) -> float:
    """把余弦相似度重标定到字面 Jaccard 的量纲。

    相关对和无关对的余弦**有重叠**（相关对最低 0.504，无关对最高 0.716），
    所以纯向量阈值分不开——这也是必须和字面混的原因。
    重标定只是让两个信号能放在同一个式子里加权，不改变「相关」这个判断。
    """
    if cosine <= VECTOR_FLOOR:
        return 0.0
    if cosine >= VECTOR_CEIL:
        return VECTOR_TARGET
    span = VECTOR_CEIL - VECTOR_FLOOR
    return VECTOR_TARGET * (cosine - VECTOR_FLOOR) / span


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(value).strip())
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def is_stale_open_loop(row: dict, ref_day: date, max_stale_days: int) -> bool:
    """判断一条未闭合待办是否已超期/陈旧过久，避免反复在每轮对话里硬塞过时事项。"""
    if max_stale_days <= 0:
        return False
    due_date = _parse_iso_date(row.get("due"))
    if due_date is not None:
        return (ref_day - due_date).days >= max_stale_days
    created_date = _parse_iso_date(row.get("turn_ts") or row.get("created_at"))
    if created_date is not None:
        return (ref_day - created_date).days >= max_stale_days
    return False


def select(
    store: MemoryStore,
    query: str,
    *,
    now: datetime | None = None,
    core_facts: int = 3,
    top_k: int = 5,
    open_loops: int = 3,
    open_loop_max_stale_days: int = 0,
    half_life_days: float = 30.0,
    min_score: float = 0.15,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    profile_predicates: tuple[str, ...] = (),
    profile_facts: int = 5,
    vector_scores: dict[tuple[str, int], float] | None = None,
    embedding_weight: float = 0.5,
    scope: str = "",
    strict_scope: bool = False,
    adaptive_rag: bool = False,
    intent: str | None = None,
    graph_expand: bool = False,
    graph_boost: float = 0.25,
    rerank_fn=None,
    rerank_top_n: int = 15,
    rerank_weight: float = 0.6,
    rerank_min_score: float = 0.0,
    include_history: bool | None = None,
    history_limit: int = 3,
) -> Selection:
    """按四个信号挑记忆。weights = (语义相关, 时间衰减, 情感显著度)。

    **混合召回**：`vector_scores` 是向量相似度（key 是 ("fact", id) / ("episode", id)）。
    给了它就把「语义相关」这一项换成字面和向量的加权平均——
    字面抓得住的（用户说的原话和记忆几乎一样）不会被向量拖偏，
    字面抓不住的（「睡不好」↔「失眠」）能被向量捞回来。

    权重：`embedding_weight` 是向量在「语义相关」这一项里占的比例，
    1.0 = 只用向量，0.0 = 只用字面（等于现在的行为）。

    **不给 `vector_scores` 就完全退回字面**——向量是增强，不是依赖。

    ### 实测取舍（bge-m3，评估集 18 个查询）

    | embedding_weight | 召回 | 噪声 | 平均注入字符 |
    |---|---|---|---|
    | 0.0（纯字面） | 0.81 | 1 | 479 |
    | **0.3** | **0.905** | 11 | 492 |
    | 0.5 | 0.905 | 29 | — |

    噪声看着涨了，但**注入字符几乎没变**（479 → 492）——因为核心档案是
    无条件注入的，不受 top_k 影响，检索驱动的条目挤不掉它。
    召回 +14 个点、只多 13 个字符，这个取舍划算。

    试过但**没用**的两条路（都写在 docs/eval.md 里）：
    - 乘性加成（字面 * (1+向量)）：召回反而掉到 0.52
    - 剥掉「用户说」这个句式壳再 embedding：噪声没降（29 → 32）

    **不给 `vector_scores` 就完全退回字面**——向量是增强，不是依赖。

    核心档案分两块：
    - **身份档案**：predicate 命中 profile_predicates 的事实（职业 / 城市 / 年龄 / 家人…），
      每个 (subject, predicate) 取最新一条。「它记得我是谁」比「它记得我上次说了什么」更基础，
      而身份事实往往很旧——只按时间取最近 N 条永远轮不到它们。
    - **近期偏好**：其余 user_fact / user_preference，同样每个 (subject, predicate) 取最新一条。
    """
    now = now or datetime.now(timezone.utc)
    w_rel, w_rec, w_sal = weights
    selection = Selection()

    if open_loops > 0:
        fetch_limit = max(open_loops * 3, 20) if open_loop_max_stale_days > 0 else open_loops
        raw_loops = store.list_open_loops("open", limit=fetch_limit, scope=scope)
        if open_loop_max_stale_days > 0:
            ref_day = now.date()
            loops = [
                row
                for row in raw_loops
                if not is_stale_open_loop(row, ref_day, open_loop_max_stale_days)
            ][:open_loops]
        else:
            loops = raw_loops[:open_loops]
    else:
        loops = []
    selection.open_loops = [
        Pick("open_loop", row["id"], row["intent"], 1.0, row["turn_ts"], {"boost": "open_loop"}, row["due"])
        for row in loops
    ]

    facts = store.list_facts(limit=500, include_retracted=False, scope=scope, strict_scope=strict_scope)
    episodes = store.list_episodes(limit=500, scope=scope)
    idf = build_idf([row["statement"] for row in facts] + [row["summary"] for row in episodes])

    def _relevance(key: tuple[str, int], lexical: float) -> float:
        """字面和向量的混合相关度：**加权平均**。

        向量分数是**已经重标定到字面量纲**的（见 normalize_vector_score），
        所以两个信号能放在同一个式子里。

        没有向量时就是纯字面——和引入向量之前完全一样。

        ### 为什么是加权平均（试过别的）

        - **乘性加成**（字面 * (1 + 向量*w)）：召回反而掉到 0.52。
          字面为 0 时乘性加成也救不回来，得单独开一条路，逻辑更复杂还没更好。
        - **剥掉「用户说」这个句式壳再 embedding**：噪声没降（29 -> 32）。
          根因假设不成立。

        加权平均的问题是噪声会涨，但**注入预算几乎不变**——核心档案是无条件注入的，
        不受 top_k 影响，检索驱动的条目挤不掉它。实测 w=0.3：
        召回 0.81 -> 0.905，噪声 1 -> 6，注入字符 479 -> 487。这个取舍划算。
        """
        if not vector_scores:
            return lexical
        vector = vector_scores.get(key)
        if vector is None:
            return lexical
        return (1.0 - embedding_weight) * lexical + embedding_weight * vector

    scored: list[Pick] = []
    for row in facts:
        rel = _relevance(("fact", row["id"]), relevance(query, row["statement"], idf))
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
                {
                    "relevance": round(rel, 3),
                    "recency": round(rec, 3),
                    "salience": round(sal, 3),
                    "lexical": round(relevance(query, row["statement"], idf), 3),
                    "vector": round(vector_scores.get(("fact", row["id"]), 0.0), 3) if vector_scores else None,
                },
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
    selection.core = _dedupe(selection.core, selection.open_loops, len(selection.core))

    if adaptive_rag and should_skip_retrieval(query, intent=intent):
        selection.adaptive_skipped = True
        return selection

    all_non_core = [pick for pick in scored if pick.id not in core_ids]

    all_episode_picks: list[Pick] = []
    for row in episodes:
        rel = _relevance(("episode", row["id"]), relevance(query, row["summary"], idf))
        rec = recency(row["turn_ts"], now, half_life_days)
        sal = abs(float(row["valence"]))
        score = w_rel * rel + w_rec * rec + w_sal * sal
        all_episode_picks.append(
            Pick(
                "episode",
                row["id"],
                row["summary"],
                score,
                row["turn_ts"],
                {
                    "relevance": round(rel, 3),
                    "recency": round(rec, 3),
                    "salience": round(sal, 3),
                    "lexical": round(relevance(query, row["summary"], idf), 3),
                    "vector": round(vector_scores.get(("episode", row["id"]), 0.0), 3) if vector_scores else None,
                },
            )
        )

    if graph_expand:
        selection.graph_hits = _apply_graph_expansion(
            query,
            facts,
            all_non_core,
            all_episode_picks,
            min_score=min_score,
            graph_boost=graph_boost,
        )

    all_non_core.sort(key=lambda pick: pick.score, reverse=True)
    all_episode_picks.sort(key=lambda pick: pick.score, reverse=True)

    # 二阶段 System-1 Rerank：对第一阶段候选池统一打分精排；失败或返回空时无缝退回第一阶段
    if rerank_fn is not None and (all_non_core or all_episode_picks):
        per_bucket = max(top_k * 2, (rerank_top_n + 1) // 2)
        pool: list[Pick] = [*all_non_core[:per_bucket], *all_episode_picks[:per_bucket]]
        pool.sort(key=lambda pick: pick.score, reverse=True)
        pool = pool[: max(1, rerank_top_n)]
        try:
            rerank_map = rerank_fn(query, [pick.text for pick in pool]) or {}
        except Exception:
            rerank_map = {}
        if rerank_map:
            selection.reranked = True
            w_rr = min(1.0, max(0.0, float(rerank_weight)))
            for idx, pick in enumerate(pool):
                if idx not in rerank_map:
                    continue
                r_score = float(rerank_map[idx])
                pick.parts["rerank"] = round(r_score, 3)
                pick.parts["stage1_score"] = round(pick.score, 3)
                pick.score = (1.0 - w_rr) * pick.score + w_rr * r_score
            all_non_core = [
                p
                for p in all_non_core
                if p.score >= min_score
                and (rerank_min_score <= 0.0 or p.parts.get("rerank", 1.0) >= rerank_min_score)
            ]
            all_episode_picks = [
                p
                for p in all_episode_picks
                if p.score >= min_score
                and (rerank_min_score <= 0.0 or p.parts.get("rerank", 1.0) >= rerank_min_score)
            ]
            all_non_core.sort(key=lambda pick: pick.score, reverse=True)
            all_episode_picks.sort(key=lambda pick: pick.score, reverse=True)
        else:
            all_non_core = [p for p in all_non_core if p.score >= min_score]
            all_episode_picks = [p for p in all_episode_picks if p.score >= min_score]
    else:
        all_non_core = [p for p in all_non_core if p.score >= min_score]
        all_episode_picks = [p for p in all_episode_picks if p.score >= min_score]

    selection.relevant = _dedupe(all_non_core[: top_k * 3], [*selection.open_loops, *selection.core], top_k)
    selection.episodes = _dedupe(
        all_episode_picks[: top_k * 3],
        [*selection.open_loops, *selection.core, *selection.relevant],
        top_k,
    )

    # 双时态回溯：用户询问「以前/曾经/之前」时，召回已演进（superseded）的历史事实供时间线回答
    want_history = is_retrospective_query(query) if include_history is None else bool(include_history)
    if want_history and history_limit > 0:
        superseded = store.list_superseded_facts(limit=100, scope=scope, strict_scope=strict_scope)
        hist_picks: list[Pick] = []
        for row in superseded:
            base_text = str(row.get("statement") or "")
            if not base_text:
                continue
            pred = str(row.get("predicate") or "")
            rel_stmt = relevance(query, base_text, idf)
            rel_pred = 0.35 if (pred and pred in query) else 0.0
            rel = max(rel_stmt, rel_pred)
            # 历史查询时哪怕是宽泛回溯（「我以前有哪些变化」）也能召回最近演进记录，但有相关词的排最前
            score = rel + 0.1 * float(row.get("confidence") or 0.5)
            v_from = str(row.get("valid_from") or row.get("turn_ts") or "")[:10]
            v_until = str(row.get("valid_until") or "")[:10]
            span = f"{v_from} ~ {v_until}" if (v_from and v_until) else (v_until or v_from)
            replaced = str(row.get("superseded_statement") or "").strip()
            suffix = f"（{span}，后变更为：{replaced}）" if replaced else (f"（{span}）" if span else "")
            hist_picks.append(
                Pick(
                    "history",
                    int(row["id"]),
                    f"{base_text}{suffix}",
                    score,
                    str(row.get("valid_until") or row.get("turn_ts") or ""),
                    {"relevance": round(rel, 3), "valid_from": v_from, "valid_until": v_until},
                )
            )
        hist_picks.sort(key=lambda p: (p.score, p.turn_ts), reverse=True)
        selection.history = hist_picks[: max(1, int(history_limit))]

    return selection


HEADER = (
    "【长期记忆】以下是关于**对方**（正在和你聊天的那个人）的记录，不是关于你自己的。\n"
    "你是角色本身，请始终以角色身份说话，绝不能说「我是用户」「我就是你」之类的话。\n"
    "请自然地用上这些信息，不要逐条罗列，也不要说「根据记忆」之类的话。\n"
    "带日期的记录是**当时**的情况，可能已经过去：除非对方主动提起，不要假设它现在还成立，"
    "也不要拿它当话题开头。"
)
LOOP_HEADER = "【还没完成的事】对方提到过下面这些事。如果合适，可以主动问起进展："
HISTORY_HEADER = "【历史演进】以下是对方过去曾经成立、后来已变更的记录（仅在聊到过去或变化时参考）："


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
    if selection.history:
        lines.append(HISTORY_HEADER)
        for pick in selection.history:
            lines.append(f"- {pick.text}")

    # 预算控制：先保证未闭合事件，再从后往前砍
    while lines and len("\n".join(lines)) > max_chars and len(lines) > 2:
        lines.pop()
    text = "\n".join(lines)
    return text if text.strip() else None

def vector_scores_for(
    store: MemoryStore,
    query: str,
    config,
    *,
    model: str | None = None,
    status: dict | None = None,
) -> dict[tuple[str, int], float]:
    """算查询向量、和记忆向量比一遍，返回重标定后的分数。

    返回空 dict 表示「这轮没有向量可用」——调用方照常退回纯字面。
    若传入 `status` 字典，写入可观测状态（`disabled` / `no_vectors` / `ok` / `fallback` 及 `reason`），
    方便轨迹日志与诊断面板显式标出「向量降级」。

    失败一律降级，不抛异常：向量是增强，不是依赖。
    模型没装、没起来、离线、维度对不上——都退回字面。
    """
    if config is None or not getattr(config, "embedding_enabled", False):
        if status is not None:
            status["state"] = "disabled"
        return {}
    name = model or getattr(config, "embedding_model", "") or ""
    if not name:
        if status is not None:
            status["state"] = "disabled"
        return {}
    try:
        from ..embedding import cosine, embed_texts, load_vectors

        stored = load_vectors(store, name)
        if not stored:
            # 记忆还没向量化——检索路径不负责算记忆向量（那是入库时的事）
            if status is not None:
                status.update({"state": "no_vectors", "model": name})
            return {}

        query_timeout = getattr(config, "embedding_query_timeout_s", None)
        query_vector = embed_texts(config, [query], model=name, timeout=query_timeout)[0]
        dim = len(query_vector)
        out: dict[tuple[str, int], float] = {}
        for key, vector in stored.items():
            if len(vector) != dim:
                continue  # 换过模型，旧维度对不上
            raw = cosine(query_vector, vector)
            floor = getattr(config, "embedding_episode_floor", DEFAULT_EPISODE_VECTOR_FLOOR)
            if key[0] == "episode" and raw < floor:
                continue  # 事件卡片的门槛：挡住「句式像、内容不像」的
            out[key] = normalize_vector_score(raw)
        if status is not None:
            status.update({"state": "ok", "model": name, "stored": len(stored), "hits": len(out)})
        return out
    except Exception as err:
        # 向量不可用就退回字面——不能让检索整个挂掉，但记下明确降级原因供可观测性展示
        if status is not None:
            status.update(
                {
                    "state": "fallback",
                    "fallback": True,
                    "model": name,
                    "reason": f"{type(err).__name__}: {str(err)[:160]}",
                }
            )
        return {}
