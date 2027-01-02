"""后台离线记忆整理 ReAct Agent：盘点健康度、合并重复事实、闭合过期/已完成待办、裁决明确冲突与提炼稳定偏好。

## 为什么把 ReAct 放在「离线整理」而不是线上热路径

1. **零首字延迟开销**：完全脱离 SillyTavern 对话热路径，不影响角色流式回复。
2. **零角色出戏风险**：角色卡看不到任何整理工具，所有动作只在 SQLite 记忆库内执行。
3. **有界、可审计、可逆**：
   - 硬限制步数（`max_steps`）与写操作上限（`max_actions`）；
   - 所有写操作只做可逆状态变更（`retract` / `close` / `adjudicate` / 带证据 `episode_id` 的晋升），绝不物理删行；
   - 支持 `--dry-run` 预演与 `--rule-only` 零模型确定性整理，单测和 CI 可 100% 离线复现。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from ..upstream import open_structured_upstream, open_upstream, resolve_model
from .extract import (
    _extract_json_object,
    _extract_loop_core,
    _is_ai_identity,
    _topic_matches,
    clip,
    detect_closed_loops,
    is_completed_text,
)
from .guards import (
    META_QUESTION_PREDICATES,
    OPEN_LOOP_QUESTION_MARKERS,
    RP_GAG_INTENTS,
    SPEECH_ACT_PREDICATES,
    TRANSIENT_ACTION_PREDICATES,
    _EPISODE_QUESTION_SPEECH_ACT_RE,
    _EPISODE_UTILITY_RE,
    normalize as guard_normalize,
    object_is_unusable,
)
from .store import MemoryStore, normalize, normalize_episode_summary

MAX_OBSERVATION_CHARS = 2400
_PROMOTABLE_KINDS = ("user_fact", "user_preference")

# ReAct 离线整理单步输出 JSON Schema（严格枚举工具名，防止小模型编造不存在的工具）
CONSOLIDATE_REACT_JSON_SCHEMA: dict = {
    "name": "memory_consolidate_step",
    "strict": False,
    "schema": {
        "type": "object",
        "required": ["thought", "action", "args"],
        "properties": {
            "thought": {"type": "string"},
            "action": {
                "type": "string",
                "enum": [
                    "inspect_health",
                    "list_facts",
                    "list_episodes",
                    "list_open_loops",
                    "list_conflicts",
                    "find_duplicate_facts",
                    "find_duplicate_episodes",
                    "find_stale_loops",
                    "retract_duplicate_fact",
                    "retract_noise_fact",
                    "archive_duplicate_episode",
                    "archive_noise_episode",
                    "close_open_loop",
                    "adjudicate_conflict",
                    "promote_fact",
                    "finish",
                ],
            },
            "args": {"type": "object"},
        },
    },
}

REACT_SYSTEM_PROMPT = """你是离线记忆整理代理（Memory Consolidation Agent）。
你的职责是在后台检查并整理长期记忆库，让记忆保持准确、去重、无过期噪音。

## 原则（必须严格遵守）
1. **保守优先**：没有充分证据时，宁可不改也不要乱猜。
2. **禁止编造**：晋升新事实时，必须引用记忆库里真实存在的 `evidence_episode_ids`，且内容必须能在这些事件中找到依据。
3. **只做有意义的整理**：
   - 合并语义重复的活跃事实（保留信息更完整/更新的一条，撤回冗余的一条）；
   - 闭合已在后续事件中明确完成或取消的待办（`open_loops`）；
   - 仅当冲突双方有清晰时间演进或明确证据时才调用 `adjudicate_conflict`，拿不准的留给人工面板裁决。
4. **尽快收敛**：检查完待处理项后立刻调用 `finish` 汇报总结，不要重复调用相同工具。

## 可用工具（每步只能调用一个）
- `inspect_health()`：查看当前记忆库统计与待处理问题概览。
- `list_facts(kind="", limit=40)`：列出活跃事实。
- `list_episodes(limit=40)`：列出近期事件卡片。
- `list_open_loops(status="open", limit=30)`：列出未闭合待办。
- `list_conflicts(limit=20)`：列出未解决冲突。
- `find_duplicate_facts(threshold=0.65)`：扫描疑似重复事实对。
- `find_duplicate_episodes(threshold=0.75, max_day_gap=2)`：扫描相近日期内重复或近重复的事件卡片。
- `find_stale_loops(stale_days=14)`：扫描超期或已在事件中完成的待办。
- `retract_duplicate_fact(keep_id, drop_id, reason)`：保留 `keep_id`，将冗余的 `drop_id` 标记为撤回。
- `archive_duplicate_episode(keep_id, drop_id, reason)`：保留 `keep_id`，将冗余事件 `drop_id` 标记为归档（可逆）。
- `close_open_loop(loop_id, status, reason)`：闭合待办，`status` 只能是 `"done"` 或 `"dropped"`。
- `adjudicate_conflict(conflict_id, decision, reason)`：裁决冲突，`decision` 只能是 `"trust_a"` / `"trust_b"` / `"keep_both"` / `"drop_both"`。
- `promote_fact(kind, subject, predicate, obj, statement, evidence_episode_ids, reason)`：从多条真实事件提炼一条稳定事实（`kind` 仅限 `"user_fact"` 或 `"user_preference"`）。
- `finish(summary)`：结束整理并输出简洁中文总结。

## 输出格式（严格只输出一个 JSON 对象，不要输出任何额外文字）
{"thought": "简短分析当前观察与下一步理由", "action": "工具名", "args": {}}"""


@dataclass
class ReActStep:
    step: int
    thought: str
    action: str
    args: dict = field(default_factory=dict)
    observation: dict = field(default_factory=dict)
    mutated: bool = False

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "thought": self.thought,
            "action": self.action,
            "args": self.args,
            "observation": self.observation,
            "mutated": self.mutated,
        }


@dataclass
class ConsolidationAction:
    kind: str  # retract_duplicate | close_loop | adjudicate_conflict | promote_fact
    target_id: int | None
    detail: str
    applied: bool
    dry_run: bool

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target_id": self.target_id,
            "detail": self.detail,
            "applied": self.applied,
            "dry_run": self.dry_run,
        }


@dataclass
class ConsolidationReport:
    mode: str  # rule | react | hybrid
    dry_run: bool
    scope: str
    health_before: dict
    health_after: dict
    steps: list[ReActStep] = field(default_factory=list)
    actions: list[ConsolidationAction] = field(default_factory=list)
    summary: str = ""
    stopped_reason: str = "finished"
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "dry_run": self.dry_run,
            "scope": self.scope,
            "stopped_reason": self.stopped_reason,
            "summary": self.summary,
            "health_before": self.health_before,
            "health_after": self.health_after,
            "actions_count": len(self.actions),
            "actions": [a.as_dict() for a in self.actions],
            "steps_count": len(self.steps),
            "steps": [s.as_dict() for s in self.steps],
            "warnings": list(self.warnings),
        }

    def render(self) -> str:
        prefix = "[DRY-RUN] " if self.dry_run else ""
        lines = [
            f"{prefix}记忆整理完成（mode={self.mode}, stopped={self.stopped_reason}, scope={self.scope or '*'}）",
            f"  整理前：活跃事实 {self.health_before.get('active_facts', 0)} · "
            f"事件 {self.health_before.get('episodes', 0)} · "
            f"待办 {self.health_before.get('open_loops', 0)} · "
            f"未决冲突 {self.health_before.get('unresolved_conflicts', 0)} · "
            f"重复事实 {self.health_before.get('duplicate_pairs', 0)} · "
            f"重复事件 {self.health_before.get('duplicate_episodes', 0)} · "
            f"待清理待办 {self.health_before.get('stale_loops', 0)}",
            f"  整理后：活跃事实 {self.health_after.get('active_facts', 0)} · "
            f"事件 {self.health_after.get('episodes', 0)} · "
            f"待办 {self.health_after.get('open_loops', 0)} · "
            f"未决冲突 {self.health_after.get('unresolved_conflicts', 0)}",
        ]
        if self.actions:
            lines.append(f"  动作（{len(self.actions)} 项）：")
            for act in self.actions:
                tag = "计划" if act.dry_run else ("已执行" if act.applied else "跳过")
                lines.append(f"    - [{tag}] {act.kind}: {act.detail}")
        else:
            lines.append("  动作：无需要修改的条目")
        if self.summary:
            lines.append(f"  总结：{self.summary}")
        if self.warnings:
            lines.append(f"  警告：{'；'.join(self.warnings[:5])}")
        return "\n".join(lines)


# ---------- 确定性健康诊断与相似度工具 ----------


def _clean_text(text: str) -> str:
    return re.sub(r"[\s，,。！？!?、：:；;\"'“”‘’()（）《》「」]", "", str(text or "")).lower()


def _char_bigrams(text: str) -> set[str]:
    cleaned = _clean_text(text)
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


# 否定/反向极性词：避免把「喜欢牛奶」与「不喜欢牛奶」、「有喝奶茶」与「还没有喝奶茶」误判为重复条目。
# 排除「不错 / 不少 / 不过 / 不同 / 不管 / 不用 / 不必 / 不怕 / 不止 / 不仅 / 不论」等非否定语义词。
_NEGATION_RE = re.compile(
    r"(?:还没有|还没|没有|没(?:去|喝|吃|做|睡|看|玩|买|找|画|写|忘|有|来|能|完|到|中|过|用)|"
    r"不喜欢|不爱|不想|不要|不再|不是|不能|不会|不去|不喝|不吃|讨厌|厌恶|反感|戒了|戒掉|取消|放弃|"
    r"不(?![错少仅只过同管论用着必怕够算]))"
)


def _has_negation(text: str | None) -> bool:
    return bool(_NEGATION_RE.search(str(text or "")))


def _polarity_conflicts(text_a: str | None, text_b: str | None) -> bool:
    """两条文本一正一反（一方含否定词、另一方不含）时返回 True，禁止当作重复合并。"""
    return _has_negation(text_a) != _has_negation(text_b)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    raw = str(value).strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def find_duplicate_facts(
    store: MemoryStore,
    *,
    threshold: float = 0.65,
    scope: str = "",
    limit: int = 30,
) -> list[dict]:
    """扫描疑似重复的活跃事实对（零外部依赖，基于字符 2-gram Jaccard 与取值包含关系）。"""
    facts = store.list_facts(limit=300, include_retracted=False, scope=scope)
    # 按 ID 升序排列，便于稳定比较
    facts.sort(key=lambda r: int(r["id"]))
    pairs: list[dict] = []

    for i in range(len(facts)):
        a = facts[i]
        a_stmt = _clean_text(a.get("statement") or "")
        a_obj = _clean_text(a.get("object") or "")
        a_bg = _char_bigrams(a_stmt)
        for j in range(i + 1, len(facts)):
            b = facts[j]
            if a.get("kind") != b.get("kind") or a.get("subject") != b.get("subject"):
                continue
            if a.get("kind") in ("in_fiction", "world_fact") and a.get("scope") != b.get("scope"):
                continue
            # 同一 (kind, subject, predicate) 但 object 完全不同属于「冲突」，不是「重复」
            b_stmt = _clean_text(b.get("statement") or "")
            b_obj = _clean_text(b.get("object") or "")
            if a.get("predicate") == b.get("predicate") and a_obj and b_obj:
                if a_obj != b_obj and a_obj not in b_obj and b_obj not in a_obj:
                    continue
            # 极性相反（「喜欢牛奶」vs「不喜欢牛奶」/「讨厌香菜」vs「喜欢香菜」）属于冲突或演进，绝不当重复合并
            if _polarity_conflicts(
                f"{a.get('predicate') or ''}{a.get('statement') or ''}",
                f"{b.get('predicate') or ''}{b.get('statement') or ''}",
            ):
                continue

            b_bg = _char_bigrams(b_stmt)
            sim = _jaccard(a_bg, b_bg)

            # 同取值（或明确包含且长度 >= 2），例如「用户喜欢手冲咖啡」vs「用户爱喝手冲咖啡」
            same_or_contained_obj = False
            if a_obj and b_obj and min(len(a_obj), len(b_obj)) >= 2:
                if a_obj == b_obj:
                    same_or_contained_obj = True
                    sim = max(sim, 0.85)
                elif a_obj in b_obj or b_obj in a_obj:
                    same_or_contained_obj = True
                    # 例如「插画师」与「自由插画师」
                    ratio = min(len(a_obj), len(b_obj)) / max(len(a_obj), len(b_obj))
                    sim = max(sim, 0.65 + 0.25 * ratio)

            if a_stmt and b_stmt and (a_stmt in b_stmt or b_stmt in a_stmt):
                sim = max(sim, 0.88)

            if sim < threshold:
                continue

            # 默认保留信息更丰富（陈述更长）的一条；一样长则保留较新的一条
            if len(b_stmt) > len(a_stmt) or (len(b_stmt) == len(a_stmt) and int(b["id"]) > int(a["id"])):
                keep, drop = b, a
            else:
                keep, drop = a, b

            pairs.append(
                {
                    "keep_id": int(keep["id"]),
                    "drop_id": int(drop["id"]),
                    "similarity": round(sim, 3),
                    "same_object": same_or_contained_obj,
                    "kind": a.get("kind"),
                    "keep_statement": keep.get("statement"),
                    "drop_statement": drop.get("statement"),
                    "keep_ts": keep.get("turn_ts"),
                    "drop_ts": drop.get("turn_ts"),
                }
            )

    pairs.sort(key=lambda item: (-item["similarity"], item["drop_id"]))
    return pairs[:limit]


def find_duplicate_episodes(
    store: MemoryStore,
    *,
    threshold: float = 0.75,
    max_day_gap: int = 2,
    scope: str = "",
    limit: int = 30,
) -> list[dict]:
    """扫描相近日期内重复或近重复的活跃事件卡片（零外部依赖）。

    按「带非零情绪价优先 -> 摘要更完整 -> id 较新」选出保留项，
    将其余冗余事件配对输出，避免 N 条同内容事件产生 C(N,2) 组冗余组合。
    """
    episodes = store.list_episodes(limit=300, scope=scope)
    if len(episodes) < 2:
        return []

    def _rank_key(ep: dict) -> tuple:
        val = abs(float(ep.get("valence") or 0.0))
        summary = str(ep.get("summary") or "")
        # 已完成/已取消的状态总结永远优先于进行态/计划态，避免把「写完」归档进「正在写」
        completed = 1 if is_completed_text(summary) else 0
        return (completed, 1 if val > 1e-6 else 0, round(val, 3), len(summary), int(ep["id"]))

    ordered = sorted(episodes, key=_rank_key, reverse=True)
    dropped: set[int] = set()
    pairs: list[dict] = []

    for i, keep in enumerate(ordered):
        keep_id = int(keep["id"])
        if keep_id in dropped:
            continue
        keep_canon = normalize_episode_summary(keep.get("summary"))
        if len(keep_canon) < 3:
            continue
        keep_bg = _char_bigrams(keep_canon)
        keep_day = _parse_date(keep.get("turn_ts"))
        keep_scope = str(keep.get("scope") or "default")

        for j in range(i + 1, len(ordered)):
            drop = ordered[j]
            drop_id = int(drop["id"])
            if drop_id in dropped:
                continue
            if str(drop.get("scope") or "default") != keep_scope:
                continue
            drop_day = _parse_date(drop.get("turn_ts"))
            if keep_day is not None and drop_day is not None:
                if abs((keep_day - drop_day).days) > max_day_gap:
                    continue

            drop_canon = normalize_episode_summary(drop.get("summary"))
            if len(drop_canon) < 3:
                continue
            # 一正一反（「有喝奶茶」vs「还没有喝奶茶」）绝不当重复事件归档
            if _polarity_conflicts(keep.get("summary"), drop.get("summary")):
                continue
            if keep_canon == drop_canon:
                sim = 1.0
            else:
                sim = _jaccard(keep_bg, _char_bigrams(drop_canon))
                if min(len(keep_canon), len(drop_canon)) >= 4 and (
                    keep_canon in drop_canon or drop_canon in keep_canon
                ):
                    sim = max(sim, 0.88)

            if sim < threshold:
                continue

            dropped.add(drop_id)
            pairs.append(
                {
                    "keep_id": keep_id,
                    "drop_id": drop_id,
                    "similarity": round(sim, 3),
                    "keep_summary": keep.get("summary"),
                    "drop_summary": drop.get("summary"),
                    "keep_ts": keep.get("turn_ts"),
                    "drop_ts": drop.get("turn_ts"),
                }
            )
            if len(pairs) >= limit:
                return pairs

    pairs.sort(key=lambda item: (-item["similarity"], item["drop_id"]))
    return pairs[:limit]


def find_stale_loops(
    store: MemoryStore,
    *,
    today: date | None = None,
    stale_days: int = 14,
    scope: str = "",
) -> list[dict]:
    """扫描已过期（超期 >= stale_days）或已在后续事件中明确完成/取消的未闭合待办。"""
    ref_day = today or date.today()
    loops = store.list_open_loops("open", limit=100, scope=scope)
    if not loops:
        return []
    episodes = store.list_episodes(limit=200, scope=scope)
    # 按时间升序，优先找到完成该待办的后续事件
    episodes_asc = sorted(episodes, key=lambda e: (str(e.get("turn_ts") or ""), int(e["id"])))

    findings: list[dict] = []
    for loop in loops:
        loop_id = int(loop["id"])
        loop_ts = str(loop.get("turn_ts") or "")
        loop_turn = str(loop.get("turn_id") or "")

        # 1) 检查是否有后续事件明确提到已完成/取消
        ep_match = None
        for ep in episodes_asc:
            if ep.get("turn_id") == loop_turn:
                continue
            ep_ts = str(ep.get("turn_ts") or "")
            if loop_ts and ep_ts and ep_ts < loop_ts:
                continue
            hits = detect_closed_loops(str(ep.get("summary") or ""), [loop])
            if hits:
                _, status, reason = hits[0]
                ep_match = {
                    "loop_id": loop_id,
                    "intent": loop.get("intent"),
                    "due": loop.get("due"),
                    "reason_kind": "episode_completed",
                    "suggested_status": status,
                    "episode_id": int(ep["id"]),
                    "episode_summary": ep.get("summary"),
                    "detail": reason,
                }
                break
        if ep_match is not None:
            findings.append(ep_match)
            continue

        # 2) 检查 due 是否已超期 >= stale_days 天；无 due 但长期未闭合也按 turn_ts 兜底判定
        due_date = _parse_date(loop.get("due"))
        if due_date is not None:
            overdue_days = (ref_day - due_date).days
            if overdue_days >= stale_days:
                findings.append(
                    {
                        "loop_id": loop_id,
                        "intent": loop.get("intent"),
                        "due": loop.get("due"),
                        "reason_kind": "overdue",
                        "overdue_days": overdue_days,
                        "suggested_status": "dropped",
                        "detail": f"截止日期 {loop.get('due')} 已超期 {overdue_days} 天",
                    }
                )
        else:
            created_date = _parse_date(loop.get("turn_ts") or loop.get("created_at"))
            if created_date is not None:
                age_days = (ref_day - created_date).days
                if age_days >= stale_days:
                    findings.append(
                        {
                            "loop_id": loop_id,
                            "intent": loop.get("intent"),
                            "due": None,
                            "reason_kind": "overdue",
                            "overdue_days": age_days,
                            "suggested_status": "dropped",
                            "detail": f"无截止日期且已创建 {age_days} 天未闭合",
                        }
                    )
    return findings


def find_noise_entries(
    store: MemoryStore,
    *,
    scope: str = "",
    limit: int = 30,
) -> dict[str, list[dict]]:
    """复用抽取护栏扫描存量记忆库里的历史噪声条目（零 LLM、只读）。

    覆盖：
    - facts：瞬时互动动作/天气、记忆确认元问句、言语行为、AI 身份误抽、问句/泛指不可用取值；
    - open_loops：含疑问词的伪待办（如「去哪座寺庙化缘」）、纯戏谑单动词短语（如「逃跑」）；
    - episodes：纯查时间/日期的工具型短问句（如「用户现在是几点钟」）、纯提问言语行为。
    """
    noise_facts: list[dict] = []
    speech_acts = {guard_normalize(p) for p in SPEECH_ACT_PREDICATES}
    for row in store.list_facts(limit=500, include_retracted=False, scope=scope):
        kind = str(row.get("kind") or "")
        if kind not in ("user_fact", "user_preference"):
            continue
        subject = str(row.get("subject") or "")
        predicate = str(row.get("predicate") or "")
        obj = str(row.get("object") or "")
        norm_pred = guard_normalize(predicate)
        reason = ""
        if _is_ai_identity(subject, predicate, obj):
            reason = "AI 身份误抽"
        elif norm_pred in TRANSIENT_ACTION_PREDICATES:
            reason = f"瞬时互动动作/天气谓词（{predicate}）"
        elif norm_pred in META_QUESTION_PREDICATES:
            reason = f"记忆确认元问句谓词（{predicate}）"
        elif norm_pred in speech_acts:
            reason = f"言语行为谓词（{predicate}）"
        else:
            bad_obj = object_is_unusable(obj)
            if bad_obj:
                reason = f"{bad_obj}（{obj}）"
        if reason:
            noise_facts.append(
                {
                    "id": int(row["id"]),
                    "kind": kind,
                    "predicate": predicate,
                    "object": obj,
                    "statement": row.get("statement"),
                    "reason": reason,
                }
            )
            if len(noise_facts) >= limit:
                break

    noise_loops: list[dict] = []
    for row in store.list_open_loops("open", limit=200, scope=scope):
        intent = str(row.get("intent") or "")
        reason = ""
        if any(marker in intent for marker in OPEN_LOOP_QUESTION_MARKERS):
            reason = "待办意图含疑问词，不是真实计划"
        elif guard_normalize(intent) in RP_GAG_INTENTS:
            reason = "纯戏谑/泛动词短语，不是真实待办"
        if reason:
            noise_loops.append(
                {
                    "id": int(row["id"]),
                    "intent": intent,
                    "due": row.get("due"),
                    "reason": reason,
                }
            )
            if len(noise_loops) >= limit:
                break

    noise_episodes: list[dict] = []
    seen_ep_ids: set[int] = set()
    active_episodes = store.list_episodes(limit=500, scope=scope)
    for row in active_episodes:
        summary = str(row.get("summary") or "").strip()
        reason = ""
        if _EPISODE_UTILITY_RE.match(summary):
            reason = "纯工具型时间/日期问句"
        elif _EPISODE_QUESTION_SPEECH_ACT_RE.match(summary):
            reason = "纯提问言语行为"
        if reason:
            eid = int(row["id"])
            seen_ep_ids.add(eid)
            noise_episodes.append(
                {
                    "id": eid,
                    "summary": summary,
                    "reason": reason,
                }
            )
            if len(noise_episodes) >= limit:
                break

    # 扫描已闭合待办（done / dropped）遗留的未完成/进行态事件卡片，防止已完成事项继续被事件召回反复提起
    if len(noise_episodes) < limit:
        closed_loops = [
            *store.list_open_loops("done", limit=100, scope=scope),
            *store.list_open_loops("dropped", limit=100, scope=scope),
        ]
        for loop in closed_loops:
            intent = str(loop.get("intent") or "").strip()
            core = _extract_loop_core(intent)
            if len(core) < 2:
                continue
            loop_scope = str(loop.get("scope") or "default")
            loop_turn = str(loop.get("turn_id") or "")
            closed_ts = str(loop.get("closed_at") or "")
            status_zh = "完成" if loop.get("status") == "done" else "取消"
            for row in active_episodes:
                eid = int(row["id"])
                if eid in seen_ep_ids:
                    continue
                if str(row.get("scope") or "default") != loop_scope:
                    continue
                summary = str(row.get("summary") or "").strip()
                if not summary or is_completed_text(summary):
                    continue
                ep_ts = str(row.get("turn_ts") or "")
                if closed_ts and ep_ts and ep_ts > closed_ts and str(row.get("turn_id") or "") != loop_turn:
                    continue
                if not _topic_matches(summary, core):
                    continue
                seen_ep_ids.add(eid)
                noise_episodes.append(
                    {
                        "id": eid,
                        "summary": summary,
                        "reason": f"关联待办 #{int(loop['id'])}（{intent}）已{status_zh}，归档过时进行态事件",
                    }
                )
                if len(noise_episodes) >= limit:
                    break
            if len(noise_episodes) >= limit:
                break

    return {
        "facts": noise_facts,
        "loops": noise_loops,
        "episodes": noise_episodes,
    }


def analyze_health(
    store: MemoryStore,
    *,
    today: date | None = None,
    stale_days: int = 14,
    dup_threshold: float = 0.65,
    scope: str = "",
) -> dict:
    """盘点记忆库健康度（纯读取，零 LLM 调用）。"""
    active_facts = store.list_facts(limit=1000, include_retracted=False, scope=scope)
    all_facts = store.list_facts(limit=1000, include_retracted=True, scope=scope)
    episodes = store.list_episodes(limit=1000, scope=scope)
    open_loops = store.list_open_loops("open", limit=200, scope=scope)
    conflicts = store.list_conflicts(unresolved_only=True, limit=100)
    dups = find_duplicate_facts(store, threshold=dup_threshold, scope=scope, limit=50)
    dup_eps = find_duplicate_episodes(store, threshold=0.75, scope=scope, limit=50)
    stale = find_stale_loops(store, today=today, stale_days=stale_days, scope=scope)
    noise = find_noise_entries(store, scope=scope, limit=50)
    ep_completed = sum(1 for item in stale if item["reason_kind"] == "episode_completed")
    overdue = sum(1 for item in stale if item["reason_kind"] == "overdue")
    return {
        "active_facts": len(active_facts),
        "retracted_facts": max(0, len(all_facts) - len(active_facts)),
        "episodes": len(episodes),
        "open_loops": len(open_loops),
        "unresolved_conflicts": len(conflicts),
        "duplicate_pairs": len(dups),
        "duplicate_episodes": len(dup_eps),
        "stale_loops": len(stale),
        "episode_completed_loops": ep_completed,
        "overdue_loops": overdue,
        "noise_facts": len(noise["facts"]),
        "noise_loops": len(noise["loops"]),
        "noise_episodes": len(noise["episodes"]),
        "noise_entries": len(noise["facts"]) + len(noise["loops"]) + len(noise["episodes"]),
    }


# ---------- 审计工具箱（ConsolidationToolkit） ----------


class ConsolidationToolkit:
    """ReAct 整理代理可调用的只读盘点 + 可逆写入工具箱。"""

    def __init__(
        self,
        store: MemoryStore,
        *,
        dry_run: bool = False,
        scope: str = "",
        max_actions: int = 10,
        today: date | None = None,
        stale_days: int = 14,
    ):
        self.store = store
        self.dry_run = dry_run
        self.scope = scope
        self.max_actions = max(1, int(max_actions))
        self.today = today or date.today()
        self.stale_days = max(1, int(stale_days))
        self.actions: list[ConsolidationAction] = []
        self.mutated_count = 0
        self.finished = False
        self.finish_summary = ""

    def _can_mutate(self) -> tuple[bool, str]:
        if self.mutated_count >= self.max_actions:
            return False, f"已达到单次整理写操作上限（{self.max_actions} 次）"
        return True, ""

    def _record_action(
        self, kind: str, target_id: int | None, detail: str, *, applied: bool
    ) -> ConsolidationAction:
        act = ConsolidationAction(
            kind=kind,
            target_id=target_id,
            detail=detail,
            applied=applied,
            dry_run=self.dry_run,
        )
        self.actions.append(act)
        if applied or self.dry_run:
            self.mutated_count += 1
        return act

    def execute(self, action: str, args: dict | None = None) -> tuple[dict, bool]:
        """执行单个工具，返回 `(observation_dict, did_mutate)`。绝不抛出未捕获异常。"""
        name = str(action or "").strip()
        params = args if isinstance(args, dict) else {}

        handlers = {
            "inspect_health": self._tool_inspect_health,
            "list_facts": self._tool_list_facts,
            "list_episodes": self._tool_list_episodes,
            "list_open_loops": self._tool_list_open_loops,
            "list_conflicts": self._tool_list_conflicts,
            "find_duplicate_facts": self._tool_find_duplicate_facts,
            "find_duplicate_episodes": self._tool_find_duplicate_episodes,
            "find_stale_loops": self._tool_find_stale_loops,
            "retract_duplicate_fact": self._tool_retract_duplicate_fact,
            "retract_noise_fact": self._tool_retract_noise_fact,
            "archive_duplicate_episode": self._tool_archive_duplicate_episode,
            "archive_noise_episode": self._tool_archive_noise_episode,
            "close_open_loop": self._tool_close_open_loop,
            "adjudicate_conflict": self._tool_adjudicate_conflict,
            "promote_fact": self._tool_promote_fact,
            "finish": self._tool_finish,
        }
        fn = handlers.get(name)
        if fn is None:
            return {"ok": False, "error": f"未知工具：{name}"}, False
        try:
            return fn(params)
        except Exception as err:
            return {"ok": False, "error": f"{type(err).__name__}: {err}"}, False

    # --- 只读工具 ---

    def _tool_inspect_health(self, params: dict) -> tuple[dict, bool]:
        health = analyze_health(
            self.store,
            today=self.today,
            stale_days=self.stale_days,
            scope=self.scope,
        )
        return {"ok": True, "health": health, "remaining_write_budget": self.max_actions - self.mutated_count}, False

    def _tool_list_facts(self, params: dict) -> tuple[dict, bool]:
        kind = str(params.get("kind") or "")
        limit = max(1, min(80, int(params.get("limit") or 40)))
        rows = self.store.list_facts(kind=kind, limit=limit, include_retracted=False, scope=self.scope)
        items = [
            {
                "id": int(r["id"]),
                "kind": r["kind"],
                "subject": r["subject"],
                "predicate": r["predicate"],
                "object": r["object"],
                "statement": r["statement"],
                "turn_ts": r["turn_ts"],
            }
            for r in rows
        ]
        return {"ok": True, "count": len(items), "facts": items}, False

    def _tool_list_episodes(self, params: dict) -> tuple[dict, bool]:
        limit = max(1, min(80, int(params.get("limit") or 40)))
        rows = self.store.list_episodes(limit=limit, scope=self.scope)
        items = [
            {
                "id": int(r["id"]),
                "summary": r["summary"],
                "valence": r["valence"],
                "turn_ts": r["turn_ts"],
            }
            for r in rows
        ]
        return {"ok": True, "count": len(items), "episodes": items}, False

    def _tool_list_open_loops(self, params: dict) -> tuple[dict, bool]:
        status = str(params.get("status") or "open")
        limit = max(1, min(60, int(params.get("limit") or 30)))
        rows = self.store.list_open_loops(status=status, limit=limit, scope=self.scope)
        items = [
            {
                "id": int(r["id"]),
                "subject": r["subject"],
                "intent": r["intent"],
                "due": r["due"],
                "status": r["status"],
                "turn_ts": r["turn_ts"],
            }
            for r in rows
        ]
        return {"ok": True, "count": len(items), "open_loops": items}, False

    def _tool_list_conflicts(self, params: dict) -> tuple[dict, bool]:
        limit = max(1, min(50, int(params.get("limit") or 20)))
        rows = self.store.list_conflicts(unresolved_only=True, limit=limit)
        items = [
            {
                "id": int(r["id"]),
                "reason": r["reason"],
                "a_id": int(r["a_id"]),
                "a_statement": r["a_statement"],
                "a_ts": r["a_ts"],
                "b_id": int(r["b_id"]),
                "b_statement": r["b_statement"],
                "b_ts": r["b_ts"],
            }
            for r in rows
        ]
        return {"ok": True, "count": len(items), "conflicts": items}, False

    def _tool_find_duplicate_facts(self, params: dict) -> tuple[dict, bool]:
        threshold = float(params.get("threshold") or 0.65)
        threshold = max(0.4, min(0.99, threshold))
        pairs = find_duplicate_facts(self.store, threshold=threshold, scope=self.scope)
        return {"ok": True, "count": len(pairs), "pairs": pairs}, False

    def _tool_find_duplicate_episodes(self, params: dict) -> tuple[dict, bool]:
        threshold = float(params.get("threshold") or 0.75)
        threshold = max(0.4, min(0.99, threshold))
        max_day_gap = max(0, int(params.get("max_day_gap") if params.get("max_day_gap") is not None else 2))
        pairs = find_duplicate_episodes(
            self.store, threshold=threshold, max_day_gap=max_day_gap, scope=self.scope
        )
        return {"ok": True, "count": len(pairs), "pairs": pairs}, False

    def _tool_find_stale_loops(self, params: dict) -> tuple[dict, bool]:
        stale_days = max(1, int(params.get("stale_days") or self.stale_days))
        items = find_stale_loops(self.store, today=self.today, stale_days=stale_days, scope=self.scope)
        return {"ok": True, "count": len(items), "stale_loops": items}, False

    # --- 可逆写入工具 ---

    def _tool_retract_duplicate_fact(self, params: dict) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False

        try:
            keep_id = int(params["keep_id"])
            drop_id = int(params["drop_id"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "keep_id 和 drop_id 必须是整数"}, False

        if keep_id == drop_id:
            return {"ok": False, "error": "keep_id 和 drop_id 不能相同"}, False

        keep = self.store.conn.execute("SELECT * FROM facts WHERE id=?", (keep_id,)).fetchone()
        drop = self.store.conn.execute("SELECT * FROM facts WHERE id=?", (drop_id,)).fetchone()
        if keep is None or keep["status"] != "active":
            return {"ok": False, "error": f"保留目标 #{keep_id} 不存在或非活跃"}, False
        if drop is None or drop["status"] != "active":
            return {"ok": False, "error": f"待撤回事实 #{drop_id} 不存在或非活跃"}, False
        if keep["kind"] != drop["kind"]:
            return {
                "ok": False,
                "error": f"不能跨类型合并事实（#{keep_id}:{keep['kind']} vs #{drop_id}:{drop['kind']}）",
            }, False

        reason = clip(normalize(params.get("reason")) or "语义重复", 120)
        note = f"由整理代理合并至 #{keep_id}：{reason}"
        detail = f"撤回 #{drop_id}「{drop['statement']}」（保留 #{keep_id}「{keep['statement']}」；{reason}）"
        if self.dry_run:
            self._record_action("retract_duplicate", drop_id, detail, applied=False)
            return {"ok": True, "dry_run": True, "keep_id": keep_id, "drop_id": drop_id}, True

        applied = self.store.retract_fact(drop_id, note)
        self._record_action("retract_duplicate", drop_id, detail, applied=applied)
        return {"ok": applied, "keep_id": keep_id, "drop_id": drop_id}, applied

    def _cleanup_noise_entry(
        self,
        params: dict,
        *,
        id_key: str,
        table: str,
        text_col: str,
        action_kind: str,
        verb: str,
        label: str,
        apply_fn,
    ) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False
        try:
            item_id = int(params[id_key])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": f"{id_key} 必须是整数"}, False

        row = self.store.conn.execute(f"SELECT * FROM {table} WHERE id=?", (item_id,)).fetchone()
        if row is None or row["status"] != "active":
            return {"ok": False, "error": f"{label} #{item_id} 不存在或非活跃"}, False

        reason = clip(normalize(params.get("reason")) or "命中噪声护栏", 120)
        note = f"由整理代理清洗存量噪声：{reason}"
        detail = f"{verb}噪声{label} #{item_id}「{row[text_col]}」（{reason}）"
        if self.dry_run:
            self._record_action(action_kind, item_id, detail, applied=False)
            return {"ok": True, "dry_run": True, id_key: item_id}, True

        applied = apply_fn(item_id, note)
        self._record_action(action_kind, item_id, detail, applied=applied)
        return {"ok": applied, id_key: item_id}, applied

    def _tool_retract_noise_fact(self, params: dict) -> tuple[dict, bool]:
        return self._cleanup_noise_entry(
            params,
            id_key="fact_id",
            table="facts",
            text_col="statement",
            action_kind="retract_noise_fact",
            verb="清洗",
            label="事实",
            apply_fn=self.store.retract_fact,
        )

    def _tool_archive_noise_episode(self, params: dict) -> tuple[dict, bool]:
        return self._cleanup_noise_entry(
            params,
            id_key="episode_id",
            table="episodes",
            text_col="summary",
            action_kind="archive_noise_episode",
            verb="归档",
            label="事件",
            apply_fn=self.store.archive_episode,
        )

    def _tool_archive_duplicate_episode(self, params: dict) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False

        try:
            keep_id = int(params["keep_id"])
            drop_id = int(params["drop_id"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "keep_id 和 drop_id 必须是整数"}, False

        if keep_id == drop_id:
            return {"ok": False, "error": "keep_id 和 drop_id 不能相同"}, False

        keep = self.store.conn.execute("SELECT * FROM episodes WHERE id=?", (keep_id,)).fetchone()
        drop = self.store.conn.execute("SELECT * FROM episodes WHERE id=?", (drop_id,)).fetchone()
        if keep is None or keep["status"] != "active":
            return {"ok": False, "error": f"保留事件 #{keep_id} 不存在或非活跃"}, False
        if drop is None or drop["status"] != "active":
            return {"ok": False, "error": f"待归档事件 #{drop_id} 不存在或非活跃"}, False
        if str(keep["scope"] or "default") != str(drop["scope"] or "default"):
            return {"ok": False, "error": "不能跨角色 scope 归档事件"}, False
        if is_completed_text(drop["summary"]) and not is_completed_text(keep["summary"]):
            return {
                "ok": False,
                "error": (
                    f"拒绝将已完成/取消的事件 #{drop_id}「{drop['summary']}」归档至未完成事件 "
                    f"#{keep_id}「{keep['summary']}」，请反向保留已完成事件"
                ),
            }, False

        reason = clip(normalize(params.get("reason")) or "重复事件", 120)
        note = f"由整理代理归档至 #{keep_id}：{reason}"
        detail = f"归档事件 #{drop_id}「{drop['summary']}」（保留 #{keep_id}「{keep['summary']}」；{reason}）"
        if self.dry_run:
            self._record_action("archive_duplicate_episode", drop_id, detail, applied=False)
            return {"ok": True, "dry_run": True, "keep_id": keep_id, "drop_id": drop_id}, True

        applied = self.store.archive_episode(drop_id, note)
        self._record_action("archive_duplicate_episode", drop_id, detail, applied=applied)
        return {"ok": applied, "keep_id": keep_id, "drop_id": drop_id}, applied

    def _tool_close_open_loop(self, params: dict) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False

        try:
            loop_id = int(params["loop_id"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "loop_id 必须是整数"}, False

        status = str(params.get("status") or "done").strip().lower()
        if status not in ("done", "dropped"):
            return {"ok": False, "error": f"非法状态 {status!r}，只能是 done 或 dropped"}, False

        row = self.store.conn.execute(
            "SELECT id, intent, status FROM open_loops WHERE id=?", (loop_id,)
        ).fetchone()
        if row is None or row["status"] != "open":
            return {"ok": False, "error": f"待办 #{loop_id} 不存在或已闭合"}, False

        reason = clip(normalize(params.get("reason")) or "离线整理闭合", 120)
        note = f"整理代理：{reason}"
        detail = f"闭合待办 #{loop_id}「{row['intent']}」-> {status}（{reason}）"
        if self.dry_run:
            self._record_action("close_loop", loop_id, detail, applied=False)
            return {"ok": True, "dry_run": True, "loop_id": loop_id, "status": status}, True

        applied = self.store.close_open_loop(loop_id, status, note)
        self._record_action("close_loop", loop_id, detail, applied=applied)
        return {"ok": applied, "loop_id": loop_id, "status": status}, applied

    def _tool_adjudicate_conflict(self, params: dict) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False

        try:
            conflict_id = int(params["conflict_id"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "conflict_id 必须是整数"}, False

        decision = str(params.get("decision") or "").strip()
        if decision not in MemoryStore.DECISIONS:
            return {
                "ok": False,
                "error": f"非法裁决 {decision!r}，必须是 {MemoryStore.DECISIONS}",
            }, False

        row = self.store.conn.execute(
            "SELECT id, resolved FROM conflicts WHERE id=?", (conflict_id,)
        ).fetchone()
        if row is None or int(row["resolved"]):
            return {"ok": False, "error": f"冲突 #{conflict_id} 不存在或已解决"}, False

        reason = clip(normalize(params.get("reason")) or "时间演进/证据裁决", 120)
        note = f"整理代理：{reason}"
        detail = f"裁决冲突 #{conflict_id} -> {decision}（{reason}）"
        if self.dry_run:
            self._record_action("adjudicate_conflict", conflict_id, detail, applied=False)
            return {"ok": True, "dry_run": True, "conflict_id": conflict_id, "decision": decision}, True

        outcome = self.store.adjudicate(conflict_id, decision, note)
        applied = bool(outcome.get("ok"))
        self._record_action("adjudicate_conflict", conflict_id, detail, applied=applied)
        return outcome, applied

    def _tool_promote_fact(self, params: dict) -> tuple[dict, bool]:
        ok_budget, err = self._can_mutate()
        if not ok_budget:
            return {"ok": False, "error": err}, False

        kind = str(params.get("kind") or "").strip()
        if kind not in _PROMOTABLE_KINDS:
            return {
                "ok": False,
                "error": f"只能晋升 {_PROMOTABLE_KINDS}，拒绝 {kind!r}",
            }, False

        subject = normalize(params.get("subject")) or "用户"
        predicate = normalize(params.get("predicate"))
        obj = normalize(params.get("obj") or params.get("object"))
        statement = normalize(params.get("statement")) or f"{subject}{predicate}{obj}"
        if not (predicate and obj and statement):
            return {"ok": False, "error": "predicate / obj / statement 均不能为空"}, False

        raw_ids = params.get("evidence_episode_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            return {"ok": False, "error": "必须提供至少 1 个 evidence_episode_ids 作为事实依据"}, False
        ep_ids: list[int] = []
        for item in raw_ids:
            try:
                ep_ids.append(int(item))
            except (TypeError, ValueError):
                continue
        if not ep_ids:
            return {"ok": False, "error": "evidence_episode_ids 必须包含有效整数 id"}, False

        placeholders = ",".join("?" for _ in ep_ids)
        rows = self.store.conn.execute(
            f"SELECT id, summary, turn_ts FROM episodes WHERE id IN ({placeholders})",
            ep_ids,
        ).fetchall()
        if not rows:
            return {"ok": False, "error": f"引用的事件 {ep_ids} 不存在"}, False

        # 可追溯性护栏：obj 的核心内容必须在引用事件摘要里有真实痕迹，防模型凭空编造
        joined = _clean_text("".join(str(r["summary"] or "") for r in rows))
        clean_obj = _clean_text(obj)
        grounded = bool(clean_obj) and (
            clean_obj in joined
            or (
                len(clean_obj) >= 3
                and any(clean_obj[i : i + 2] in joined for i in range(len(clean_obj) - 1))
            )
        )
        if not grounded:
            return {
                "ok": False,
                "error": f"取值「{obj}」在引用事件 {ep_ids} 中找不到依据，拒绝写入",
            }, False

        reason = clip(normalize(params.get("reason")) or "多条事件归纳", 120)
        detail = f"晋升 {kind}「{statement}」（依据事件 {sorted(int(r['id']) for r in rows)}；{reason}）"
        if self.dry_run:
            self._record_action("promote_fact", None, detail, applied=False)
            return {"ok": True, "dry_run": True, "statement": statement}, True

        latest_ts = max(str(r["turn_ts"] or "") for r in rows) or datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ).replace("+00:00", "Z")
        turn_id = "consolidate:" + ",".join(str(int(r["id"])) for r in sorted(rows, key=lambda x: int(x["id"])))
        added = self.store.add_facts(
            turn_id,
            latest_ts,
            [
                {
                    "kind": kind,
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "statement": statement,
                    "confidence": 0.8,
                }
            ],
            scope=self.scope or "default",
        )
        applied = added.added > 0
        self._record_action("promote_fact", None, detail, applied=applied)
        return {
            "ok": True,
            "added": added.added,
            "duplicates": added.duplicates,
            "conflicts": added.conflicts,
        }, applied

    def _tool_finish(self, params: dict) -> tuple[dict, bool]:
        self.finished = True
        self.finish_summary = normalize(params.get("summary")) or "记忆整理完成。"
        return {"ok": True, "finished": True, "summary": self.finish_summary}, False


# ---------- 确定性整理预通道 ----------


def run_rule_consolidation(
    toolkit: ConsolidationToolkit,
    *,
    auto_drop_overdue: bool = False,
) -> list[ReActStep]:
    """零 LLM 的确定性安全整理通道：处理待办闭合、重复事实/事件与历史噪声清洗。"""
    steps: list[ReActStep] = []

    def run_step(thought: str, action: str, args: dict) -> bool:
        obs, mutated = toolkit.execute(action, args)
        steps.append(
            ReActStep(
                step=len(steps) + 1,
                thought=thought,
                action=action,
                args=args,
                observation=obs,
                mutated=mutated,
            )
        )
        return mutated

    def has_budget() -> bool:
        return toolkit.mutated_count < toolkit.max_actions

    # 1) 闭合已在后续事件中明确完成/取消的待办（以及可选超期清理）
    for item in find_stale_loops(
        toolkit.store, today=toolkit.today, stale_days=toolkit.stale_days, scope=toolkit.scope
    ):
        if not has_budget():
            break
        if item["reason_kind"] == "episode_completed":
            run_step(
                f"规则检测到后续事件 #{item['episode_id']} 已完成待办 #{item['loop_id']}",
                "close_open_loop",
                {
                    "loop_id": item["loop_id"],
                    "status": item["suggested_status"],
                    "reason": f"事件 #{item['episode_id']} 已记录：{item['detail']}",
                },
            )
        elif item["reason_kind"] == "overdue" and auto_drop_overdue:
            run_step(
                f"规则检测到待办 #{item['loop_id']} 超期未处理且允许自动归档",
                "close_open_loop",
                {"loop_id": item["loop_id"], "status": "dropped", "reason": item["detail"]},
            )

    # 2) 合并极高置信度重复事实（similarity >= 0.85）
    retracted_ids: set[int] = set()
    for pair in find_duplicate_facts(toolkit.store, threshold=0.85, scope=toolkit.scope):
        if not has_budget():
            break
        keep_id, drop_id = pair["keep_id"], pair["drop_id"]
        if keep_id in retracted_ids or drop_id in retracted_ids:
            continue
        if run_step(
            f"规则检测到 #{drop_id} 与 #{keep_id} 高度重复（{pair['similarity']:.2f}）",
            "retract_duplicate_fact",
            {"keep_id": keep_id, "drop_id": drop_id, "reason": f"高度重复（相似度 {pair['similarity']:.2f}）"},
        ):
            retracted_ids.add(drop_id)

    # 3) 归档高置信度重复事件（similarity >= 0.80）
    archived_ep_ids: set[int] = set()
    for pair in find_duplicate_episodes(toolkit.store, threshold=0.80, scope=toolkit.scope):
        if not has_budget():
            break
        keep_id, drop_id = pair["keep_id"], pair["drop_id"]
        if keep_id in archived_ep_ids or drop_id in archived_ep_ids:
            continue
        if run_step(
            f"规则检测到事件 #{drop_id} 与 #{keep_id} 重复（{pair['similarity']:.2f}）",
            "archive_duplicate_episode",
            {"keep_id": keep_id, "drop_id": drop_id, "reason": f"重复事件（相似度 {pair['similarity']:.2f}）"},
        ):
            archived_ep_ids.add(drop_id)

    # 4) 复用 P1 确定性护栏清洗存量历史噪声（事实 / 待办 / 事件）
    noise = find_noise_entries(toolkit.store, scope=toolkit.scope)
    for item in noise["facts"]:
        if not has_budget():
            break
        fid = item["id"]
        if fid not in retracted_ids and run_step(
            f"规则护栏检测到存量噪声事实 #{fid}（{item['reason']}）",
            "retract_noise_fact",
            {"fact_id": fid, "reason": item["reason"]},
        ):
            retracted_ids.add(fid)

    for item in noise["loops"]:
        if not has_budget():
            break
        run_step(
            f"规则护栏检测到存量噪声待办 #{item['id']}（{item['reason']}）",
            "close_open_loop",
            {"loop_id": item["id"], "status": "dropped", "reason": item["reason"]},
        )

    for item in noise["episodes"]:
        if not has_budget():
            break
        eid = item["id"]
        if eid not in archived_ep_ids and run_step(
            f"规则护栏检测到存量噪声事件 #{eid}（{item['reason']}）",
            "archive_noise_episode",
            {"episode_id": eid, "reason": item["reason"]},
        ):
            archived_ep_ids.add(eid)

    return steps


# ---------- ReAct 主循环 ----------


def make_consolidate_llm(config, *, model: str = ""):
    """构造离线整理代理用的结构化 LLM 调用器（走 open_structured_upstream，兼容 Ollama / vLLM / OpenAI）。"""
    requested = (
        model
        or getattr(config, "memory_consolidate_model", "")
        or getattr(config, "memory_model", "")
        or (config.model_ids[0] if getattr(config, "model_ids", None) else None)
    )
    resolved = resolve_model(config, requested)

    def call(messages: list[dict]) -> str:
        body = {
            "model": resolved,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 500,
            "stream": False,
        }
        use_json = bool(getattr(config, "memory_json_mode", True))
        use_schema = (
            CONSOLIDATE_REACT_JSON_SCHEMA
            if (use_json and getattr(config, "memory_json_schema", True))
            else None
        )
        resp, status = open_structured_upstream(
            config,
            body,
            reasoning_effort=getattr(config, "memory_reasoning_effort", "none"),
            json_mode=use_json,
            json_schema=use_schema,
            disable_thinking=bool(getattr(config, "memory_disable_thinking", False)),
            opener=open_upstream,
        )
        try:
            raw = resp.read()
        finally:
            try:
                resp.close()
            except Exception:
                pass
        if status >= 400:
            raise RuntimeError(f"上游 {status}: {raw.decode('utf-8', 'replace')[:240]}")
        obj = json.loads(raw.decode("utf-8"))
        choices = obj.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content") or ""
        if not content.strip():
            raise RuntimeError("上游返回空正文")
        return content

    return call


def _parse_react_turn(raw: str) -> tuple[str, str, dict] | None:
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict):
        return None
    action = str(obj.get("action") or obj.get("tool") or "").strip()
    if not action:
        return None
    thought = str(obj.get("thought") or "").strip()
    args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
    return thought, action, args


def _needs_llm_pass(health: dict) -> bool:
    """在 hybrid 模式下，如果规则预整理后已无待办/冲突/疑似重复且事件很少，跳过 LLM 省开销。"""
    return bool(
        health.get("duplicate_pairs")
        or health.get("duplicate_episodes")
        or health.get("unresolved_conflicts")
        or health.get("stale_loops")
        or int(health.get("episodes") or 0) >= 5
    )


def run_consolidate(
    store: MemoryStore,
    *,
    llm=None,
    mode: str = "hybrid",  # rule | react | hybrid
    dry_run: bool = False,
    scope: str = "",
    max_steps: int = 8,
    max_actions: int = 10,
    stale_days: int = 14,
    auto_drop_overdue: bool = False,
    today: date | None = None,
) -> ConsolidationReport:
    """执行一次离线记忆整理（确定性规则 / 纯 ReAct / 混合模式）。"""
    ref_day = today or date.today()
    mode_norm = mode if mode in ("rule", "react", "hybrid") else "hybrid"
    health_before = analyze_health(store, today=ref_day, stale_days=stale_days, scope=scope)
    toolkit = ConsolidationToolkit(
        store,
        dry_run=dry_run,
        scope=scope,
        max_actions=max_actions,
        today=ref_day,
        stale_days=stale_days,
    )
    steps: list[ReActStep] = []
    warnings: list[str] = []

    if mode_norm in ("rule", "hybrid"):
        steps.extend(run_rule_consolidation(toolkit, auto_drop_overdue=auto_drop_overdue))

    if mode_norm == "rule" or llm is None:
        health_after = analyze_health(store, today=ref_day, stale_days=stale_days, scope=scope)
        reason = "rule_only" if mode_norm == "rule" else "no_llm"
        summary = (
            f"规则整理完成：产生 {len(toolkit.actions)} 项动作。"
            if toolkit.actions
            else "记忆库状态健康，规则通道未发现需要立即清理的条目。"
        )
        return ConsolidationReport(
            mode=mode_norm,
            dry_run=dry_run,
            scope=scope,
            health_before=health_before,
            health_after=health_after,
            steps=steps,
            actions=toolkit.actions,
            summary=summary,
            stopped_reason=reason,
            warnings=warnings,
        )

    # hybrid 模式下如果规则预整理后已经完全干净，不再浪费 LLM token
    mid_health = analyze_health(store, today=ref_day, stale_days=stale_days, scope=scope)
    if mode_norm == "hybrid" and not _needs_llm_pass(mid_health):
        return ConsolidationReport(
            mode=mode_norm,
            dry_run=dry_run,
            scope=scope,
            health_before=health_before,
            health_after=mid_health,
            steps=steps,
            actions=toolkit.actions,
            summary="规则预整理后记忆库已干净，跳过 LLM ReAct 轮次。",
            stopped_reason="finished",
            warnings=warnings,
        )

    # ---------- ReAct 多步循环 ----------
    messages: list[dict] = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"今天是 {ref_day.isoformat()}，dry_run={dry_run}，scope={scope or '*'}。\n"
                f"当前健康度概览：{json.dumps(mid_health, ensure_ascii=False)}\n"
                f"写操作剩余预算：{toolkit.max_actions - toolkit.mutated_count}。\n"
                "请开始按 Thought -> Action -> Observation 逐步检查并整理，完成后调用 finish。"
            ),
        },
    ]

    last_call_sig: tuple[str, str] | None = None
    consecutive_errors = 0
    stopped_reason = "max_steps"
    step_offset = len(steps)

    for idx in range(1, max(1, int(max_steps)) + 1):
        try:
            raw = llm(messages)
        except Exception as err:
            warnings.append(f"第 {idx} 步调用模型失败：{type(err).__name__}: {err}")
            stopped_reason = "llm_error"
            break

        parsed = _parse_react_turn(raw)
        if parsed is None:
            consecutive_errors += 1
            warnings.append(f"第 {idx} 步输出非合法 ReAct JSON")
            if consecutive_errors >= 2:
                stopped_reason = "llm_error"
                break
            messages.append({"role": "assistant", "content": clip(raw, 400)})
            messages.append(
                {
                    "role": "user",
                    "content": '格式错误：请严格输出单个 JSON 对象 {"thought":"...","action":"...","args":{}}。',
                }
            )
            continue

        consecutive_errors = 0
        thought, action, args = parsed
        call_sig = (action, json.dumps(args, ensure_ascii=False, sort_keys=True))
        if call_sig == last_call_sig and action != "finish":
            obs = {"ok": False, "error": "禁止连续重复相同的工具调用，请推进下一步或调用 finish。"}
            mutated = False
        else:
            last_call_sig = call_sig
            obs, mutated = toolkit.execute(action, args)

        steps.append(
            ReActStep(
                step=step_offset + idx,
                thought=thought,
                action=action,
                args=args,
                observation=obs,
                mutated=mutated,
            )
        )

        if toolkit.finished:
            stopped_reason = "finished"
            break

        obs_text = clip(json.dumps(obs, ensure_ascii=False), MAX_OBSERVATION_CHARS)
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"thought": thought, "action": action, "args": args}, ensure_ascii=False
                ),
            }
        )
        budget_left = toolkit.max_actions - toolkit.mutated_count
        messages.append(
            {
                "role": "user",
                "content": f"Observation: {obs_text}\n剩余写预算={budget_left}，剩余步数={max_steps - idx}。",
            }
        )

        if budget_left <= 0 and idx < max_steps:
            # 预算用完仍允许模型在下一轮调用 finish 输出总结
            messages[-1]["content"] += "（写预算已用完，请直接调用 finish 总结。）"

    health_after = analyze_health(store, today=ref_day, stale_days=stale_days, scope=scope)
    summary = toolkit.finish_summary or (
        f"ReAct 整理结束（{stopped_reason}），共 {len(toolkit.actions)} 项整理动作。"
    )
    return ConsolidationReport(
        mode=mode_norm,
        dry_run=dry_run,
        scope=scope,
        health_before=health_before,
        health_after=health_after,
        steps=steps,
        actions=toolkit.actions,
        summary=summary,
        stopped_reason=stopped_reason,
        warnings=warnings,
    )


def cmd_consolidate(config, args) -> int:
    """CLI 入口：`st-director memory consolidate`。"""
    explicit_mode = str(getattr(args, "mode", "") or "").strip().lower()
    if explicit_mode in ("rule", "hybrid", "react"):
        mode = explicit_mode
    elif getattr(args, "rule_only", False):
        mode = "rule"
    elif getattr(args, "react_only", False):
        mode = "react"
    else:
        mode = "hybrid"
    max_steps = int(getattr(args, "max_steps", 0) or getattr(config, "memory_consolidate_max_steps", 8))
    max_actions = int(getattr(args, "max_actions", 0) or getattr(config, "memory_consolidate_max_actions", 10))
    stale_days = int(getattr(args, "stale_days", 0) or getattr(config, "memory_consolidate_stale_days", 14))
    scope = str(getattr(args, "scope", "") or "")
    dry_run = bool(getattr(args, "dry_run", False))
    auto_drop_overdue = bool(getattr(args, "auto_drop_overdue", False))
    model = str(getattr(args, "model", "") or "")

    llm = None if mode == "rule" else make_consolidate_llm(config, model=model)
    with MemoryStore(config.memory_db) as store:
        report = run_consolidate(
            store,
            llm=llm,
            mode=mode,
            dry_run=dry_run,
            scope=scope,
            max_steps=max_steps,
            max_actions=max_actions,
            stale_days=stale_days,
            auto_drop_overdue=auto_drop_overdue,
        )

    if getattr(args, "json", False):
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render())
    return 0
