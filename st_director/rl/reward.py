"""抽取动作的奖励函数。

原则：**不新造指标**。这里的每一项都来自已经在 CI 里守着的评估
（`eval/metrics.py`、`eval/matcher.py`、`memory/guards.py`），
这样 RL 优化的目标和线上口径一致，不会出现「RL 分数涨了、评估分数没涨」。

一项动作（一次抽取的 JSON 输出）拆成六个部分：

| 部分 | 含义 | 方向 |
|---|---|---|
| `recall` | 金标准事实命中比例 | + |
| `precision` | 预测事实命中比例 | + |
| `empty_correct` | 该空的时候空了 | + |
| `forbidden` | 命中违禁关键词（瞬时状态等） | − |
| `guard_drop` | 被护栏丢掉的条数（无效动作） | − |
| `parse_error` | 输出不是合法 JSON | − |

`guard_drop` 是这个项目和普通抽取任务的区别：护栏在生产里会拦住这些条目，
所以对策略来说它们就是**做了无用功**，应该被罚——否则策略会学成「先乱写，
反正护栏会兜底」。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..eval.matcher import hits, match
from ..memory.extract import ParseError, parse_extraction
from ..memory.guards import apply_guards


@dataclass(frozen=True)
class RewardWeights:
    recall: float = 1.0
    precision: float = 0.5
    empty_correct: float = 0.5
    forbidden: float = 1.0
    guard_drop: float = 0.2
    parse_error: float = 1.0


DEFAULT_WEIGHTS = RewardWeights()

DEFAULT_GUARDS = {
    "grounding": True,
    "grounding_facts": False,
    "grounding_loops": True,
    "example_leak": True,
    "speech_act": True,
    "subject": True,
    "predicate_guard": True,
    "due_guard": True,
    "object_guard": True,
    "habit_guard": True,
    "kind_repair": True,
}


def _flat_keys(keys) -> list[str]:
    """金标准的 keys 可能是 `["插画师"]`，也可能是 `[["面试"]]`（按组）。都摊平。"""
    out: list[str] = []
    for key in keys or []:
        if isinstance(key, (list, tuple)):
            out.extend(str(k) for k in key)
        else:
            out.append(str(key))
    return [k for k in out if k.strip()]


def gold_of(turn: dict) -> tuple[list[dict], list[dict]]:
    """从一条用例里取金标准（facts / loops），keys 统一摊平。"""
    facts = [{"kind": f.get("kind", "user_fact"), "keys": _flat_keys(f.get("keys"))} for f in turn.get("facts") or []]
    loops = [{"keys": _flat_keys(l.get("keys"))} for l in turn.get("loops") or []]
    return facts, loops


def turn_reward(
    turn: dict,
    raw_output: str,
    *,
    weights: RewardWeights = DEFAULT_WEIGHTS,
    guards: dict | None = None,
    empty_bonus: bool = True,
) -> dict:
    """给一次抽取动作打分。返回 `{"reward": float, "parts": {...}, "detail": {...}}`。

    `turn` 是评估用例的形状：`user` / `assistant` / `facts` / `loops` / `forbidden`。

    `empty_bonus=False` 用于「这一轮没有逐轮金标准、但确实该记住点什么」的场景
    （长程场景只有 `expect_memory`）：否则「什么都不抽」会白拿 `empty_correct` 的加分，
    策略会学成躺平。
    """
    user = str(turn.get("user") or "")
    gold_facts, gold_loops = gold_of(turn)
    forbidden = [str(k) for k in (turn.get("forbidden") or [])]
    forbidden_loops = [str(k) for k in (turn.get("forbidden_loops") or [])]

    parts = {
        "recall": 0.0,
        "precision": 0.0,
        "empty_correct": 0.0,
        "forbidden": 0.0,
        "guard_drop": 0.0,
        "parse_error": 0.0,
    }
    detail: dict = {"gold_facts": len(gold_facts), "gold_loops": len(gold_loops)}

    try:
        facts, _episodes, loops, parse_warnings = parse_extraction(raw_output)
    except ParseError as err:
        parts["parse_error"] = 1.0
        detail["error"] = str(err)[:200]
        reward = -weights.parse_error
        return {"reward": reward, "parts": parts, "detail": detail}

    flags = dict(DEFAULT_GUARDS if guards is None else guards)
    kept_facts, kept_loops, guard_warnings = apply_guards(facts, loops, user, **flags)
    dropped = (len(facts) - len(kept_facts)) + (len(loops) - len(kept_loops))
    # 瞬时状态 / 身份猜测是在 parse_extraction 里就被降级或丢弃的（不在 facts 里），
    # 只看 apply_guards 会漏掉它们——策略写「用户状态好困」就完全不挨罚。
    # 所以解析阶段的告警也要算成无效动作。
    parse_dropped = sum(
        1 for warning in parse_warnings if "降级为 episode" in warning or "身份猜测" in warning
    )
    dropped += parse_dropped
    parts["guard_drop"] = float(dropped)
    detail["guard_warnings"] = guard_warnings[:10]
    detail["parse_warnings"] = parse_warnings[:10]

    fact_match = match(kept_facts, gold_facts, text_key="statement")
    loop_match = match(kept_loops, gold_loops, text_key="intent", kind_key=None)

    matched_gold = len(fact_match.pairs) + len(loop_match.pairs)
    gold_total = len(gold_facts) + len(gold_loops)
    pred_total = len(kept_facts) + len(kept_loops)
    matched_pred = len({i for i, _ in fact_match.pairs}) + len({i for i, _ in loop_match.pairs})

    if gold_total:
        parts["recall"] = matched_gold / gold_total
    if pred_total:
        parts["precision"] = matched_pred / pred_total
    if gold_total == 0 and pred_total == 0 and empty_bonus:
        parts["empty_correct"] = 1.0

    forbidden_hits = sum(
        1
        for index, pred in enumerate(kept_facts)
        if index not in {i for i, _ in fact_match.pairs} and hits(str(pred.get("statement") or ""), forbidden)
    )
    forbidden_hits += sum(
        1
        for index, pred in enumerate(kept_loops)
        if index not in {i for i, _ in loop_match.pairs}
        and hits(str(pred.get("intent") or ""), forbidden_loops)
    )
    parts["forbidden"] = float(forbidden_hits)

    reward = (
        weights.recall * parts["recall"]
        + weights.precision * parts["precision"]
        + weights.empty_correct * parts["empty_correct"]
        - weights.forbidden * parts["forbidden"]
        - weights.guard_drop * parts["guard_drop"]
        - weights.parse_error * parts["parse_error"]
    )
    detail.update(
        {
            "pred_facts": len(kept_facts),
            "pred_loops": len(kept_loops),
            "matched_gold": matched_gold,
            "matched_pred": matched_pred,
        }
    )
    return {"reward": reward, "parts": parts, "detail": detail}
