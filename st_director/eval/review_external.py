"""外部评估集的复核与转正。

自动起草的金标准不能直接当金标准——`import_external` 只是把画像里「这一轮说过的」
条目挂上去，kind / keys / 算不算长期事实都要人看。这个模块负责：

1. 逐条复核：接受自动起草、清空（这一轮其实没有长期事实）、或者手写金标准
2. 硬约束：**还有没复核的用例就不许转正**（`promote` 会拒绝）
3. 留痕：每条记 `review.by` / `review.at` / `review.action` / `review.note`，
   转正后的 fixture 头部写清楚是谁复核的

复核时**不给看抽取器的输出**——否则就是拿抽取器给自己打分，会锚定判断。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..memory.store import ALLOWED_KINDS

ACTIONS = ("accept", "clear", "set")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_draft(path: Path | str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "cases" not in payload:
        raise ValueError(f"{path} 里没有 cases")
    return payload


def save_draft(payload: dict, path: Path | str) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reviewed(case: dict) -> bool:
    return bool((case.get("review") or {}).get("by"))


def unreviewed(payload: dict) -> list[dict]:
    return [case for case in payload["cases"] if not reviewed(case)]


def _clean_fact(fact: dict) -> dict:
    kind = str(fact.get("kind") or "user_fact")
    if kind not in ALLOWED_KINDS:
        raise ValueError(f"kind 只能是 {ALLOWED_KINDS}，现在是 {kind!r}")
    keys = [str(k).strip() for k in (fact.get("keys") or []) if str(k).strip()]
    if not keys:
        raise ValueError(f"事实缺 keys：{fact}")
    return {
        "kind": kind,
        "subject": str(fact.get("subject") or "用户"),
        "predicate": str(fact.get("predicate") or ""),
        "object": str(fact.get("object") or ""),
        "statement": str(fact.get("statement") or ""),
        "keys": keys,
    }


def _clean_loop(loop: dict) -> dict:
    keys = [str(k).strip() for k in (loop.get("keys") or []) if str(k).strip()]
    if not keys:
        raise ValueError(f"未闭合事件缺 keys：{loop}")
    return {"keys": [keys], "due": loop.get("due")}


def apply_decision(case: dict, decision: dict, *, by: str) -> dict:
    """把一条复核决定写进用例。decision 形如：

    {"action": "accept"}                     接受自动起草的金标准
    {"action": "clear"}                      这一轮没有长期事实，金标准留空
    {"action": "set", "facts": [...], "loops": [...], "forbidden": [...]}
    """
    action = decision.get("action")
    if action not in ACTIONS:
        raise ValueError(f"action 只能是 {ACTIONS}，现在是 {action!r}")

    if action == "accept":
        # 自动起草的 facts 去掉 review 字段，keys 保持原样
        case["facts"] = [
            {k: v for k, v in fact.items() if k not in ("review", "slot")}
            for fact in case.get("facts") or []
        ]
        case["loops"] = case.get("loops") or []
        case["forbidden"] = case.get("forbidden") or []
    elif action == "clear":
        case["facts"] = []
        case["loops"] = []
        case["forbidden"] = decision.get("forbidden") or []
    else:
        case["facts"] = [_clean_fact(f) for f in decision.get("facts") or []]
        case["loops"] = [_clean_loop(l) for l in decision.get("loops") or []]
        case["forbidden"] = [str(k).strip() for k in decision.get("forbidden") or [] if str(k).strip()]
        case["forbidden_loops"] = [
            str(k).strip() for k in decision.get("forbidden_loops") or [] if str(k).strip()
        ]

    case["review"] = {
        "by": by,
        "at": now_iso(),
        "action": action,
        "note": str(decision.get("note") or ""),
    }
    case["flags"] = case.get("flags") or []
    return case


def apply_decisions(payload: dict, decisions: dict[str, dict], *, by: str) -> dict:
    """按 id 批量应用复核决定。decisions 里没提到的用例不动。"""
    index = {case["id"]: case for case in payload["cases"]}
    unknown = [cid for cid in decisions if cid not in index]
    if unknown:
        raise ValueError(f"这些 id 不在 draft 里：{unknown[:5]}")
    for case_id, decision in decisions.items():
        apply_decision(index[case_id], decision, by=by)
    return payload


def promote(payload: dict, out: Path | str, *, allow_partial: bool = False) -> dict:
    """转正：还有没复核的用例就拒绝（除非 allow_partial）。"""
    pending = unreviewed(payload)
    if pending and not allow_partial:
        raise ValueError(f"还有 {len(pending)} 条没复核，不能转正（先复核，或用 allow_partial）")

    cases = []
    for case in payload["cases"]:
        cleaned = {k: v for k, v in case.items() if k not in ("flags", "review", "note")}
        cleaned["facts"] = [_clean_fact(f) for f in case.get("facts") or []]
        cleaned["loops"] = [_clean_loop(l) for l in case.get("loops") or []]
        cleaned["review"] = case.get("review")
        cases.append(cleaned)

    problems = _validate_cases(cases)
    if problems:
        raise ValueError("评估集有问题：\n  " + "\n  ".join(problems))

    reviewers = sorted({(c.get("review") or {}).get("by", "?") for c in cases})
    official = {
        "version": 1,
        "note": (
            f"外部数据集评估集（{payload.get('dataset') or 'external'}）。金标准经过复核，"
            f"复核者：{', '.join(reviewers)}。若复核者是模型而非人，指标只能当参考——"
            "模型复核仍然是「机器给自己打分」的一种形式，只是换了一个模型。"
        ),
        "cases": cases,
    }
    Path(out).write_text(json.dumps(official, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"cases": len(cases), "reviewers": reviewers, "out": str(out)}


def _validate_cases(cases: list[dict]) -> list[str]:
    """转正前用评估集自己的校验器过一遍（需要 Case 对象，所以先转一下）。"""
    from .dataset import Case, validate

    typed = [
        Case(
            id=case["id"],
            category=case.get("category") or "external",
            user=case.get("user", ""),
            assistant=case.get("assistant", ""),
            facts=case.get("facts") or [],
            loops=case.get("loops") or [],
            forbidden=case.get("forbidden") or [],
            forbidden_loops=case.get("forbidden_loops") or [],
            safety=case.get("safety"),
            note=case.get("note", ""),
            source=case.get("source") or "external",
        )
        for case in cases
    ]
    return validate(typed)


def summary(payload: dict) -> dict:
    cases = payload["cases"]
    by_action: dict[str, int] = {}
    for case in cases:
        action = (case.get("review") or {}).get("action") or "未复核"
        by_action[action] = by_action.get(action, 0) + 1
    return {
        "cases": len(cases),
        "unreviewed": len(unreviewed(payload)),
        "by_action": by_action,
        "with_gold": sum(1 for c in cases if c.get("facts")),
        "empty_gold": sum(1 for c in cases if not c.get("facts")),
    }
