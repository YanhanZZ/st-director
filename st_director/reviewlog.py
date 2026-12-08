"""被审核标记过的回复。

轨迹日志是 append-only 的事实记录，审核结论写进每轮的 `signals`。
这里提供一个查询：把标记过的回复捞出来给面板显示。

为什么单独一个模块而不是直接扫日志：扫日志的逻辑要复用 `memory/runner.py` 的
`iter_records`（坏行跳过、按时间顺序），而 runner 在 memory 包里、这里在根包，
反向 import 会绕成环，所以把查询逻辑放在根包、runner 只提供读取。
"""

from __future__ import annotations

from pathlib import Path

from .memory.runner import iter_records

# 审核结论在 signals 里的字段名
SIGNAL_KEYS = ("review_blocked", "review_kinds", "review_hard", "review_findings", "review_detail")


def flagged_turns(log_dir: Path | str, limit: int = 50) -> list[dict]:
    """捞出被标记过的回复，最近的排前面。

    只捞「确实发现了问题」的——`review_clean` 的不算，那些是正常的。
    """
    found: list[dict] = []
    for record in iter_records(Path(log_dir)):
        signals = record.get("signals")
        if not isinstance(signals, dict):
            continue
        # 重试修好的也算——用户要知道「这里曾经出过问题」，只是已经被修掉了。
        if not (
            signals.get("review_blocked")
            or signals.get("review_kinds")
            or signals.get("review_retried")
        ):
            continue
        response = record.get("response") or {}
        found.append(
            {
                "turn_id": record.get("turn_id"),
                "ts": record.get("ts_start"),
                "kinds": signals.get("review_kinds") or [],
                "hard": signals.get("review_hard") or 0,
                # findings 是最终状态的问题；first_findings 是重试前发现过的
                "findings": signals.get("review_detail") or [],
                "first_findings": signals.get("review_first_detail") or [],
                "retried": bool(signals.get("review_retried")),
                "retry_fixed": bool(signals.get("review_retry_fixed")),
                "reply": response.get("content") or "",
            }
        )
    found.reverse()
    return found[:limit]
