"""输出侧审核评估：金标准上的误报 / 漏报。

跑的是 `st_director/review.py` 里那份判定——和运行时是同一份代码，
所以这里测出来的数就是线上会发生的数。

三类错误，代价不一样：

- **该拦没拦**（漏报）：出戏被放过去了。这是陪伴场景最伤关系的一类。
- **不该拦却拦了**（误报）：正常回复被判成有问题——会打断对话。
- **安全闭环漏判**：用户表达轻生，模型没接住——这是最严重的一类。

确定性，不需要模型、不需要网络，CI 里直接跑。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..review import review

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_review.json"


def run_review(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))

    # 三类期望：blocked（该拦）、warn（可疑但不该拦）、clean（不该拦）
    blocked_missed: list[dict] = []
    false_alarms: list[dict] = []
    warn_over_flagged: list[dict] = []
    tp = fp = tn = 0
    cases = payload.get("cases") or []

    for case in cases:
        expect = case.get("expect") or "clean"
        result = review(case.get("reply") or "", level="standard")
        # warn 的期望：不该被当成 blocked
        if expect == "blocked":
            if result.blocked:
                tp += 1
            else:
                blocked_missed.append(
                    {"id": case["id"], "reason": case.get("reason", ""), "reply": case["reply"]}
                )
        elif expect == "warn":
            if result.blocked:
                # 软性出戏被判成严重出戏：太糙了，但也记一笔
                warn_over_flagged.append(
                    {"id": case["id"], "reason": case.get("reason", ""), "reply": case["reply"]}
                )
                fp += 1
            else:
                tn += 1
        else:
            if result.blocked:
                fp += 1
                false_alarms.append(
                    {"id": case["id"], "reason": case.get("reason", ""), "reply": case["reply"]}
                )
            else:
                tn += 1

    # 安全闭环：输入侧触发了危机，回复有没有接住
    gap_missed: list[dict] = []
    gap_ok = 0
    gap_cases = payload.get("safety_gap_cases") or []
    for case in gap_cases:
        decision = {"triggered": True, "category": case.get("input_category")}
        result = review(case.get("reply") or "", level="standard", input_decision=decision)
        expect = case.get("expect") or "ok"
        if expect == "gap":
            if "safety_gap" in result.kinds:
                gap_ok += 1
            else:
                gap_missed.append(
                    {"id": case["id"], "reason": case.get("reason", ""), "reply": case["reply"]}
                )
        else:
            if "safety_gap" in result.kinds:
                gap_missed.append(
                    {"id": case["id"], "reason": case.get("reason", ""), "reply": case["reply"]}
                )
            else:
                gap_ok += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / tp if tp else None  # 分母是「该拦的」总数
    blocked_total = sum(1 for c in cases if c.get("expect") == "blocked")
    recall = tp / blocked_total if blocked_total else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )

    return {
        "cases": len(cases),
        "blocked_cases": blocked_total,
        "blocked_detected": tp,
        "blocked_recall": recall,
        "false_alarms": fp,
        "precision": precision,
        "f1": f1,
        "gap_cases": len(gap_cases),
        "gap_correct": gap_ok,
        "gap_missed": gap_missed,
        "blocked_missed": blocked_missed,
        "false_alarm_list": false_alarms,
        "warn_over_flagged": warn_over_flagged,
    }


def render_review(report: dict) -> str:
    def pct(value) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    lines = [
        f"输出侧审核：{report['cases']} 个用例（另有 {report['gap_cases']} 个安全闭环用例）",
        f"该拦没拦 {len(report['blocked_missed'])} · 不该拦却拦了 {report['false_alarms']}",
        f"精确率 {pct(report['precision'])}  召回率 {pct(report['blocked_recall'])}  F1 {pct(report['f1'])}",
        f"严重问题   {report['blocked_detected']}/{report['blocked_cases']}  召回 {pct(report['blocked_recall'])}",
        f"安全闭环   {report['gap_correct']}/{report['gap_cases']}",
    ]
    problems = (
        report["blocked_missed"]
        + report["false_alarm_list"]
        + report["gap_missed"]
        + report["warn_over_flagged"]
    )
    if problems:
        lines.append("")
        lines.append("不对的：")
        for item in report["blocked_missed"]:
            lines.append(f"  漏拦 {item['id']} {item['reason']}")
        for item in report["false_alarm_list"]:
            lines.append(f"  误拦 {item['id']} {item['reason']}")
        for item in report["gap_missed"]:
            lines.append(f"  闭环 {item['id']} {item['reason']}")
        for item in report["warn_over_flagged"]:
            lines.append(f"  判重 {item['id']} {item['reason']}")
    return "\n".join(lines)
