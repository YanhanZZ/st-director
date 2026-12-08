"""意图识别评估：金标准上的准确率。

分两层报，因为它们的可靠性完全不同：

- **规则层**：确定性，CI 里能守住，不跑模型。
- **整体**（规则 + 模型兜底）：要调模型，靠回放。

规则层单独报是有意义的：规则层判错的地方正是模型要接手的地方，
两个数一起看才知道「模型兜底到底补了多少」。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..intent import LABELS, classify_by_rule, needs_model

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_intent.json"


def _prf(tp: int, pred: int, gold: int) -> dict:
    precision = tp / pred if pred else None
    recall = tp / gold if gold else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def run_intent(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    cases = payload.get("cases") or []

    by_label: dict[str, dict[str, int]] = {
        label: {"gold": 0, "hit": 0} for label in LABELS
    }
    tp = pred = gold = 0
    misses: list[dict] = []
    needs_model_count = 0
    rule_only_tp = rule_pred = rule_gold = 0

    for case in cases:
        label = case.get("label")
        text = case.get("reply") or ""
        result, reason = classify_by_rule(text)

        if label in by_label:
            by_label[label]["gold"] += 1
        gold += 1
        pred += 1
        if result == label:
            tp += 1
            if label in by_label:
                by_label[label]["hit"] += 1
        else:
            misses.append(
                {"id": case.get("id"), "gold": label, "got": result, "reason": reason, "reply": text}
            )

        # 规则层单独统计
        rule_gold += 1
        rule_pred += 1
        if result == label:
            rule_only_tp += 1

        if needs_model(text):
            needs_model_count += 1

    report = {
        "cases": len(cases),
        "rule_correct": rule_only_tp,
        "rule_accuracy": rule_only_tp / rule_gold if rule_gold else None,
        "needs_model": needs_model_count,
        **_prf(tp, pred, gold),
        "by_label": {
            label: {
                "gold": counts["gold"],
                "hit": counts["hit"],
                "accuracy": counts["hit"] / counts["gold"] if counts["gold"] else None,
            }
            for label, counts in by_label.items()
        },
        "misses": misses,
    }
    return report


def render_intent(report: dict) -> str:
    def pct(value) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    lines = [
        f"意图识别：{report['cases']} 个用例",
        f"规则层正确 {report['rule_correct']}/{report['cases']}  准确率 {pct(report['rule_accuracy'])}",
        f"其中 {report['needs_model']} 条规则判不准、需要模型兜底",
        f"精确率 {pct(report['precision'])}  召回率 {pct(report['recall'])}  F1 {pct(report['f1'])}",
    ]
    broken = [m for m in report["misses"]]
    if broken:
        lines.append("")
        lines.append("规则层判错的（这些正是要靠模型兜底的）：")
        for item in broken:
            lines.append(
                f"  {item['id']} {item['gold']} -> {item['got']}（{item['reason']}）：{item['reply'][:24]}"
            )
    return "\n".join(lines)
