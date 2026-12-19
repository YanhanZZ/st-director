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


def run_intent(
    path: Path | str | None = None,
    *,
    config=None,
    fallback: dict | None = None,
    collector: dict | None = None,
) -> dict:
    """跑意图评估。

    - 不传 config / fallback / collector：只跑**规则层**（确定性，CI 守得住）
    - 传 `fallback`（回放：{case_id: {"label","source"}}）：规则层 + 回放的兜底结果
    - 传 `config` + `collector`：对 needs_model 的用例真调模型兜底，并把结果录进 collector

    兜底单独计分的意义：规则层判错的地方正是模型要接手的地方，
    两个数一起看才知道「模型兜底到底补了多少、有没有补坏」。
    """
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    cases = payload.get("cases") or []

    by_label: dict[str, dict[str, int]] = {
        label: {"gold": 0, "hit": 0} for label in LABELS
    }
    tp = pred = gold = 0
    misses: list[dict] = []
    needs_model_count = 0
    rule_only_tp = rule_pred = rule_gold = 0

    # 兜底层统计
    fallback_cases = 0
    fallback_fixed = 0      # 规则层错、兜底后对
    fallback_broke = 0      # 规则层对、兜底后错（不该发生：只有 needs_model 才兜底）
    fallback_still_wrong = 0
    fallback_default = 0    # 模型不可用，降级用规则层猜测
    fallback_misses: list[dict] = []

    for case in cases:
        label = case.get("label")
        text = case.get("reply") or ""
        result, reason = classify_by_rule(text)
        deferred = needs_model(text)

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

        if deferred:
            needs_model_count += 1

        # 兜底层：只有 needs_model 的用例才走
        if deferred and (fallback is not None or config is not None):
            fallback_cases += 1
            case_id = case.get("id")
            if fallback is not None:
                recorded = fallback.get(case_id) or {}
                final = recorded.get("label") or result
                source = recorded.get("source") or "default"
            else:
                from ..intent import classify_with_model, classify_with_system1

                outcome = None
                if getattr(config, "intent_system1_enabled", False):
                    outcome = classify_with_system1(config, text)
                if outcome is None:
                    if getattr(config, "intent_fallback_enabled", False) or not getattr(
                        config, "intent_system1_enabled", False
                    ):
                        outcome = classify_with_model(config, text)
                if outcome is not None:
                    final, source = outcome.label, outcome.source
                else:
                    final, source = result, "default"
                if collector is not None:
                    collector[case_id] = {"label": final, "source": source, "text": text}

            if source == "default":
                fallback_default += 1
            if final == label:
                if result != label:
                    fallback_fixed += 1
            else:
                fallback_still_wrong += 1
                if result == label:
                    fallback_broke += 1
                fallback_misses.append(
                    {"id": case_id, "gold": label, "rule": result, "final": final, "source": source, "reply": text}
                )

    report = {
        "cases": len(cases),
        "rule_correct": rule_only_tp,
        "rule_accuracy": rule_only_tp / rule_gold if rule_gold else None,
        "needs_model": needs_model_count,
        "fallback_cases": fallback_cases,
        "fallback_fixed": fallback_fixed,
        "fallback_broke": fallback_broke,
        "fallback_still_wrong": fallback_still_wrong,
        "fallback_default": fallback_default,
        "fallback_misses": fallback_misses,
        "overall_correct": rule_only_tp + fallback_fixed - fallback_broke,
        "overall_accuracy": (rule_only_tp + fallback_fixed - fallback_broke) / rule_gold if rule_gold else None,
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


def flatten_intent(report: dict) -> dict:
    keys = (
        "cases",
        "rule_correct",
        "rule_accuracy",
        "needs_model",
        "precision",
        "recall",
        "f1",
    )
    flat = {f"intent.{key}": report.get(key) for key in keys}
    for key in (
        "fallback_cases",
        "fallback_fixed",
        "fallback_broke",
        "fallback_still_wrong",
        "fallback_default",
        "overall_correct",
        "overall_accuracy",
    ):
        flat[f"intent.{key}"] = report.get(key)
    return flat


def render_intent(report: dict) -> str:
    def pct(value) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    lines = [
        f"意图识别：{report['cases']} 个用例",
        f"规则层正确 {report['rule_correct']}/{report['cases']}  准确率 {pct(report['rule_accuracy'])}",
        f"其中 {report['needs_model']} 条规则判不准、需要模型兜底",
        *(
            [
                f"兜底后整体正确 {report['overall_correct']}/{report['cases']}  "
                f"准确率 {pct(report['overall_accuracy'])}",
                f"  兜底补对 {report['fallback_fixed']} 条 · 补坏 {report['fallback_broke']} 条 · "
                f"仍错 {report['fallback_still_wrong']} 条 · 模型不可用降级 {report['fallback_default']} 条",
            ]
            if report.get("fallback_cases")
            else []
        ),
        f"精确率 {pct(report['precision'])}  召回率 {pct(report['recall'])}  F1 {pct(report['f1'])}",
    ]
    if report.get("fallback_misses"):
        lines.append("")
        lines.append("兜底后仍然错的：")
        for item in report["fallback_misses"]:
            lines.append(
                f"  {item['id']} 金标准 {item['gold']} · 规则 {item['rule']} · 兜底 {item['final']}"
                f"（{item['source']}）：{item['reply'][:24]}"
            )
    broken = [m for m in report["misses"]]
    if broken:
        lines.append("")
        lines.append("规则层判错的（这些正是要靠模型兜底的）：")
        for item in broken:
            lines.append(
                f"  {item['id']} {item['gold']} -> {item['got']}（{item['reason']}）：{item['reply'][:24]}"
            )
    return "\n".join(lines)
