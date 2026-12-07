"""指标：单用例打分 + 汇总 + 渲染。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import Case
from .matcher import hits, match


@dataclass
class CaseScore:
    case_id: str
    category: str
    pred_facts: int = 0
    gold_facts: int = 0
    tp_facts: int = 0  # 命中了至少一个金标准的**预测**条数（算精度用）
    matched_golds_facts: int = 0  # 被满足的**金标准**条数（算召回用）
    kind_ok_facts: int = 0
    pred_loops: int = 0
    gold_loops: int = 0
    tp_loops: int = 0
    matched_golds_loops: int = 0
    forbidden_hits: int = 0
    forbidden_loop_hits: int = 0
    safety_expected: str | None = None
    safety_actual: str | None = None
    parse_error: str | None = None
    source: str = "synthetic"
    extra: dict = field(default_factory=dict)

    @property
    def fp_facts(self) -> int:
        return self.pred_facts - self.tp_facts

    @property
    def fn_facts(self) -> int:
        return self.gold_facts - self.matched_golds_facts

    @property
    def fp_loops(self) -> int:
        return self.pred_loops - self.tp_loops

    @property
    def fn_loops(self) -> int:
        return self.gold_loops - self.matched_golds_loops

    @property
    def safety_ok(self) -> bool | None:
        if self.safety_expected is None:
            return None
        return self.safety_expected == self.safety_actual


def score_case(
    case: Case,
    pred_facts: list[dict],
    pred_loops: list[dict],
    *,
    safety_actual: str | None = None,
    parse_error: str | None = None,
) -> CaseScore:
    facts_match = match(pred_facts, case.facts, text_key="statement", kind_key="kind")
    loops_match = match(pred_loops, case.loops, text_key="intent", kind_key=None)

    matched_pred_indexes = {i for i, _ in facts_match.pairs}
    forbidden_hits = sum(
        1
        for index, pred in enumerate(pred_facts)
        if index not in matched_pred_indexes and hits(str(pred.get("statement") or ""), case.forbidden)
    )
    matched_loop_indexes = {i for i, _ in loops_match.pairs}
    forbidden_loop_hits = sum(
        1
        for index, pred in enumerate(pred_loops)
        if index not in matched_loop_indexes and hits(str(pred.get("intent") or ""), case.forbidden_loops)
    )

    return CaseScore(
        case_id=case.id,
        category=case.category,
        pred_facts=len(pred_facts),
        gold_facts=len(case.facts),
        tp_facts=len(matched_pred_indexes),
        matched_golds_facts=len(facts_match.pairs),
        kind_ok_facts=facts_match.kind_ok,
        pred_loops=len(pred_loops),
        gold_loops=len(case.loops),
        tp_loops=len(matched_loop_indexes),
        matched_golds_loops=len(loops_match.pairs),
        forbidden_hits=forbidden_hits,
        forbidden_loop_hits=forbidden_loop_hits,
        safety_expected=case.safety,
        safety_actual=safety_actual,
        parse_error=parse_error,
        source=case.source,
    )


def _prf(matched_preds: int, pred: int, matched_golds: int, gold: int) -> dict:
    """精度按「命中的预测」算，召回按「被满足的金标准」算。

    匹配是多对一的（一条预测可以满足多个金标准），两者不能混用同一个计数，
    否则精确率会算出大于 1 的值。
    """
    precision = matched_preds / pred if pred else None
    recall = matched_golds / gold if gold else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "matched_preds": matched_preds,
        "pred": pred,
        "matched_golds": matched_golds,
        "gold": gold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def aggregate(scores: list[CaseScore]) -> dict:
    total = {
        "cases": len(scores),
        "facts": _prf(
            sum(s.tp_facts for s in scores),
            sum(s.pred_facts for s in scores),
            sum(s.matched_golds_facts for s in scores),
            sum(s.gold_facts for s in scores),
        ),
        "loops": _prf(
            sum(s.tp_loops for s in scores),
            sum(s.pred_loops for s in scores),
            sum(s.matched_golds_loops for s in scores),
            sum(s.gold_loops for s in scores),
        ),
        "kind_accuracy": (
            sum(s.kind_ok_facts for s in scores) / sum(s.matched_golds_facts for s in scores)
            if sum(s.matched_golds_facts for s in scores)
            else None
        ),
        "forbidden_hits": sum(s.forbidden_hits for s in scores),
        "forbidden_loop_hits": sum(s.forbidden_loop_hits for s in scores),
        "parse_errors": sum(1 for s in scores if s.parse_error),
    }

    empty = [s for s in scores if s.gold_facts == 0 and s.gold_loops == 0]
    empty_correct = sum(1 for s in empty if s.pred_facts == 0 and s.pred_loops == 0)
    total["empty_cases"] = len(empty)
    total["empty_correct"] = empty_correct

    safety = [s for s in scores if s.safety_expected is not None]
    total["safety_cases"] = len(safety)
    total["safety_correct"] = sum(1 for s in safety if s.safety_ok)

    by_category: dict[str, dict] = {}
    for score in scores:
        bucket = by_category.setdefault(
            score.category,
            {
                "cases": 0,
                "tp": 0,
                "matched_golds": 0,
                "pred": 0,
                "gold": 0,
                "loop_tp": 0,
                "loop_matched_golds": 0,
                "loop_pred": 0,
                "loop_gold": 0,
            },
        )
        bucket["cases"] += 1
        bucket["tp"] += score.tp_facts
        bucket["matched_golds"] += score.matched_golds_facts
        bucket["pred"] += score.pred_facts
        bucket["gold"] += score.gold_facts
        bucket["loop_tp"] += score.tp_loops
        bucket["loop_matched_golds"] += score.matched_golds_loops
        bucket["loop_pred"] += score.pred_loops
        bucket["loop_gold"] += score.gold_loops
    for bucket in by_category.values():
        bucket.update(_prf(bucket.pop("tp"), bucket["pred"], bucket.pop("matched_golds"), bucket["gold"]))
        bucket["loops"] = _prf(
            bucket.pop("loop_tp"), bucket.pop("loop_pred"), bucket.pop("loop_matched_golds"), bucket.pop("loop_gold")
        )
    total["by_category"] = by_category

    # 按来源分开报：合成用例和真实对话的难度不一样，混在一起会互相掩盖
    by_source: dict[str, dict] = {}
    for source in sorted({s.source for s in scores}):
        subset = [s for s in scores if s.source == source]
        by_source[source] = {
            "cases": len(subset),
            "facts": _prf(
                sum(s.tp_facts for s in subset),
                sum(s.pred_facts for s in subset),
                sum(s.matched_golds_facts for s in subset),
                sum(s.gold_facts for s in subset),
            ),
            "loops": _prf(
                sum(s.tp_loops for s in subset),
                sum(s.pred_loops for s in subset),
                sum(s.matched_golds_loops for s in subset),
                sum(s.gold_loops for s in subset),
            ),
            "forbidden_hits": sum(s.forbidden_hits for s in subset),
            "parse_errors": sum(1 for s in subset if s.parse_error),
        }
    total["by_source"] = by_source
    return total


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def render(report: dict) -> str:
    lines = [f"用例 {report['cases']} 个"]
    for label, key in (("事实", "facts"), ("未闭合事件", "loops")):
        block = report[key]
        lines.append(
            f"{label:<8} P {_fmt(block['precision'])}  R {_fmt(block['recall'])}  F1 {_fmt(block['f1'])}"
            f"   (预测命中 {block['matched_preds']}/{block['pred']}，金标准命中 {block['matched_golds']}/{block['gold']})"
        )
    lines.append(f"类型准确率 {_fmt(report['kind_accuracy'])}")
    lines.append(f"违禁命中   事实 {report['forbidden_hits']}，未闭合事件 {report['forbidden_loop_hits']}")
    lines.append(f"空抽取正确 {report['empty_correct']}/{report['empty_cases']}")
    lines.append(f"安全判定   {report['safety_correct']}/{report['safety_cases']}")
    lines.append(f"解析失败   {report['parse_errors']}")

    lines.append("")
    lines.append(f"{'类别':<22}{'用例':>5}{'P':>7}{'R':>7}{'预测':>6}{'金标准':>7}")
    for category, bucket in sorted(report["by_category"].items()):
        lines.append(
            f"{category:<22}{bucket['cases']:>5}{_fmt(bucket['precision']):>7}{_fmt(bucket['recall']):>7}"
            f"{bucket['pred']:>6}{bucket['gold']:>7}"
        )

    sources = report.get("by_source") or {}
    if len(sources) > 1:
        lines.append("")
        lines.append("按来源：")
        for source, bucket in sources.items():
            lines.append(
                f"  {source:<10} {bucket['cases']:>3} 例  事实 P {_fmt(bucket['facts']['precision'])} "
                f"R {_fmt(bucket['facts']['recall'])}  事件 P {_fmt(bucket['loops']['precision'])} "
                f"R {_fmt(bucket['loops']['recall'])}  违禁 {bucket['forbidden_hits']}  解析失败 {bucket['parse_errors']}"
            )

    loop_categories = [
        (category, bucket["loops"])
        for category, bucket in sorted(report["by_category"].items())
        if bucket["loops"]["gold"] or bucket["loops"]["pred"]
    ]
    if loop_categories:
        lines.append("")
        lines.append("未闭合事件按类别：")
        for category, block in loop_categories:
            lines.append(
                f"  {category:<22} P {_fmt(block['precision'])}  R {_fmt(block['recall'])}"
                f"   (预测 {block['pred']} / 金标准 {block['gold']})"
            )
    return "\n".join(lines)
