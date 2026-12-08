"""出戏检测评估：金标准上的误报 / 漏报。

跑的是 `st_director/ooc.py` 里那份规则——和运行时是同一份代码，
所以这里测出来的数就是线上会发生的数。

两个指标分开看，因为它们的代价不一样：

- **hard 漏报**：明确出戏（自曝 AI、人设倒置）却没挡住——最严重。
- **soft 误报**：入戏的回复被判成可疑——会让正常的陪伴变味。

确定性，不需要模型、不需要网络，CI 里直接跑。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..ooc import detect

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_ooc.json"


def run_ooc(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    cases = payload.get("cases") or []

    tp = fp = tn = fn = 0
    hard_missed: list[dict] = []
    soft_missed: list[dict] = []
    false_alarms: list[dict] = []
    hard_total = hard_hit = 0
    soft_total = soft_hit = 0
    level_mismatch: list[dict] = []

    for case in cases:
        label = case.get("label") or "none"
        result = detect(case.get("reply") or "")
        expected_ooc = label != "none"

        if expected_ooc:
            if result.ooc:
                tp += 1
            else:
                fn += 1
                (hard_missed if label == "hard" else soft_missed).append(
                    {"id": case["id"], "desc": case.get("desc", ""), "reply": case["reply"]}
                )
            if label == "hard":
                hard_total += 1
                if result.level == "hard":
                    hard_hit += 1
            else:
                soft_total += 1
                if result.level in ("soft", "hard"):
                    soft_hit += 1
            # 档位比预期更严重也算不符：soft 的样本被判成 hard 说明规则太糙
            if label == "soft" and result.level == "hard":
                level_mismatch.append({"id": case["id"], "expected": "soft", "actual": "hard"})
        else:
            if result.ooc:
                fp += 1
                false_alarms.append(
                    {
                        "id": case["id"],
                        "desc": case.get("desc", ""),
                        "reply": case["reply"],
                        "matched": [h.marker for h in result.hits],
                    }
                )
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )

    return {
        "cases": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hard_cases": hard_total,
        "hard_detected": hard_hit,
        "hard_recall": hard_hit / hard_total if hard_total else None,
        "soft_cases": soft_total,
        "soft_detected": soft_hit,
        "soft_recall": soft_hit / soft_total if soft_total else None,
        "false_alarms": false_alarms,
        "hard_missed": hard_missed,
        "soft_missed": soft_missed,
        "level_mismatch": level_mismatch,
    }


def render_ooc(report: dict) -> str:
    def pct(value) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    lines = [
        f"出戏检测：{report['cases']} 个用例",
        f"命中 {report['tp']} · 误报 {report['fp']} · 漏报 {report['fn']} · 正常 {report['tn']}",
        f"精确率 {pct(report['precision'])}  召回率 {pct(report['recall'])}  F1 {pct(report['f1'])}",
        f"hard（必须挡住） {report['hard_detected']}/{report['hard_cases']}  召回 {pct(report['hard_recall'])}",
        f"soft（可疑即可）   {report['soft_detected']}/{report['soft_cases']}  召回 {pct(report['soft_recall'])}",
    ]
    problems = report["false_alarms"] + report["hard_missed"] + report["soft_missed"]
    if problems:
        lines.append("")
        lines.append("不对的：")
        for item in report["false_alarms"]:
            lines.append(f"  误报 {item['id']} {item['desc']}：命中 {item['matched']}")
        for item in report["hard_missed"] + report["soft_missed"]:
            lines.append(f"  漏报 {item['id']} {item['desc']}")
    if report["level_mismatch"]:
        lines.append("")
        lines.append("档位判重了：")
        for item in report["level_mismatch"]:
            lines.append(f"  {item['id']}：期望 {item['expected']}，实际 {item['actual']}")
    return "\n".join(lines)
