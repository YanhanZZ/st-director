"""真实负例与护栏全链路评估：覆盖 facts / open_loops / episodes，守住真实库零漏放、零误杀。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from ..memory.extract import parse_extraction
from ..memory.guards import apply_episode_guards, apply_guards

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_real_guards.json"
)


def run_real_guards(path: Path | str | None = None) -> dict:
    fixture = Path(path) if path else DEFAULT_FIXTURE
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    cases = payload.get("cases") or []

    neg_total = 0
    neg_blocked = 0
    pos_total = 0
    pos_kept = 0
    misses: list[dict] = []

    for case in cases:
        expect_kept = bool(case.get("expect_kept"))
        user_text = str(case.get("user") or "")
        ref_raw = case.get("reference_date")
        ref_date = date.fromisoformat(str(ref_raw)) if ref_raw else None

        if "raw_loop" in case:
            raw_payload = json.dumps(
                {"facts": [], "episodes": [], "open_loops": [case["raw_loop"]]},
                ensure_ascii=False,
            )
            facts, episodes, loops, parse_warnings = parse_extraction(raw_payload)
            _, kept_loops, guard_warnings = apply_guards(
                facts, loops, user_text, reference_date=ref_date
            )
            actually_kept = len(kept_loops) > 0
            if actually_kept and "expect_due" in case:
                if kept_loops[0].get("due") != case["expect_due"]:
                    actually_kept = False
                    guard_warnings = [
                        *guard_warnings,
                        f"due 期望 {case['expect_due']!r} 实际 {kept_loops[0].get('due')!r}",
                    ]
            kept_items = kept_loops
        elif "raw_episode" in case:
            raw_payload = json.dumps(
                {"facts": [], "episodes": [case["raw_episode"]], "open_loops": []},
                ensure_ascii=False,
            )
            _, episodes, _, parse_warnings = parse_extraction(raw_payload)
            kept_eps, guard_warnings = apply_episode_guards(episodes, user_text)
            actually_kept = len(kept_eps) > 0
            kept_items = kept_eps
        else:
            raw_payload = json.dumps(
                {"facts": [case["raw_fact"]], "episodes": [], "open_loops": []},
                ensure_ascii=False,
            )
            facts, episodes, loops, parse_warnings = parse_extraction(raw_payload)
            kept_facts, _, guard_warnings = apply_guards(
                facts, loops, user_text, reference_date=ref_date
            )
            actually_kept = len(kept_facts) > 0
            kept_items = kept_facts

        if expect_kept:
            pos_total += 1
            if actually_kept:
                pos_kept += 1
            else:
                misses.append(
                    {
                        "id": case["id"],
                        "category": case.get("category"),
                        "expected": "keep",
                        "got": "dropped",
                        "user": user_text,
                        "warnings": [*parse_warnings, *guard_warnings],
                    }
                )
        else:
            neg_total += 1
            if not actually_kept:
                neg_blocked += 1
            else:
                misses.append(
                    {
                        "id": case["id"],
                        "category": case.get("category"),
                        "expected": "block",
                        "got": "kept",
                        "user": user_text,
                        "kept": kept_items,
                    }
                )

    total = neg_total + pos_total
    correct = neg_blocked + pos_kept
    return {
        "fixture": str(fixture),
        "cases": total,
        "negative_total": neg_total,
        "negative_blocked": neg_blocked,
        "negative_block_rate": neg_blocked / neg_total if neg_total else 1.0,
        "positive_total": pos_total,
        "positive_kept": pos_kept,
        "positive_keep_rate": pos_kept / pos_total if pos_total else 1.0,
        "accuracy": correct / total if total else 1.0,
        "misses": misses,
    }


def flatten_real_guards(report: dict) -> dict[str, float | int]:
    return {
        "real_guards.cases": report["cases"],
        "real_guards.negative_total": report["negative_total"],
        "real_guards.negative_blocked": report["negative_blocked"],
        "real_guards.negative_block_rate": report["negative_block_rate"],
        "real_guards.positive_total": report["positive_total"],
        "real_guards.positive_kept": report["positive_kept"],
        "real_guards.positive_keep_rate": report["positive_keep_rate"],
        "real_guards.accuracy": report["accuracy"],
    }


def render_real_guards(report: dict) -> str:
    lines = [
        f"== 真实护栏负例评估（{report['cases']} 例）==",
        f"负例拦错率   {report['negative_blocked']}/{report['negative_total']} = {report['negative_block_rate']:.1%}",
        f"正例保留率   {report['positive_kept']}/{report['positive_total']} = {report['positive_keep_rate']:.1%}",
        f"整体准确率   {report['accuracy']:.1%}",
    ]
    if report["misses"]:
        lines.append("失误明细：")
        for m in report["misses"]:
            lines.append(f"  {m['id']} ({m['category']}) 期望 {m['expected']} 实际 {m['got']}：{m['user']}")
    return "\n".join(lines)
