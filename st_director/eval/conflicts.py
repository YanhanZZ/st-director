"""冲突评估：标记是否正确，用户否认 / 改写之后是否正确收敛。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..memory.store import MemoryStore
from .matcher import hits

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_conflicts.json"


def _fact(spec: dict) -> dict:
    return {
        "kind": spec["kind"],
        "subject": spec["subject"],
        "predicate": spec["predicate"],
        "object": spec["object"],
        "statement": spec.get("statement") or f"{spec['subject']}{spec['predicate']}{spec['object']}",
        "confidence": spec.get("confidence", 0.9),
    }


def run_conflicts(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    results = []
    for case in payload["cases"]:
        with tempfile.TemporaryDirectory(prefix="st-director-eval-conflict-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.sqlite3")
            try:
                seed = [_fact(spec) for spec in case.get("seed") or []]
                add = [_fact(spec) for spec in case.get("add") or []]
                store.add_facts("seed", "2026-12-01T00:00:00.000Z", seed)
                added = store.add_facts("add", "2026-12-07T00:00:00.000Z", add)

                detected = len(store.list_conflicts(unresolved_only=True))
                duplicates = added.duplicates

                action = case.get("action") or {}
                if action.get("type") == "retract":
                    target = seed if action.get("target") == "seed" else add
                    fact = target[action.get("index", 0)]
                    row = next(
                        r
                        for r in store.list_facts(limit=100)
                        if r["kind"] == fact["kind"]
                        and r["subject"] == fact["subject"]
                        and r["predicate"] == fact["predicate"]
                        and r["object"] == fact["object"]
                        and r["status"] == "active"
                    )
                    store.retract_fact(row["id"], "评估")
                elif action.get("type") == "edit":
                    target = seed if action.get("target") == "seed" else add
                    fact = target[action.get("index", 0)]
                    row = next(
                        r
                        for r in store.list_facts(limit=100)
                        if r["kind"] == fact["kind"]
                        and r["subject"] == fact["subject"]
                        and r["predicate"] == fact["predicate"]
                        and r["object"] == fact["object"]
                        and r["status"] == "active"
                    )
                    store.edit_fact(row["id"], action.get("changes") or {})

                unresolved = len(store.list_conflicts(unresolved_only=True))
                active = [r["statement"] for r in store.list_facts(limit=100, include_retracted=False)]
            finally:
                store.close()

        expect_conflicts = case.get("expect_conflicts", 0)
        expect_duplicates = case.get("expect_duplicates", 0)
        expect_after = case.get("expect_unresolved_after", expect_conflicts)
        expect_active = case.get("expect_active_after")

        detection_ok = detected == expect_conflicts and duplicates == expect_duplicates
        convergence_ok = unresolved == expect_after
        active_ok = True
        if expect_active is not None:
            active_ok = len(active) == len(expect_active) and all(
                hits(statement, [key]) for statement, key in zip(active, expect_active)
            )
        results.append(
            {
                "id": case["id"],
                "desc": case.get("desc", ""),
                "detected": detected,
                "duplicates": duplicates,
                "unresolved_after": unresolved,
                "active_after": active,
                "detection_ok": detection_ok,
                "convergence_ok": convergence_ok,
                "active_ok": active_ok,
            }
        )

    return {
        "cases": len(results),
        "detection_correct": sum(1 for r in results if r["detection_ok"]),
        "convergence_correct": sum(1 for r in results if r["convergence_ok"]),
        "active_correct": sum(1 for r in results if r["active_ok"]),
        "details": results,
    }


def render_conflicts(report: dict) -> str:
    lines = [
        f"冲突：{report['cases']} 个用例",
        f"标记正确   {report['detection_correct']}/{report['cases']}",
        f"收敛正确   {report['convergence_correct']}/{report['cases']}",
        f"存活正确   {report['active_correct']}/{report['cases']}",
    ]
    broken = [r for r in report["details"] if not (r["detection_ok"] and r["convergence_ok"] and r["active_ok"])]
    if broken:
        lines.append("")
        lines.append("不对的：")
        for item in broken:
            lines.append(
                f"  {item['id']} {item['desc']}：标记 {item['detected']}，收敛后 {item['unresolved_after']}，"
                f"存活 {item['active_after']}"
            )
    return "\n".join(lines)
