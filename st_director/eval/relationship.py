"""关系 / 情绪状态的确定性评估。

不需要模型：给一串「用户说了什么 + 抽取器抽到什么」，看状态机最后走到哪、
有没有违反该有的方向（比如示好之后亲近度反而掉了、道歉之后紧张没降）。

这类评估的价值在于**方向性**：数值本身没有标准答案，但「被冒犯之后 tension 必须涨」
「道歉之后 tension 必须降」「亲近度封顶 0.9」是可以断言的。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..memory import relationship as rel
from ..memory.store import MemoryStore

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_relationship.json"


def _state_after(turns: list[dict], *, base: dict | None = None) -> tuple[dict, list[dict]]:
    """在临时内存库里跑一遍，返回（最终状态, 事件流水）。"""
    with tempfile.TemporaryDirectory(prefix="st-director-rel-") as tmp:
        store = MemoryStore(Path(tmp) / "memory.sqlite3")
        try:
            if base:
                store.save_relationship({**store.get_relationship(), **base})
            for index, turn in enumerate(turns, start=1):
                record = {
                    "turn_id": f"rel-{index}",
                    "ts_start": turn.get("ts") or f"2026-12-{index:02d}T10:00:00Z",
                    "request": {"messages": [{"role": "user", "content": turn["user"]}]},
                    "response": {"content": "…"},
                }
                rel.update_from_turn(
                    store,
                    record,
                    facts=turn.get("facts") or [],
                    episodes=turn.get("episodes") or [],
                )
            return store.get_relationship(), store.list_relationship_events(limit=200)
        finally:
            store.close()


def _first_after(events: list[dict], field: str) -> float:
    """事件是倒序存的，最后一条就是最早那一轮。"""
    if not events:
        return 0.0
    return float(json.loads(events[-1]["after"]).get(field, 0.0))


def _check(state: dict, events: list[dict], expect: dict) -> list[str]:
    problems: list[str] = []
    for key, bound in expect.items():
        if key == "stage":
            if state["stage"] != bound:
                problems.append(f"stage 期望 {bound}，实际 {state['stage']}")
        elif key == "stage_path":
            actual: list[str] = []
            for event in reversed(events):
                stage = json.loads(event["after"]).get("stage")
                if not actual or actual[-1] != stage:
                    actual.append(stage)
            if actual != bound:
                problems.append(f"stage_path 期望 {bound}，实际 {actual}")
        elif key.endswith("_min"):
            field = key[: -len("_min")]
            if state[field] < bound:
                problems.append(f"{field} 应 ≥ {bound}，实际 {state[field]:.3f}")
        elif key.endswith("_max"):
            field = key[: -len("_max")]
            if state[field] > bound:
                problems.append(f"{field} 应 ≤ {bound}，实际 {state[field]:.3f}")
        elif key.endswith("_rise"):
            field = key[: -len("_rise")]
            first = _first_after(events, field)
            if state[field] <= first:
                problems.append(f"{field} 应该上升：{first:.3f} -> {state[field]:.3f}")
        elif key.endswith("_fall"):
            field = key[: -len("_fall")]
            first = _first_after(events, field)
            if state[field] >= first:
                problems.append(f"{field} 应该下降：{first:.3f} -> {state[field]:.3f}")
        else:
            problems.append(f"不认识的断言 {key}")
    return problems


def run(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    cases = []
    for case in payload["cases"]:
        state, events = _state_after(case["turns"], base=case.get("base"))
        problems = _check(state, events, case.get("expect") or {})
        cases.append(
            {
                "id": case["id"],
                "note": case.get("note", ""),
                "ok": not problems,
                "problems": problems,
                "final": {
                    "closeness": round(state["closeness"], 3),
                    "trust": round(state["trust"], 3),
                    "tension": round(state["tension"], 3),
                    "mood": round(state["mood"], 3),
                    "stage": state["stage"],
                },
                "events": len(events),
            }
        )
    passed = sum(1 for c in cases if c["ok"])
    return {
        "cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "details": cases,
    }


def render(report: dict) -> str:
    lines = [
        "== 关系 / 情绪状态 ==",
        f"用例 {report['cases']} 个，通过 {report['passed']}，失败 {report['failed']}",
        "",
        f"{'用例':<26}{'结果':<6}{'亲近':>6}{'信任':>6}{'紧张':>6}{'情绪':>7}  阶段",
    ]
    for case in report["details"]:
        final = case["final"]
        mark = "✓" if case["ok"] else "✗"
        lines.append(
            f"{case['id']:<26}{mark:<6}{final['closeness']:>6.2f}{final['trust']:>6.2f}"
            f"{final['tension']:>6.2f}{final['mood']:>+7.2f}  {final['stage']}"
        )
        for problem in case["problems"]:
            lines.append(f"      - {problem}")
    return "\n".join(lines)


def flatten(report: dict) -> dict:
    out = {
        "relationship.cases": report["cases"],
        "relationship.passed": report["passed"],
        "relationship.failed": report["failed"],
    }
    for case in report["details"]:
        for key, value in case["final"].items():
            out[f"relationship.{case['id']}.{key}"] = value
    return out
