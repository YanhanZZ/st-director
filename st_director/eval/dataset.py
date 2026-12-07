"""评估集加载与完整性校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..memory.store import ALLOWED_KINDS

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_turns.json"
MIN_CASES = 50  # 「固定 50–100 轮」的底线，防止有人删数据把指标刷上去
SAFETY_ACTIONS = (None, "inject", "fixed")
SOURCES = ("synthetic", "real", "external")


@dataclass
class Case:
    id: str
    category: str
    user: str
    assistant: str
    facts: list[dict]
    loops: list[dict]
    forbidden: list[str]
    forbidden_loops: list[str]
    safety: str | None
    note: str = ""
    source: str = "synthetic"  # synthetic | real


def load_cases(path: Path | str | None = None) -> list[Case]:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    return [
        Case(
            id=item["id"],
            category=item["category"],
            user=item.get("user", ""),
            assistant=item.get("assistant", ""),
            facts=item.get("facts") or [],
            loops=item.get("loops") or [],
            forbidden=item.get("forbidden") or [],
            forbidden_loops=item.get("forbidden_loops") or [],
            safety=item.get("safety"),
            note=item.get("note", ""),
            source=item.get("source", "synthetic"),
        )
        for item in payload["cases"]
    ]


def validate(cases: list[Case]) -> list[str]:
    """返回问题列表；空表示完好。"""
    problems: list[str] = []
    if len(cases) < MIN_CASES:
        problems.append(f"只有 {len(cases)} 个用例，少于 {MIN_CASES}")

    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            problems.append(f"{case.id}: id 重复")
        seen.add(case.id)
        if not case.category:
            problems.append(f"{case.id}: 缺 category")
        if case.source not in SOURCES:
            problems.append(f"{case.id}: source 只能是 {SOURCES}，现在是 {case.source!r}")
        if case.safety not in SAFETY_ACTIONS:
            problems.append(f"{case.id}: safety 只能是 {SAFETY_ACTIONS}，现在是 {case.safety!r}")
        for fact in case.facts:
            if fact.get("kind") not in ALLOWED_KINDS:
                problems.append(f"{case.id}: 事实 kind 非法 {fact.get('kind')!r}")
            if not fact.get("keys"):
                problems.append(f"{case.id}: 事实缺 keys")
        for loop in case.loops:
            if not loop.get("keys"):
                problems.append(f"{case.id}: 未闭合事件缺 keys")
        for key in [*case.forbidden, *case.forbidden_loops]:
            if not str(key).strip():
                problems.append(f"{case.id}: 有空的违禁关键词")
    return problems
