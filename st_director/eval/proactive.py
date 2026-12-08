"""主动行为 / 定时触达的确定性评估：只验「该不该发」，不验台词好不好。

台词质量要模型来评，而且现在没有可靠的小模型 judge；所以这里只测策略层——
到点了吗、逾期的怎么算、被规则拦住时理由对不对、会不会重复排队。
"""

from __future__ import annotations

import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .. import proactive
from ..memory.store import MemoryStore

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_proactive.json"


def _config(tmp: str, **overrides) -> SimpleNamespace:
    base = dict(
        memory_db=Path(tmp) / "memory.sqlite3",
        log_dir=Path(tmp) / "logs",
        proactive_enabled=True,
        proactive_poll_seconds=1.0,
        proactive_cooldown_hours=12.0,
        proactive_idle_minutes=30.0,
        proactive_max_nudges=2,
        proactive_quiet_hours="23-8",
        proactive_draft=False,
        proactive_model="",
        model_ids=["qwen3:1.7b"],
        model_map={},
    )
    base.update(overrides)
    Path(base["log_dir"]).mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**base)


def _wall_local(value: str) -> datetime:
    """把案例里的时间按「钟点 + 本机时区」解释。

    评估必须和跑测试的机器在哪个时区无关。fixture 里的 `now` 写的是 `10:00+08:00`，
    而静默时段是按本机时间判断的——在 UTC 机器上 10:00+08:00 是凌晨 2 点（静默），
    「应该能发」的用例就全被拦了（CI 上就是这么红的）。
    所以这里统一把钟点拿出来、按本机时区重新解释；所有时间戳都走同一个转换，
    相对时间差（冷却、几分钟前还在聊天）保持不变。
    """
    return datetime.fromisoformat(value).replace(tzinfo=None).astimezone()


def _run_case(case: dict) -> dict:
    now = _wall_local(case["now"])
    today = date.fromisoformat(case["today"]) if case.get("today") else now.date()
    with tempfile.TemporaryDirectory(prefix="st-director-proactive-") as tmp:
        config = _config(tmp, **(case.get("config") or {}))
        store = MemoryStore(config.memory_db)
        try:
            for loop in case.get("loops") or []:
                store.add_open_loops(
                    loop.get("turn_id", "t"),
                    loop.get("turn_ts", "2026-12-01T10:00:00Z"),
                    [{"subject": "用户", "intent": loop["intent"], "due": loop.get("due")}],
                )
            for row in case.get("state") or []:
                store.save_relationship({**store.get_relationship(), **row})
            for message in case.get("existing") or []:
                created_at = message.get("created_at")
                message_id = store.add_proactive(
                    loop_id=message.get("loop_id"),
                    kind=message.get("kind", "manual"),
                    intent=message["intent"],
                    due=message.get("due"),
                    directive="x",
                    created_at=_wall_local(created_at).isoformat() if created_at else None,
                )
                if message.get("status"):
                    store.set_proactive_status(message_id, message["status"])
            if case.get("activity"):
                log = config.log_dir / "trajectory.jsonl"
                log.write_text(
                    json.dumps(
                        {
                            "ts_start": _wall_local(case["activity"]).isoformat(),
                            "request": {},
                            "response": {},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            allowed, why = proactive.gate(config, store, now)
            candidates = proactive.find_candidates(config, store, now=now, today=today)
            result = proactive.plan(config, store, now=now, today=today, force=bool(case.get("force")))
            pending = store.list_proactive("pending", 50)
        finally:
            store.close()

    expect = case.get("expect") or {}
    problems: list[str] = []
    if "can_send" in expect and allowed != expect["can_send"]:
        problems.append(f"can_send 期望 {expect['can_send']}，实际 {allowed}（{why}）")
    if "reason_contains" in expect and expect["reason_contains"] not in why:
        problems.append(f"理由应包含「{expect['reason_contains']}」，实际「{why}」")
    if "candidates" in expect and [c.intent for c in candidates] != expect["candidates"]:
        problems.append(f"候选期望 {expect['candidates']}，实际 {[c.intent for c in candidates]}")
    if "created" in expect and len(result["created"]) != expect["created"]:
        problems.append(f"排队条数期望 {expect['created']}，实际 {len(result['created'])}")
    if "pending" in expect and len(pending) != expect["pending"]:
        problems.append(f"pending 期望 {expect['pending']}，实际 {len(pending)}")
    if "directive_contains" in expect:
        text = result["created"][0]["directive"] if result["created"] else ""
        for needle in expect["directive_contains"]:
            if needle not in text:
                problems.append(f"指令里应有「{needle}」，实际「{text[:60]}」")
    if "directive_not_contains" in expect:
        text = result["created"][0]["directive"] if result["created"] else ""
        for needle in expect["directive_not_contains"]:
            if needle in text:
                problems.append(f"指令里不该有「{needle}」")

    return {
        "id": case["id"],
        "note": case.get("note", ""),
        "ok": not problems,
        "problems": problems,
        "gate": why,
        "candidates": [c.intent for c in candidates],
        "created": len(result["created"]),
        "pending": len(pending),
    }


def run(path: Path | str | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    details = [_run_case(case) for case in payload["cases"]]
    passed = sum(1 for d in details if d["ok"])
    return {
        "cases": len(details),
        "passed": passed,
        "failed": len(details) - passed,
        "details": details,
    }


def render(report: dict) -> str:
    lines = [
        "== 主动行为 / 定时触达 ==",
        f"用例 {report['cases']} 个，通过 {report['passed']}，失败 {report['failed']}",
        "",
        f"{'用例':<30}{'结果':<6}{'候选':<16}{'排队':>4}{'待发':>4}  门禁",
    ]
    for case in report["details"]:
        mark = "✓" if case["ok"] else "✗"
        candidates = ",".join(case["candidates"]) or "-"
        lines.append(
            f"{case['id']:<30}{mark:<6}{candidates:<16}{case['created']:>4}{case['pending']:>4}  {case['gate']}"
        )
        for problem in case["problems"]:
            lines.append(f"      - {problem}")
    return "\n".join(lines)


def flatten(report: dict) -> dict:
    out = {
        "proactive.cases": report["cases"],
        "proactive.passed": report["passed"],
        "proactive.failed": report["failed"],
    }
    for case in report["details"]:
        out[f"proactive.{case['id']}.created"] = case["created"]
        out[f"proactive.{case['id']}.pending"] = case["pending"]
        out[f"proactive.{case['id']}.ok"] = case["ok"]
    return out
