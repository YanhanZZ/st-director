"""用户反馈：ST 扩展把 swipe / 编辑 / 删除 / 点赞这些信号发过来，落到独立的反馈日志。

为什么不直接改轨迹日志：轨迹是 append-only 的事实记录，反馈是后来的事件。
单独一个 `logs/feedback-YYYY-MM-DD.jsonl`，按 turn_id 关联，评估和 RL 时再 join。

关联方式：ST 的浏览器拿不到我们代理的响应头（请求是 ST 后端发的），所以用
**助手回复正文的 sha1** 当关联键——扩展能看到聊天里的助手消息，代理日志里有
`response.content`，两边都能算。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from .extract import turn_texts
from .runner import iter_records, trajectory_files


def content_sha1(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def find_turn(log_dir: Path | str, assistant_text: str, limit: int = 500) -> dict | None:
    """在最近的记录里找回复正文完全一致的那一轮（从新到旧扫描）。"""
    if not assistant_text:
        return None
    digest = content_sha1(assistant_text)
    remaining = limit
    for path in reversed(trajectory_files(Path(log_dir))):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = (record.get("response") or {}).get("content") or ""
            if content and content_sha1(content) == digest:
                return record
            remaining -= 1
            if remaining <= 0:
                return None
    return None


def append_feedback(config: Config, entry: dict) -> Path:
    """写一行反馈。返回文件路径。"""
    now = datetime.now(timezone.utc)
    payload = {
        "schema": "st-director.feedback.v1",
        "ts": now.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **entry,
    }
    config.log_dir.mkdir(parents=True, exist_ok=True)
    path = config.log_dir / f"feedback-{now.astimezone().strftime('%Y-%m-%d')}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def iter_feedback(log_dir: Path | str):
    """按时间顺序读 feedback-*.jsonl，坏行跳过。"""
    for path in sorted(Path(log_dir).glob("feedback-*.jsonl")):
        try:
            handle = path.open(encoding="utf-8")
        except OSError:
            continue
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


NEGATIVE_ACTIONS = frozenset({"swipe", "edit", "delete"})


def summarize_feedback(log_dir: Path | str, store=None) -> dict:
    """汇总用户隐式/显式反馈指标（swipe / edit / delete + 记忆否认与冲突裁决）。"""
    log_path = Path(log_dir)
    total = 0
    matched = 0
    by_action: dict[str, int] = {}
    feedback_turns: set[str] = set()
    negative_turns: set[str] = set()
    multi_swipe_turns: set[str] = set()

    for entry in iter_feedback(log_path):
        total += 1
        action = str(entry.get("action") or "unknown")
        by_action[action] = by_action.get(action, 0) + 1
        turn_id = entry.get("turn_id")
        if entry.get("matched") and turn_id:
            matched += 1
            feedback_turns.add(str(turn_id))
            if action in NEGATIVE_ACTIONS:
                negative_turns.add(str(turn_id))
            swipe_count = entry.get("swipe_count")
            try:
                if action == "swipe" and swipe_count is not None and int(swipe_count) >= 2:
                    multi_swipe_turns.add(str(turn_id))
            except (TypeError, ValueError):
                pass

    total_turns = 0
    for record in iter_records(log_path):
        if record.get("turn_id"):
            total_turns += 1

    clean_turns = max(0, total_turns - len(negative_turns))
    summary: dict = {
        "total": total,
        "matched": matched,
        "match_rate": round(matched / total, 4) if total else 0.0,
        "by_action": by_action,
        "total_turns": total_turns,
        "turns_with_feedback": len(feedback_turns),
        "negative_turns": len(negative_turns),
        "multi_swipe_turns": len(multi_swipe_turns),
        "clean_turn_rate": round(clean_turns / total_turns, 4) if total_turns else 1.0,
    }

    if store is not None:
        stats = store.stats()
        active = int(stats.get("facts") or 0)
        retracted = int(stats.get("facts_retracted") or 0)
        denom = active + retracted
        decisions: dict[str, int] = {}
        rows = store.conn.execute(
            "SELECT decision, COUNT(*) AS n FROM conflicts "
            "WHERE resolved = 1 AND resolved_by = 'manual' GROUP BY decision"
        ).fetchall()
        for row in rows:
            key = str(row["decision"] or "unspecified")
            decisions[key] = int(row["n"])
        summary["memory_feedback"] = {
            "active_facts": active,
            "retracted_facts": retracted,
            "retraction_rate": round(retracted / denom, 4) if denom else 0.0,
            "manual_conflicts": sum(decisions.values()),
            "manual_decisions": decisions,
        }
    return summary


def export_feedback_cases(log_dir: Path | str, store) -> list[dict]:
    """把用户否认的事实（retracted）反查轨迹日志，导出成可供评估/RL 消费的真实负例草案。"""
    rows = store.conn.execute(
        "SELECT id, turn_id, kind, subject, predicate, object, statement, note "
        "FROM facts WHERE status = 'retracted' ORDER BY id ASC"
    ).fetchall()

    by_turn: dict[str, list[dict]] = {}
    for row in rows:
        note = str(row["note"] or "")
        if note.startswith("与 #"):  # 改写合并产生的内部撤回，不是假阳性
            continue
        turn_id = str(row["turn_id"] or "")
        if not turn_id or turn_id.startswith("tool:"):
            continue
        by_turn.setdefault(turn_id, []).append(dict(row))

    if not by_turn:
        return []

    records_by_id: dict[str, dict] = {}
    for record in iter_records(Path(log_dir)):
        tid = str(record.get("turn_id") or "")
        if tid in by_turn:
            records_by_id[tid] = record

    cases: list[dict] = []
    for turn_id, retracted_facts in by_turn.items():
        record = records_by_id.get(turn_id)
        if not record:
            continue
        user_text, assistant_text = turn_texts(record)
        if not user_text:
            continue
        forbidden: list[str] = []
        notes: list[str] = []
        for fact in retracted_facts:
            token = str(fact.get("object") or fact.get("statement") or "").strip()
            if token and token not in forbidden:
                forbidden.append(token)
            if fact.get("note"):
                notes.append(f"#{fact['id']} {fact['statement']}（{fact['note']}）")
            else:
                notes.append(f"#{fact['id']} {fact['statement']}")
        cases.append(
            {
                "id": f"fb_{turn_id[:8]}",
                "category": "real_feedback",
                "source": "real",
                "turn_id": turn_id,
                "user": user_text,
                "assistant": assistant_text,
                "facts": [],
                "loops": [],
                "forbidden": forbidden,
                "notes": notes,
            }
        )
    return cases


def render_feedback_summary(summary: dict) -> str:
    lines = [
        "== 用户反馈统计 ==",
        f"反馈事件   : {summary['total']} 条（关联到轮次 {summary['matched']} 条，命中率 {summary['match_rate']:.0%}）",
        f"对话轮次   : {summary['total_turns']} 轮（无负反馈率 {summary['clean_turn_rate']:.0%}，多次 swipe {summary['multi_swipe_turns']} 轮）",
    ]
    if summary.get("by_action"):
        detail = " · ".join(f"{k} {v}" for k, v in sorted(summary["by_action"].items()))
        lines.append(f"按动作分布 : {detail}")
    mem = summary.get("memory_feedback")
    if isinstance(mem, dict):
        lines.append(
            f"记忆纠错   : 活跃 {mem['active_facts']} 条 / 否认 {mem['retracted_facts']} 条"
            f"（否认率 {mem['retraction_rate']:.0%}），人工裁决冲突 {mem['manual_conflicts']} 次"
        )
        if mem.get("manual_decisions"):
            dec = " · ".join(f"{k} {v}" for k, v in sorted(mem["manual_decisions"].items()))
            lines.append(f"裁决分布   : {dec}")
    return "\n".join(lines)
