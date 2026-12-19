"""扫日志 → 过滤 → 抽取 → 写库，以及 `st-director memory` 的几个子命令。"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..config import Config
from .extract import extract_turn, make_llm, turn_texts


def guard_flags(config) -> dict:
    """把配置里的护栏开关整理成 apply_guards 的参数。"""
    return {
        "grounding": getattr(config, "memory_guard_grounding", True),
        "grounding_facts": getattr(config, "memory_guard_grounding_facts", False),
        "grounding_loops": getattr(config, "memory_guard_grounding_loops", True),
        "example_leak": getattr(config, "memory_guard_example_leak", True),
        "speech_act": getattr(config, "memory_guard_speech_act", True),
        "subject": getattr(config, "memory_guard_subject", True),
        "predicate_guard": getattr(config, "memory_guard_predicate", True),
        "due_guard": getattr(config, "memory_guard_due", True),
        "object_guard": getattr(config, "memory_guard_object", True),
        "habit_guard": getattr(config, "memory_guard_habit", True),
        "kind_repair": getattr(config, "memory_guard_kind_repair", True),
    }
from .store import MemoryStore


def trajectory_files(log_dir: Path) -> list[Path]:
    """按时间顺序返回轨迹日志文件，排除同目录下的 feedback-*.jsonl。"""
    return [
        path
        for path in sorted(Path(log_dir).glob("*.jsonl"))
        if not path.name.startswith("feedback-")
    ]


def iter_records(log_dir: Path):
    """按文件顺序（也就是时间顺序）读轨迹日志，坏行跳过。"""
    for path in trajectory_files(log_dir):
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


class LogCursor:
    """记住每个日志文件读到哪了，轮询时只读新增部分。

    没有游标的话，后台 worker 每次轮询都要重扫全部日志；而且被跳过的记录
    （比如「助手正文为空」）没被标记成已处理，全量重扫会一遍遍重试它们。
    """

    def __init__(self) -> None:
        self.offsets: dict[str, int] = {}

    def iter_new(self, log_dir: Path):
        for path in trajectory_files(log_dir):
            key = path.name
            offset = self.offsets.get(key, 0)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size < offset:  # 文件被轮转或截断，从头再来
                offset = 0
            if size == offset:
                continue
            try:
                handle = path.open("rb")
            except OSError:
                continue
            with handle:
                handle.seek(offset)
                while True:
                    line = handle.readline()
                    if not line or not line.endswith(b"\n"):  # 半行留给下一次
                        break
                    offset += len(line)
                    # 每消费一行就同步推进偏移：调用方按 batch 提前 break 时，
                    # 游标精确停在下一条记录的起点，不会丢失同文件后续轮次。
                    self.offsets[key] = offset
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        yield json.loads(text)
                    except json.JSONDecodeError:
                        continue
                self.offsets[key] = offset


def parse_ts(value: str):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def skip_reason(
    record: dict,
    *,
    include_preflight: bool,
    since: datetime | None,
    store: MemoryStore | None,
    retry_failed: bool,
    max_attempts: int = 0,
    force: bool = False,
) -> str | None:
    """返回跳过原因；None 表示这条值得抽取。"""
    safety = (record.get("signals") or {}).get("safety") or {}
    if safety.get("triggered"):
        return "安全事件（不写入记忆库）"
    if record.get("error"):
        return "上游出错"
    status = (record.get("upstream") or {}).get("status")
    if status != 200:
        return f"上游状态 {status}"
    if not include_preflight and (record.get("client") or {}).get("source") == "preflight":
        return "预检流量"
    if since is not None:
        ts = parse_ts(record.get("ts_start", ""))
        if ts is None or ts < since:
            return "早于 --since"
    if store is not None and not force:
        info = store.processed_info(record.get("turn_id", ""))
        if info:
            previous, attempts = info
            if previous == "extracted":
                return "已处理过"
            if max_attempts and attempts >= max_attempts:
                return f"超过重试上限（{max_attempts} 次）"
            if not retry_failed:
                return "之前失败过（加 --retry-failed 重试）"
    user_text, assistant_text = turn_texts(record)
    if not user_text:
        return "没有用户消息"
    if not assistant_text:
        return "助手正文为空"
    return None


@dataclass
class Report:
    scanned: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    results: list = field(default_factory=list)
    log_dir: str = ""
    dry_run: bool = False

    def counts(self) -> dict:
        by_status: dict[str, int] = {}
        for result in self.results:
            by_status[result.status] = by_status.get(result.status, 0) + 1
        return {
            "scanned": self.scanned,
            "attempted": len(self.results),
            "by_status": by_status,
            "facts_added": sum(r.added for r in self.results),
            "duplicates": sum(r.duplicates for r in self.results),
            "conflicts": sum(r.conflicts for r in self.results),
            "episodes_added": sum(r.episodes_added for r in self.results),
            "warnings": sum(len(r.warnings) for r in self.results),
        }

    def render(self) -> str:
        c = self.counts()
        lines = [
            "",
            f"扫描 {c['scanned']} 条记录（{self.log_dir}）",
        ]
        if self.skipped:
            detail = "，".join(f"{reason} {n}" for reason, n in sorted(self.skipped.items()))
            lines.append(f"跳过 {sum(self.skipped.values())} 条：{detail}")
        by_status = c["by_status"]
        lines.append(
            "抽取 "
            + "，".join(f"{status} {n}" for status, n in sorted(by_status.items()))
            if by_status
            else "没有可抽取的记录"
        )
        lines.append(
            f"事实：新增 {c['facts_added']}，重复 {c['duplicates']}，冲突 {c['conflicts']}"
            f"    事件：新增 {c['episodes_added']}"
        )
        if c["warnings"]:
            lines.append(f"字段告警 {c['warnings']} 条（用 -v 看细节）")
        if self.dry_run:
            lines.append("（--dry-run：没有写库，也没有标记已处理）")
        failures = [r for r in self.results if r.status in ("llm_error", "parse_error")]
        if failures:
            lines.append("")
            lines.append(f"失败 {len(failures)} 轮：")
            for r in failures[:5]:
                lines.append(f"  - {r.turn_id[:8]} {r.status}: {clip_error(r.error)}")
        return "\n".join(lines)


def clip_error(text: str | None, limit: int = 160) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def run_extract(
    config,
    *,
    dry_run: bool = False,
    limit: int = 0,
    since: str = "",
    include_preflight: bool = False,
    retry_failed: bool = False,
    verbose: bool = False,
    log_dir: Path | str | None = None,
    llm=None,
    cursor: LogCursor | None = None,
    max_attempts: int = 0,
    records=None,
    force: bool = False,
    should_continue=None,
) -> Report:
    """config 只需要有 log_dir 和 memory_db 两个属性，测试里可以用 SimpleNamespace 顶替。"""
    directory = Path(log_dir) if log_dir else Path(config.log_dir)
    since_dt = parse_ts(since) if since else None
    if since and since_dt is None:
        raise ValueError(f"--since 不是合法时间：{since}（用 2026-12-07T08:00:00Z 这种格式）")

    report = Report(log_dir=str(directory), dry_run=dry_run)
    if should_continue is not None and not should_continue():
        return report
    store = MemoryStore(config.memory_db)
    call = llm or make_llm(config)
    try:
        if records is not None:  # worker 重试时直接喂记录，不碰日志
            stream = records
        elif cursor is not None:
            stream = cursor.iter_new(directory)
        else:
            stream = iter_records(directory)
        for record in stream:
            report.scanned += 1
            reason = skip_reason(
                record,
                include_preflight=include_preflight,
                since=since_dt,
                store=store,
                retry_failed=retry_failed,
                max_attempts=max_attempts,
                force=force,
            )
            if reason:
                report.skipped[reason] = report.skipped.get(reason, 0) + 1
                continue
            if limit and len(report.results) >= limit:
                if cursor is not None:
                    # 游标模式（后台 worker）不能继续读空剩余日志，否则会跳过后面的轮次
                    break
                report.skipped["超过 --limit"] = report.skipped.get("超过 --limit", 0) + 1
                continue

            if records is not None and should_continue is not None and not should_continue():
                break
            result = extract_turn(
                store,
                record,
                llm=call,
                dry_run=dry_run,
                include_assistant=getattr(config, "memory_extract_assistant", True),
                relationship_enabled=getattr(config, "relationship_enabled", True),
                guards=guard_flags(config),
                config=config,
            )
            report.results.append(result)
            if verbose:
                print(f"[{result.turn_id[:8]}] {result.status}")
                for fact in result.facts:
                    print(f"    fact    {fact['kind']:<16} {fact['subject']} {fact['predicate']} {fact['object']}  (conf {fact['confidence']:.2f})")
                for episode in result.episodes:
                    print(f"    episode {episode['summary']}  (valence {episode['valence']:+.2f})")
                for warning in result.warnings:
                    print(f"    warn    {warning}")
                if result.error:
                    print(f"    error   {clip_error(result.error)}")
            if cursor is not None and limit and len(report.results) >= limit:
                # 达成 batch 上限立刻停止拉取下一行，保证 LogCursor 停在下一条记录的起点
                break
            if should_continue is not None and not should_continue():
                # 前台对话已发起，立刻让路并保持 LogCursor 停在下一条记录的起点
                break
    finally:
        store.close()
    return report


# ---------- CLI 子命令 ----------


def cmd_extract(config: Config, args) -> int:
    try:
        report = run_extract(
            config,
            dry_run=args.dry_run,
            limit=args.limit,
            since=args.since,
            include_preflight=args.include_preflight,
            retry_failed=args.retry_failed,
            verbose=args.verbose,
            force=args.force,
        )
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 2
    print(report.render())
    return 0


def cmd_list(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        facts = store.list_facts(kind=args.kind, limit=args.limit)
    if not facts:
        print("记忆库里还没有事实。先跑 `st-director memory extract`。")
        return 0
    for fact in facts:
        print(
            f"[{fact['id']:>4}] {fact['kind']:<16} {fact['subject']} {fact['predicate']} {fact['object']}"
            f"   conf={fact['confidence']:.2f}  turn={fact['turn_ts'][11:19]}  src={fact['turn_id'][:8]}"
        )
        plain = f"{fact['subject']}{fact['predicate']}{fact['object']}"
        if fact["statement"] != plain:
            print(f"        「{fact['statement']}」")
    return 0


def cmd_conflicts(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        conflicts = store.list_conflicts(limit=args.limit)
    if not conflicts:
        print("没有待裁决的冲突。")
        return 0
    for conflict in conflicts:
        print(f"[{conflict['id']}] {conflict['reason']}")
        print(f"    A #{conflict['a_id']} ({conflict['a_ts'][11:19]}) {conflict['a_statement']}")
        print(f"    B #{conflict['b_id']} ({conflict['b_ts'][11:19]}) {conflict['b_statement']}")
    return 0


def cmd_stats(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        stats = store.stats()
    print(f"记忆库      : {config.memory_db}")
    print(f"事实        : {stats['facts']}")
    for kind, count in stats["facts_by_kind"].items():
        print(f"    {kind:<16} {count}")
    print(f"事件        : {stats['episodes']}")
    print(f"待裁决冲突  : {stats['conflicts_unresolved']}")
    print(f"已处理轮次  : {stats['turns_processed']}")
    for status, count in stats["turns_by_status"].items():
        print(f"    {status:<16} {count}")
    return 0
