"""主动行为 + 定时触达：到点的未闭合事件变成一条「导演指令」，由角色自己开口。

和这个项目一贯的分工一致：**Director 只决定「该发生什么」，不生成角色台词**。
所以这里产出的是一条指令（「该主动问起：周五面试的进展」），
最终那句话由 ST 里的角色卡 + 上游模型说——要么由扩展把指令塞进一次正常生成，
要么用 `draft` 让代理按最近一次轨迹里的角色设定先拟一稿。

为什么需要「打扰规则」：主动消息是把双刃剑——不主动就没有陪伴感，主动过头就是骚扰。
所以默认策略偏保守：

| 规则 | 默认 | 理由 |
|---|---|---|
| 静默时段 | 23:00–08:00 | 半夜发消息是最典型的翻车方式 |
| 冷却 | 12 小时 | 一天最多一条 |
| 用户正在聊天 | 30 分钟内有对话就不发 | 别打断正在进行的对话 |
| 单条事件最多提 | 2 次 | 提两次还没结果就别追了 |
| 关系紧张时 | tension ≥ 0.5 不发 | 刚吵完架主动来问只会更烦 |

这些阈值都能配（`PROACTIVE_*`），但默认值就是按「宁可少发」定的。
"""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .config import Config
from .memory.store import MemoryStore

KINDS = ("open_loop_due", "open_loop_overdue", "manual")


@dataclass
class Candidate:
    loop_id: int | None
    kind: str
    intent: str
    due: str | None
    directive: str
    reason: str
    scope: str = "default"


def parse_quiet_hours(spec: str) -> tuple[int, int] | None:
    """把 "23-8" 解析成 (23, 8)。跨零点的区间也支持。格式不对就返回 None（不静默）。"""
    try:
        start, _, end = str(spec or "").partition("-")
        a, b = int(start.strip()), int(end.strip())
    except ValueError:
        return None
    if not (0 <= a <= 23 and 0 <= b <= 23):
        return None
    return a, b


def in_quiet_hours(now: datetime, spec: str) -> bool:
    window = parse_quiet_hours(spec)
    if window is None:
        return False
    start, end = window
    hour = now.hour
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end  # 跨零点


def local(now: datetime) -> datetime:
    """把时间换算成本地时区。

    「23 点到 8 点别打扰」和「今天到期」说的都是用户本地时间，
    而时间戳是 UTC 存的——不换算的话，国内用户会在早上 7 点收到「半夜」消息。
    """
    return now.astimezone()


def _parse_ts(value: str | None):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def last_user_activity(config: Config, now: datetime) -> datetime | None:
    """最近一次对话的时间。用来判断「用户是不是正在聊天」。

    按日志文件倒序扫描：最新有记录的那天找到最大时间戳即返回，
    避免随着历史日志积累每分钟全量解析全部 JSONL。
    """
    from .memory.runner import trajectory_files

    for path in reversed(trajectory_files(Path(config.log_dir))):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        latest_in_file = None
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = _parse_ts(record.get("ts_start"))
            if ts and (latest_in_file is None or ts > latest_in_file):
                latest_in_file = ts
        if latest_in_file is not None:
            return latest_in_file
    return None


def gate(config: Config, store: MemoryStore, now: datetime) -> tuple[bool, str]:
    """这一轮该不该发主动消息。返回 (能不能发, 原因)。"""
    if in_quiet_hours(local(now), config.proactive_quiet_hours):
        return False, f"静默时段（{config.proactive_quiet_hours}）"

    state = store.get_relationship()
    if float(state.get("tension") or 0.0) >= 0.5:
        return False, f"关系紧张（tension {float(state['tension']):.2f}），主动只会更烦"

    last = _parse_ts(store.last_proactive_ts())
    if last is not None:
        hours = (now - last).total_seconds() / 3600.0
        if hours < config.proactive_cooldown_hours:
            return False, f"冷却中（距上次 {hours:.1f}h < {config.proactive_cooldown_hours}h）"

    activity = last_user_activity(config, now)
    if activity is not None:
        minutes = (now - activity).total_seconds() / 60.0
        if 0 <= minutes < config.proactive_idle_minutes:
            return False, f"用户 {minutes:.0f} 分钟前还在聊天，别打断"

    return True, "可以发"


def build_directive(intent: str, due: str | None, *, kind: str, today: date) -> str:
    """把一条未闭合事件写成给角色的指令（不是台词）。"""
    if kind == "open_loop_overdue" and due:
        try:
            overdue = (today - date.fromisoformat(due)).days
        except ValueError:
            overdue = 0
        when = f"原定 {due}，已经过去 {overdue} 天" if overdue > 0 else f"原定 {due}"
    elif due:
        when = f"原定 {due}"
    else:
        when = "没有定日期"

    return (
        f"【导演指令】现在由你主动开口，不要等对方说话。{when}，对方提过「{intent}」这件事，"
        "到现在还没有结果。用你自己的语气自然地问一下进展，一句话就够，别像查户口，"
        "也别复述这条指令本身；如果对方不想说，就此打住。"
    )


def find_candidates(
    config: Config,
    store: MemoryStore,
    *,
    now: datetime | None = None,
    today: date | None = None,
    scope: str = "",
) -> list[Candidate]:
    """找出到点 / 逾期的未闭合事件。还没到期的、已经提够次数的都不算。"""
    now = now or datetime.now(timezone.utc)
    today = today or local(now).date()  # 到期日按本地日期算
    candidates: list[Candidate] = []
    for loop in store.list_open_loops("open", limit=200, scope=scope):
        due = loop.get("due")
        if not due:
            continue  # 没有日期的事没法定时，只能等用户自己提
        try:
            due_date = date.fromisoformat(str(due))
        except ValueError:
            continue
        if due_date > today:
            continue
        if store.nudge_count(int(loop["id"])) >= config.proactive_max_nudges:
            continue
        if store.has_delivered_pending(int(loop["id"])):
            # 已经推送过一次、正等用户在 ST 面板处理，避免冷却过期后每分钟重复推送
            continue
        overdue = (today - due_date).days
        kind = "open_loop_overdue" if overdue > 0 else "open_loop_due"
        candidates.append(
            Candidate(
                loop_id=int(loop["id"]),
                kind=kind,
                intent=loop["intent"],
                due=str(due),
                directive=build_directive(loop["intent"], str(due), kind=kind, today=today),
                reason=f"{'逾期' if overdue > 0 else '今天到期'} {overdue} 天" if overdue else "今天到期",
                scope=str(loop.get("scope") or "default"),
            )
        )
    return candidates


def plan(
    config: Config,
    store: MemoryStore,
    *,
    now: datetime | None = None,
    today: date | None = None,
    force: bool = False,
    scope: str = "",
) -> dict:
    """把到点的事件排成待发的主动消息。返回 {created, skipped, reason}。"""
    now = now or datetime.now(timezone.utc)
    candidates = find_candidates(config, store, now=now, today=today, scope=scope)
    if not candidates:
        return {"created": [], "skipped": [], "reason": "没有到点的未闭合事件"}

    if not force:
        allowed, why = gate(config, store, now)
        if not allowed:
            return {"created": [], "skipped": [c.intent for c in candidates], "reason": why}

    created = []
    created_at = now.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    for candidate in candidates[:1]:  # 一次只发一条，别刷屏
        message_id = store.add_proactive(
            loop_id=candidate.loop_id,
            kind=candidate.kind,
            intent=candidate.intent,
            due=candidate.due,
            directive=candidate.directive,
            created_at=created_at,
            scope=candidate.scope,
        )
        created.append({"id": message_id, **candidate.__dict__})
    return {
        "created": created,
        "skipped": [c.intent for c in candidates[1:]],
        "reason": "已排队" if created else "没有可发的",
    }


_INJECTED_SYSTEM_TAGS = ("【长期记忆】", "【关系状态】", "【安全边界", "【表达微调】", "【前情提要】", "【当前时间】")


def _extract_persona_from_record(record: dict) -> str:
    systems = []
    for m in (record.get("request") or {}).get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        s = str(m.get("content") or "")
        if "[Example Chat]" in s or "[Start a new Chat]" in s:
            break
        if any(tag in s for tag in _INJECTED_SYSTEM_TAGS):
            continue
        systems.append(s)
    return "\n\n".join(systems)


def _record_matches_scope(record: dict, target_scope: str) -> bool:
    from .director import extract_character_name

    client_scope = str((record.get("client") or {}).get("scope") or "").strip()
    if client_scope and client_scope == target_scope:
        return True
    messages = (record.get("request") or {}).get("messages") or []
    char_name = extract_character_name(messages)
    return bool(char_name and char_name == target_scope)


def draft_message(config: Config, message: dict, *, llm=None) -> str:
    """按对应角色 scope（优先）或最近一次轨迹里的角色设定拟一稿台词。没有轨迹就用中性口吻。"""
    from .upstream import open_upstream, resolve_model

    target_scope = str(message.get("scope") or "default").strip()
    want_scoped = bool(target_scope and target_scope != "default")
    persona = ""
    fallback_persona = ""
    for path in sorted(Path(config.log_dir).glob("trajectory-*.jsonl"), reverse=True):
        try:
            lines = path.read_text(encoding="utf-8").strip().splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            cand = _extract_persona_from_record(record)
            if not cand:
                continue
            if not fallback_persona:
                fallback_persona = cand
            if not want_scoped or _record_matches_scope(record, target_scope):
                persona = cand
                break
        if persona:
            break
    if not persona:
        persona = fallback_persona

    messages = [
        {
            "role": "system",
            "content": (persona or "你是一个温和、有分寸的陪伴型角色。")
            + "\n\n现在轮到你主动开口说一两句话，保持你原本的角色语气即可；不要解释，也不要复述导演指令本身。",
        },
        {"role": "user", "content": message["directive"]},
    ]
    if llm is not None:
        return llm(messages).strip()

    # 拟稿走自然语言对话通道（不传 MEMORY_REASONING_EFFORT=none）：
    # 实测本机 Ollama qwen3:4b 在非 JSON 对话下传 reasoning_effort=none 会关闭 <think> 分离，
    # 导致整段内心推理直接泄进草稿；保留正常思考分离并给足 max_tokens=2048 即可拿到干净台词。
    model = resolve_model(config, config.proactive_model or (config.model_ids[-1] if config.model_ids else None))
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048,
        "stream": False,
    }
    resp, status = open_upstream(config, payload, timeout=120.0)
    try:
        raw = resp.read()
    finally:
        try:
            resp.close()
        except Exception:
            pass
    if not 200 <= status < 300:
        raise RuntimeError(f"主动消息拟稿失败：HTTP {status}")
    parsed = json.loads(raw.decode("utf-8"))
    choices = parsed.get("choices") or []
    content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
    return str(content).strip()


def run_worker(
    config: Config,
    *,
    should_run=lambda: True,
    max_cycles: int | None = None,
    stop: threading.Event | None = None,
    on_report=None,
) -> None:
    """后台轮询：到点就排队一条。形状和记忆 worker 一样，方便测试。"""
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
        cycles += 1
        try:
            if should_run():
                with MemoryStore(config.memory_db) as store:
                    result = plan(config, store)
                    target_row = None
                    reason_text = ""
                    if result["created"]:
                        item = result["created"][0]
                        target_row = store.get_proactive(item["id"])
                        reason_text = str(item.get("reason") or "")
                    elif config.proactive_draft:
                        # 上一轮因前台让路或拟稿超时而暂缓送达的消息，在空闲周期自动补拟稿并送达
                        undelivered = store.list_undelivered_pending(limit=1)
                        if undelivered:
                            target_row = undelivered[0]

                    if target_row and not target_row.get("delivered_at"):
                        if on_report and result["created"]:
                            on_report(f"[proactive] 排队一条主动消息：{target_row['intent']}（{reason_text}）")
                        ready_to_deliver = True
                        if config.proactive_draft and not (target_row.get("draft") or "").strip():
                            if not should_run():
                                # 前台对话刚好进来，本周期暂缓拟稿与送达，等下一轮空闲再处理
                                ready_to_deliver = False
                            else:
                                try:
                                    draft = (draft_message(config, target_row) or "").strip()
                                    if draft:
                                        store.set_proactive_draft(target_row["id"], draft)
                                        target_row["draft"] = draft
                                    else:
                                        ready_to_deliver = False
                                        print(
                                            f"[proactive] 拟稿为空，暂缓送达 #{target_row['id']}（避免裸发导演指令）",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                except Exception as err:
                                    ready_to_deliver = False
                                    print(
                                        f"[proactive] 拟稿出错，暂缓送达 #{target_row['id']}：{type(err).__name__}: {err}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                        # 真实送达：webhook / macOS 通知。开启拟稿时绝不裸发原始导演指令。
                        if ready_to_deliver:
                            try:
                                from .delivery import deliver

                                for outcome in deliver(config, target_row):
                                    if outcome["ok"]:
                                        store.mark_delivered(target_row["id"], outcome["via"], outcome["detail"])
                                    if on_report:
                                        mark = "已送达" if outcome["ok"] else "送达失败"
                                        on_report(f"[proactive] {mark}（{outcome['via']}）：{outcome['detail']}")
                            except Exception as err:
                                print(f"[proactive] 送达出错：{type(err).__name__}: {err}", file=sys.stderr, flush=True)
        except Exception as err:  # 崩了不能带走代理
            print(f"[proactive] 出错：{type(err).__name__}: {err}", file=sys.stderr, flush=True)
        if max_cycles is not None:
            continue
        if stop is not None:
            if stop.wait(config.proactive_poll_seconds):
                return
        else:
            threading.Event().wait(config.proactive_poll_seconds)


# ---------- CLI ----------


def cmd_list(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        rows = store.list_proactive(args.status, limit=50)
    if not rows:
        print(f"没有{args.status or ''}的主动消息。")
        return 0
    for row in rows:
        print(f"[{row['id']:>3}] {row['status']:<10} {row['kind']:<18} {row['intent']}  due={row['due']}")
        print(f"      {row['directive'][:110]}")
        if row.get("draft"):
            print(f"      草稿：{row['draft']}")
        if row.get("delivered_at"):
            print(f"      已送达：{row['delivered_via']}（{row['delivered_at']}）{row.get('delivered_detail') or ''}")
    return 0


def cmd_deliver(config: Config, args) -> int:
    """手动把一条（或全部 pending）主动消息推一遍送达通道。"""
    from .delivery import deliver

    with MemoryStore(config.memory_db) as store:
        rows = (
            [store.get_proactive(args.id)] if args.id else store.list_proactive("pending", limit=20)
        )
        rows = [r for r in rows if r]
        if not rows:
            print("没有要送达的主动消息。")
            return 0
        for row in rows:
            outcomes = deliver(config, row)
            if not outcomes:
                print(f"[{row['id']}] 没有配置送达通道（PROACTIVE_WEBHOOK_URL / PROACTIVE_NOTIFY_MACOS）")
                continue
            for outcome in outcomes:
                if outcome["ok"]:
                    store.mark_delivered(row["id"], outcome["via"], outcome["detail"])
                print(f"[{row['id']}] {outcome['via']}: {'成功' if outcome['ok'] else '失败'}（{outcome['detail']}）")
    return 0


def cmd_plan(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        result = plan(config, store, force=args.force)
        if result["created"] and config.proactive_draft:
            for item in result["created"]:
                message = store.get_proactive(item["id"])
                if message:
                    draft = draft_message(config, message)
                    store.set_proactive_draft(item["id"], draft)
                    item["draft"] = draft
    print(f"原因：{result['reason']}")
    for item in result["created"]:
        print(f"  + [{item['id']}] {item['intent']}（{item['reason']}）")
        print(f"    {item['directive']}")
        if item.get("draft"):
            print(f"    草稿：{item['draft']}")
    for intent in result["skipped"]:
        print(f"  - 跳过：{intent}")
    return 0


def cmd_ack(config: Config, args) -> int:
    with MemoryStore(config.memory_db) as store:
        ok = store.set_proactive_status(args.id, args.action, args.note)
    print("ok" if ok else f"找不到 #{args.id} 或状态不合法")
    return 0 if ok else 1


def cmd_remind(config: Config, args) -> int:
    """手动加一个定时提醒（不走抽取器）：到点会变成一条主动消息。"""
    with MemoryStore(config.memory_db) as store:
        added = store.add_open_loops(
            "manual",
            datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            [{"subject": "用户", "intent": args.intent, "due": args.due}],
        )
    print(f"已加 {added} 条提醒：{args.intent}（{args.due}）")
    return 0
