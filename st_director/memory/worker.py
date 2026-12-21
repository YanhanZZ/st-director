"""后台抽取 worker：对话空闲时把新的轨迹记录抽成记忆。

为什么要有「空闲」判断：本地 Ollama 只有一个 GPU，抽取请求和主对话会互相排队。
只在没有对话请求在飞的时候抽取，就基本不会拖慢用户的下一句话。
"""

from __future__ import annotations

import sys
import threading
import time

from ..config import Config
from .extract import make_llm
from .runner import LogCursor, run_extract
from .sleeptime import run_sleeptime_cycle
from .store import MemoryStore

FAILED = ("llm_error", "parse_error")


def _still_retryable(config: Config, pending: list[dict]) -> list[dict]:
    """留下还没成功、且没到重试上限的记录。"""
    if not pending:
        return []
    with MemoryStore(config.memory_db) as store:
        keep = []
        for record in pending:
            info = store.processed_info(record.get("turn_id", ""))
            if not info:
                continue
            status, attempts = info
            if status == "extracted" or attempts >= config.memory_max_attempts:
                continue
            keep.append(record)
    return keep


def run_worker(
    config: Config,
    *,
    should_run=lambda: True,
    llm=None,
    max_cycles: int | None = None,
    stop: threading.Event | None = None,
    on_report=None,
) -> None:
    """轮询日志并抽取。max_cycles 方便测试（跑几轮就返回）。

    游标读过就前进，所以失败的轮次不会自己被重扫到——这里单独维护一个待重试队列，
    每轮先把队列里的记录再试一遍，直到成功或达到 MEMORY_MAX_ATTEMPTS。
    """
    if not config.log_enabled:
        return
    call = llm or make_llm(config)
    cursor = LogCursor()
    pending: list[dict] = []
    cycles = 0
    last_sleeptime_at = 0.0
    while max_cycles is None or cycles < max_cycles:
        cycles += 1
        try:
            if should_run():
                fresh = run_extract(
                    config,
                    limit=config.memory_batch,
                    cursor=cursor,
                    llm=call,
                    should_continue=should_run,
                )
                pending.extend(r.record for r in fresh.results if r.status in FAILED and r.record)

                retryable = _still_retryable(config, pending)
                retried = (
                    run_extract(
                        config,
                        records=retryable,
                        retry_failed=True,
                        max_attempts=config.memory_max_attempts,
                        llm=call,
                        should_continue=should_run,
                    )
                    if retryable and should_run()
                    else None
                )
                if retried is not None:
                    pending.extend(r.record for r in retried.results if r.status in FAILED and r.record)
                pending = _still_retryable(config, pending)

                done = [r for r in (fresh.results + (retried.results if retried else [])) if r.status == "extracted"]
                if done and on_report:
                    facts = sum(r.added for r in done)
                    episodes = sum(r.episodes_added for r in done)
                    conflicts = sum(r.conflicts for r in done)
                    on_report(
                        f"[memory] 抽取 {len(done)} 轮：事实 +{facts}，事件 +{episodes}，冲突 {conflicts}"
                    )

                # Sleep-Time Compute：空闲期按间隔运行确定性整理与核心记忆简报预编译
                if getattr(config, "sleeptime_enabled", False) and should_run():
                    interval_s = max(60.0, float(getattr(config, "sleeptime_interval_minutes", 30.0)) * 60.0)
                    now_mono = time.monotonic()
                    if last_sleeptime_at <= 0.0 or (now_mono - last_sleeptime_at) >= interval_s:
                        with MemoryStore(config.memory_db) as store:
                            st_res = run_sleeptime_cycle(
                                config,
                                store,
                                should_continue=should_run,
                            )
                        last_sleeptime_at = time.monotonic()
                        if on_report and (st_res["consolidated_actions"] or st_res["cards_updated"]):
                            on_report(
                                f"[sleeptime] 规则清理 {st_res['consolidated_actions']} 项，"
                                f"更新记忆简报 {st_res['cards_updated']} 份"
                            )
        except Exception as err:  # worker 崩了不能带走代理
            print(f"[memory] 抽取出错：{type(err).__name__}: {err}", file=sys.stderr, flush=True)
        if max_cycles is not None:
            continue
        if stop is not None:
            if stop.wait(config.memory_poll_seconds):
                return
        else:
            threading.Event().wait(config.memory_poll_seconds)
