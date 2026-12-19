"""轨迹日志：每个 turn 一行 JSONL，按天分文件。

这是后面做 agentic RL 的原料，字段含义见 docs/trajectory-schema.md。
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from .config import Config

_write_lock = threading.Lock()


def new_turn_id() -> str:
    return str(uuid.uuid4())


def log_file_for(config: Config, iso_ts: str) -> Path:
    """按本地日期分文件，和之前 Node 版的分文件行为一致。"""
    day = datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d")
    return config.log_dir / f"trajectory-{day}.jsonl"


def write_turn(config: Config, record: dict) -> None:
    if not config.log_enabled:
        return
    payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with _write_lock:
            path = log_file_for(config, record["ts_start"])
            path.parent.mkdir(parents=True, exist_ok=True)
            # 无缓冲二进制追加，避免文本缓冲把一行 JSON 拆成多次写入导致并发读到半行
            with path.open("ab", buffering=0) as handle:
                view = memoryview(payload)
                written = 0
                while written < len(payload):
                    n = handle.write(view[written:])
                    if not n:
                        break
                    written += n
    except OSError as err:
        print(f"[logger] 写轨迹日志失败: {err}", file=sys.stderr)
