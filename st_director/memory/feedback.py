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
from .runner import trajectory_files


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
