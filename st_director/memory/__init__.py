"""Phase 1：旁路记忆抽取。

读轨迹日志 → 调 LLM 抽事实和事件 → 写 SQLite 记忆库。
**不注入上下文**：这一阶段只把记忆存下来，不影响对话质量。
"""

from .extract import LLMError, ParseError, TurnResult, extract_turn, parse_extraction
from .store import ALLOWED_KINDS, MemoryStore

__all__ = [
    "ALLOWED_KINDS",
    "LLMError",
    "MemoryStore",
    "ParseError",
    "TurnResult",
    "extract_turn",
    "parse_extraction",
]
