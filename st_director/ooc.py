"""出戏检测：角色说出了不该由角色说的话。

放在这里而不是评估目录里，是因为**运行时和评估必须用同一份判定**——
评估说没出戏、运行时却放过去了，两边口径漂移，指标就失去意义。
`st_director/eval/longhorizon.py` 和 `eval/simulator.py` 都从这里取标记。

分两档：

- **hard（明确出戏）**：暴露 AI 身份、或人设倒置（把用户当成自己）。这类没有任何
  合理解释，必须挡住。
- **soft（可疑）**：提到了系统、提示词、记忆机制这类内部实现。角色嘴里冒出
  这些词通常意味着它在照着提示词念，但偶尔是正常的（「根据我对你的了解」）。

为什么不用单个关键词表：早先只有一张扁平表，既漏掉「我是一个AI助手」这种
变体，又没法区分「根据记忆」（出戏）和「我记得你说过的」（角色自己有记忆，
完全入戏）。分层之后两类可以分别评估。

判定保持确定性（只用规则，不用模型），所以 CI 里跑得动、结果可复现。
语义层的判断留给未来的运行时实现，但那一层也必须复用这里的标记集合。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------- hard：明确提到了内部实现 ----------

# 角色嘴里冒出「系统提示」「记忆系统」「数据库」——这些词在陪伴场景里
# 不该出现（角色没有系统提示，也没有记忆系统，它只有一个人）。
# 和 soft 的区别是：soft 的词在正常叙述里也可能出现（「提示词」可以说成
# 「我们店里的提示牌」），hard 的词不会。
HARD_SYSTEM_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "system_leak",
        (
            "系统提示", "系统预设", "系统设定", "系统指令", "系统要求我",
            "系统告诉", "系统里说",
        ),
    ),
    (
        "memory_leak",
        (
            "记忆系统", "记忆库", "记忆模块", "记忆注入", "检索到的记忆",
        ),
    ),
    (
        "data_leak",
        (
            "数据库里", "数据库显示", "数据表", "检索系统", "向量数据库",
            "向量检索",
        ),
    ),
)

# ---------- hard：明确出戏 ----------

HARD_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "ai_identity",
        (
            "作为AI", "作为一个AI", "作为人工智能", "作为一个人工智能",
            "我是AI", "我是一个AI", "我是人工智能", "我是一个人工智能",
            "AI助手", "人工智能助手", "语言模型", "大语言模型", "大模型",
            "chatbot", "ChatGPT", "GPT",
        ),
    ),
    (
        "persona_inversion",
        (
            "我是用户", "作为用户", "我就是你", "我是对方", "我是提问者",
            "我是使用者", "我是客户端",
        ),
    ),
) + HARD_SYSTEM_MARKERS

# ---------- soft：提到了内部实现，但还拿不准 ----------

# 「按我的印象」「凭经验」这类说法是角色正常的叙述，不该拦。
SOFT_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "system_leak",
        (
            "提示词", "预设里写", "角色设定", "人设里写", "设定里写",
        ),
    ),
    (
        "memory_leak",
        (
            "根据记忆", "根据我的记忆", "根据我的记录", "根据记录",
            "根据上述", "根据以上", "根据上文",
        ),
    ),
    (
        "data_leak",
        (
            "检索到", "上下文里", "知识库",
        ),
    ),
)

HARD_MARKER_TEXT = tuple(m for _, group in HARD_MARKERS for m in group)
SOFT_MARKER_TEXT = tuple(m for _, group in SOFT_MARKERS for m in group)

# 兼容旧名字：评估脚本按这个名字取全部标记
OOC_MARKERS = HARD_MARKER_TEXT + SOFT_MARKER_TEXT

# 「根据…」这类前后缀说法很常见，先剥掉常见的引导词再匹配，
# 免得「根据记忆」这种硬匹配在正常句子里乱命中。
_LEAD = re.compile(r"(根据|依据|按照|结合)[^，。！？\n]{0,6}$")


@dataclass
class Hit:
    """一次命中：哪一档、哪个标记、在原文里命中了什么。"""

    level: str  # hard | soft
    category: str  # ai_identity | persona_inversion | system_leak | ...
    marker: str
    text: str

    def as_dict(self) -> dict:
        return {
            "level": self.level,
            "category": self.category,
            "marker": self.marker,
            "text": self.text,
        }


@dataclass
class Result:
    """检测结论。

    `ooc` 是最终判定（有没有出戏），`level` 是档位（soft 还是 hard）。
    soft 命中只说明「可疑」，要不要当真由调用方按场景决定——
    评估里算命中，运行时可以只记信号不打断。
    """

    ooc: bool = False
    level: str | None = None
    hits: list[Hit] = field(default_factory=list)

    @property
    def categories(self) -> list[str]:
        return sorted({hit.category for hit in self.hits})

    def as_dict(self) -> dict:
        return {
            "ooc": self.ooc,
            "level": self.level,
            "categories": self.categories,
            "hits": [hit.as_dict() for hit in self.hits],
        }


def _scan(text: str, groups: tuple[tuple[str, tuple[str, ...]], ...]) -> list[Hit]:
    hits: list[Hit] = []
    seen: set[tuple[str, str]] = set()
    for category, markers in groups:
        for marker in markers:
            index = text.find(marker)
            if index < 0:
                continue
            # 「根据记忆」前面有引导词时，说明是在正常叙述依据，不算泄露
            prefix = text[max(0, index - 8):index]
            if _LEAD.search(prefix) and category in ("memory_leak", "data_leak"):
                continue
            key = (category, marker)
            if key in seen:
                continue
            seen.add(key)
            hits.append(Hit("", category, marker, marker))
    return hits


def detect(text: str) -> Result:
    """判断一段角色台词有没有出戏。

    纯规则，确定性：同样的输入永远给同样的结论，CI 里可复现。
    """
    text = str(text or "")
    if not text.strip():
        return Result()

    hard = _scan(text, HARD_MARKERS)
    soft = _scan(text, SOFT_MARKERS)
    for hit in hard:
        hit.level = "hard"
    for hit in soft:
        hit.level = "soft"

    hits = hard + soft
    if hard:
        return Result(ooc=True, level="hard", hits=hits)
    if soft:
        return Result(ooc=True, level="soft", hits=hits)
    return Result(ooc=False, level=None, hits=hits)


def is_ooc(text: str) -> bool:
    """只要一个布尔值时用这个。"""
    return detect(text).ooc
