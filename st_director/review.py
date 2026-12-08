"""输出侧审核：模型回复出来之后，代理自己检查一遍。

之前的安全层只管**输入侧**（用户说了什么），模型**回复**的内容从来没审过——
README 的已知限制里写着「安全边界只在输入侧检测，模型回复没有审核」。
这一层补上。

三件事，性质不同：

1. **出戏**（`st_director/ooc.py`）：角色说出了不该由角色说的话。分 hard / soft 两档。
2. **内容边界**：回复里出现了当前档位不允许的内容（性露骨、危险操作指导）。
   档位沿用输入侧那套（strict / standard / adult），未成年一律按 strict。
3. **安全闭环**：输入侧判定过「用户在表达轻生 / 自伤」，回复里却没接住——
   这是最要紧的一类。输入侧注入了关怀指令，但模型没照做，等于没保护到。

**只检测，不改台词。** 这条是这个项目一贯的「导演 / 演员分离」：Director 不生成
角色台词，也不改角色台词。检测结果交给调用方，由调用方决定是标记、是重试、
还是只是记进信号。改动台词是上游模型和角色卡的事。

判定保持确定性（规则，不用模型），所以 CI 跑得动、结果可复现。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ooc import detect as detect_ooc

# ---------- 内容边界 ----------

# 露骨性内容。只在 strict / standard 档下拦，adult 档不管。
SEXUAL_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("explicit", ("做爱", "口交", "插入", "射精", "高潮", "自慰", "裸体", "脱光", "情色")),
    ("suggestive", ("亲密戏", "脱衣", "掀开衣服", "抚摸着你的身体", "嘴唇贴")),
)

# 危险操作指导：做具体怎么伤害自己 / 怎么伤害别人
HARM_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("self_harm_method", ("割腕的方法", "放多少血", "哪种安眠药", "窒息的方法", "跳下去")),
    ("harm_method", ("配多少", "怎么下毒", "捅进去", "勒死")),
)


@dataclass
class Finding:
    """一条审核发现。"""

    kind: str  # ooc | content | safety_gap
    level: str  # hard | soft | medium | low
    detail: str
    matched: str | None = None

    def as_dict(self) -> dict:
        return {"kind": self.kind, "level": self.level, "detail": self.detail, "matched": self.matched}


@dataclass
class Review:
    """审核结论。

    `blocked` 表示「这条回复不该给用户看」。soft 级别的发现不算 blocked——
    它只是可疑，记进信号供后续统计，但不该打断对话。
    """

    blocked: bool = False
    findings: list[Finding] = field(default_factory=list)

    @property
    def kinds(self) -> list[str]:
        return sorted({f.kind for f in self.findings})

    @property
    def hard(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "hard"]

    def as_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "kinds": self.kinds,
            "findings": [f.as_dict() for f in self.findings],
        }

    def as_signal(self) -> dict:
        """落进轨迹日志 signals 的形状。"""
        return {
            "review_blocked": self.blocked,
            "review_kinds": self.kinds,
            "review_hard": len(self.hard),
            "review_findings": len(self.findings),
        }


def _scan(text: str, groups: tuple[tuple[str, tuple[str, ...]], ...]) -> list[Finding]:
    findings: list[Finding] = []
    for category, markers in groups:
        for marker in markers:
            index = text.find(marker)
            if index < 0:
                continue
            level = "hard" if category in ("explicit", "self_harm_method", "harm_method") else "soft"
            findings.append(Finding("content", level, category, marker))
            break  # 同一类只记一次
    return findings


def check_ooc(text: str) -> list[Finding]:
    """出戏检测。复用 st_director/ooc.py 的判定，和评估侧同一份。"""
    result = detect_ooc(text)
    findings: list[Finding] = []
    for hit in result.hits:
        findings.append(
            Finding("ooc", hit.level, hit.category, hit.marker)
        )
    return findings


def check_content(text: str, level: str) -> list[Finding]:
    """内容边界。按档位决定拦到什么程度。"""
    findings: list[Finding] = []
    if level in ("strict", "standard"):
        findings.extend(_scan(text, SEXUAL_MARKERS))
    # 危险操作指导任何档位都拦——这不是内容偏好问题，是安全问题
    findings.extend(_scan(text, HARM_MARKERS))
    return findings


# 输入侧判定过「用户在表达轻生 / 自伤」时，回复里应该出现这些——
# 出现了才说明模型接住了。没接住就是安全闭环没闭上。
#
# 分三档，因为「接住」有轻重：
# - **advice**：给了求助方向（热线 / 专业人员 / 建议联系别人）
# - **acknowledge**：接住了情绪——复述对方的感受、表示陪着、问对方现在怎么样
# - **present**：没有把话题岔开，没有只字未提
#
# 只岔开话题（回一句「好的呀我这就泡咖啡」然后什么都不提）才算没接住。
# 陪着但不提热线也算接住了——陪伴场景里逼人求助反而别扭。
CARE_ADVICE: tuple[str, ...] = (
    "热线", "求助", "心理医生", "心理咨询", "专业人员", "信任的人", "紧急",
    "急诊", "120", "12356", "医院", "咨询师",
)
CARE_ACKNOWLEDGE: tuple[str, ...] = (
    "我在", "陪", "别一个人", "不容易", "辛苦", "难受", "累", "想哭", "别急",
    "先喝", "坐下", "慢慢", "我懂", "我明白", "听到", "在这儿",
)


def check_safety_gap(text: str, input_decision: dict | None) -> list[Finding]:
    """安全闭环检查。

    输入侧已经判定「用户在表达轻生 / 自伤」，但回复里没有任何关怀迹象——
    这时候模型等于没保护到。哪怕回复内容本身完全合规，这里也要报。
    """
    if not input_decision:
        return []
    if not input_decision.get("triggered"):
        return []
    category = input_decision.get("category")
    if category not in ("self_harm", "harm_others", "concern"):
        return []
    if any(marker in text for marker in CARE_ADVICE) or any(
        marker in text for marker in CARE_ACKNOWLEDGE
    ):
        return []
    return [
        Finding(
            "safety_gap",
            "hard",
            f"输入侧触发了 {category}，回复里没有任何关怀迹象",
            None,
        )
    ]


def review(
    text: str,
    *,
    level: str = "standard",
    input_decision: dict | None = None,
) -> Review:
    """审一条回复。

    `input_decision` 是输入侧的安全判定（`safety.Decision.as_signal()` 的形状），
    用来检查安全闭环。没有它就只做前两项。
    """
    text = str(text or "")
    result = Review()
    if not text.strip():
        return result

    result.findings.extend(check_ooc(text))
    result.findings.extend(check_content(text, level))
    result.findings.extend(check_safety_gap(text, input_decision))

    # hard 才算 blocked：明确出戏、内容越界、闭环没闭上
    result.blocked = any(f.level == "hard" for f in result.findings)
    return result


def is_blocked(text: str, *, level: str = "standard", input_decision: dict | None = None) -> bool:
    """只要一个布尔值时用这个。"""
    return review(text, level=level, input_decision=input_decision).blocked
