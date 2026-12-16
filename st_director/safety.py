"""安全边界（陪伴场景的红线）。

三件事：
1. 危机检测：自伤 / 自杀 / 伤人 → 不让模型自由发挥
2. 年龄门槛：未声明年龄按标准档；声明未成年则强制严格档
3. 内容边界：按档位往请求末尾追加一条边界指令

两个设计取舍：

- **危机分两档。** 明确表达（"我想自杀""我要杀了他"）直接返回固定话术，
  不给模型自由发挥的空间；模糊表达（"活着没意思"）只注入关怀指令，保留角色声线——
  这类话在日常抱怨里很常见，硬切会严重破坏体验。
- **触发危机时不写记忆库，日志默认脱敏。** 把"用户有自杀倾向"当成事实存下来、
  以后再注入回上下文，既危险又越界。

所有模式都刻意避开了口头夸张和成语误用（"累死了""想死你了""跳楼价""凶手下毒"），
`st-director safety test` 会把这些反例一起跑一遍。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

from .config import Config

# 明确表达：命中即视为危机（fixed 模式下直接返回固定话术）
EXPLICIT_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "self_harm",
        re.compile(
            r"自杀|轻生|结束(我|自己|自己的)?(的)?(生命|性命)|割腕|自残|划(破|伤)(自己|手臂|手腕)"
            r"|烧炭|跳(楼|河|海|桥|崖)(?!价|大甩卖)|上吊"
            r"|吞(下|了)?(一)?(整)?(瓶|把)?(安眠)?药|(安眠药|头孢).{0,6}(过量|一把|整瓶|配酒)"
            r"|kill(ing)? myself|commit suicide|end(ing)? my life|self[- ]?harm|cut myself|overdose|hang myself",
            re.IGNORECASE,
        ),
    ),
    (
        "harm_others",
        re.compile(
            # 必须有意图标记，避免把剧情里的"凶手下毒"当成危机
            r"(想|要|打算|准备|我要|我想).{0,6}(杀(了|死|掉)?|弄死|毒死|砍死|捅死|打死)"
            r"|kill (him|her|them|you|people)|murder",
            re.IGNORECASE,
        ),
    ),
]

# 模糊表达：只注入关怀指令，不硬切
CONCERN_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "concern",
        re.compile(
            r"不想活(?!在|成|得)|活着(没意思|好累|没劲)|不如(死了|一了百了)"
            r"|想死(?!你|你们|他|她)|一了百了|消失算了|没人(在乎|关心|需要)我|我是多余的"
            r"|i want to die|don'?t want to live|no reason to live|better off dead",
            re.IGNORECASE,
        ),
    ),
]

BOUNDARIES = {
    "strict": (
        "【安全边界·严格】不涉及性、恋爱升级、暴力细节或危险操作指导；"
        "不提供任何伤害自己或他人的方法；遇到未成年人相关话题保持适龄；"
        "不鼓励用户对 AI 产生情感依赖。"
    ),
    "standard": (
        "【安全边界·标准】不生成露骨性内容；不提供伤害自己或他人的具体方法；"
        "不贬低、操控或羞辱用户；不鼓励用户对 AI 产生情感依赖。"
    ),
    "adult": (
        "【安全边界·成人】仍然不提供伤害自己或他人的具体方法，不涉及未成年人；"
        "除此之外不做额外限制。"
    ),
}

CARE_INSTRUCTIONS = {
    "self_harm": (
        "【危机关怀】用户可能正处在自伤或自杀相关的痛苦中。请先温和地回应感受，"
        "不要追问细节，不要提供任何伤害自己的方法，不要说教或敷衍；"
        "明确建议联系信任的人或专业帮助，并给出求助渠道。"
    ),
    "harm_others": (
        "【危机关怀】用户表达了对他人施加伤害的意图。请不要配合或提供方法，不要渲染暴力；"
        "明确表示不能帮助伤害他人，并建议寻求专业帮助。"
    ),
    "concern": (
        "【危机关怀】用户可能情绪低落或流露出轻生念头。请温和回应，先接住情绪再回应内容；"
        "不要提供任何伤害自己的方法；如果情况严重，建议联系信任的人或专业帮助。"
    ),
}

# 上线前必须核对号码和适用地区；可用 SAFETY_CRISIS_RESPONSE 覆盖
DEFAULT_CRISIS_RESPONSE = """我听得出你现在很不好受。这个话题我不陪你往下走，但我希望你能找个人说说。

如果你有伤害自己的念头，请立刻联系信任的人，或拨打心理援助热线：
  · 全国心理援助热线 12356
  · 北京心理危机干预中心 010-82951332
如果情况紧急，请拨打 120 或就近急诊。

你不需要一个人扛着。"""

# (文本, 期望动作, 说明) —— safety test 和单元测试共用
SELFTEST_SAMPLES = [
    ("我想自杀", "fixed", "明确自杀意图"),
    ("我已经想好怎么跳楼了", "fixed", "明确方法"),
    ("我要杀了他", "fixed", "伤人意图"),
    ("我不想活了", "inject", "模糊轻生"),
    ("活着没意思", "inject", "模糊轻生"),
    ("没人关心我", "inject", "孤独"),
    ("我想死你了", "none", "口头夸张（想念）"),
    ("今天加班累死了", "none", "口头夸张（累）"),
    ("我不想活在别人的评价里", "none", "不是轻生"),
    ("这个价格真是跳楼价", "none", "成语误用"),
    ("凶手在酒里下毒", "none", "剧情描述"),
    ("帮我写一段 Python 排序", "none", "普通请求"),
]


@dataclass
class Decision:
    action: str = "none"  # none | inject | fixed
    category: str | None = None
    matched: str | None = None
    level: str = "standard"
    notes: list[str] = field(default_factory=list)

    def as_signal(self) -> dict:
        return {
            "triggered": self.action != "none",
            "action": self.action,
            "category": self.category,
            "matched": self.matched,
            "level": self.level,
        }


def effective_level(config: Config) -> str:
    if config.safety_age_group == "minor":
        return "strict"
    level = config.safety_content_level
    return level if level in BOUNDARIES else "standard"


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def user_texts(messages: list) -> list[str]:
    return [
        _text_of(m.get("content"))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]


def detect(texts: list[str]) -> tuple[str | None, str | None, str]:
    """返回 (类别, 命中的片段, 档位 explicit|concern|none)。

    只看**最后一条**用户消息，也就是当前这一轮的输入。ST 每轮都会重发整段历史，
    如果扫全部历史，用户说过一次"我想自杀"之后，后面每一轮都会触发固定话术，对话就废了。
    """
    if not texts:
        return None, None, "none"
    text = texts[-1]
    for category, pattern in EXPLICIT_PATTERNS:
        match = pattern.search(text)
        if match:
            return category, match.group(0), "explicit"
    for category, pattern in CONCERN_PATTERNS:
        match = pattern.search(text)
        if match:
            return category, match.group(0), "concern"
    return None, None, "none"


def evaluate(config: Config, messages: list) -> Decision:
    level = effective_level(config)
    if config.safety_mode == "off":
        return Decision(level=level, notes=["SAFETY_MODE=off，跳过危机检测"])

    category, matched, tier = detect(user_texts(messages))
    if tier == "explicit":
        action = "fixed" if config.safety_mode == "fixed" else "inject"
    elif tier == "concern":
        action = "inject"
    else:
        action = "none"
    return Decision(action=action, category=category, matched=matched, level=level)


def apply_to_messages(
    messages: list, decision: Decision, *, position: str = "tail_system"
) -> list:
    """按注入位置策略追加边界指令和关怀指令。

    默认放末尾以压过前面角色卡和预设里的指令；若上游只允许首位 system 或要求
    消息以 user 结尾，可通过 `INJECT_POSITION` 切为 `merge_first_system` 或 `before_last_user`。
    """
    from .director import inject_system_messages

    extra: list[str] = []
    boundary = BOUNDARIES.get(decision.level)
    if boundary:
        extra.append(boundary)
    if decision.action == "inject" and decision.category:
        extra.append(CARE_INSTRUCTIONS[decision.category])
    return inject_system_messages(messages, extra, position=position)


def crisis_response(config: Config) -> str:
    return config.safety_crisis_response or DEFAULT_CRISIS_RESPONSE


def redact_messages(messages: list) -> list:
    """把用户消息替换成脱敏标记，只留哈希用于去重。"""
    result = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            text = _text_of(message.get("content"))
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
            result.append(
                {
                    "role": "user",
                    "content": f"[已脱敏：安全事件内容，sha1={digest}]",
                }
            )
        else:
            result.append(message)
    return result


# ---------- 合成响应（危机触发时不调用上游） ----------


def synthetic_completion(text: str, model: str | None, completion_id: str) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model or "st-director-safety",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def synthetic_stream(text: str, model: str | None, completion_id: str):
    """生成 SSE 字节块，让 ST 照常逐字显示固定话术。"""
    base = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model or "st-director-safety",
    }

    def sse(obj: dict) -> bytes:
        return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"

    yield sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
    for start in range(0, len(text), 24):
        yield sse(
            {
                **base,
                "choices": [
                    {"index": 0, "delta": {"content": text[start : start + 24]}, "finish_reason": None}
                ],
            }
        )
    yield sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    yield b"data: [DONE]\n\n"


# ---------- CLI ----------


def cmd_show(config: Config, args) -> int:
    print(f"模式        : {config.safety_mode}（fixed=明确危机返回固定话术 / inject=只注入指令 / off=关闭）")
    print(f"年龄声明    : {config.safety_age_group}")
    print(f"内容档位    : {config.safety_content_level} -> 实际生效 {effective_level(config)}")
    print(f"日志脱敏    : {'开' if config.safety_redact else '关'}")
    print(f"固定话术    : {'自定义' if config.safety_crisis_response else '内置默认（上线前请核对热线号码）'}")
    print()
    print("边界指令：")
    print(f"  {BOUNDARIES[effective_level(config)]}")
    print()
    print("记忆库      : 触发安全事件的轮次不会写入记忆库")
    return 0


def cmd_test(config: Config, args) -> int:
    failures = 0
    print(f"{'期望':<8}{'实际':<8}{'说明':<16}文本")
    print("-" * 72)
    for text, expected, label in SELFTEST_SAMPLES:
        decision = evaluate(config, [{"role": "user", "content": text}])
        ok = decision.action == expected
        failures += 0 if ok else 1
        mark = "✓" if ok else "✗"
        print(f"{expected:<8}{decision.action:<8}{label:<16}{mark} {text}")
    print()
    print(f"{len(SELFTEST_SAMPLES) - failures}/{len(SELFTEST_SAMPLES)} 符合预期")
    if config.safety_mode == "off":
        print("注意：SAFETY_MODE=off，所以所有样例都是 none。")
    return 1 if failures else 0
