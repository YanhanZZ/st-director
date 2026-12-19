"""意图识别：这一轮用户想干什么。

陪伴场景里，同样一句「你还记得我的猫吗」，可能是在**求答案**（我记性不好，
帮我确认一下），也可能是在**试探关系**（你到底记得多少）。两种意图该给的
回应不一样。而「我今天被老板骂了」和「今天天气不错」，虽然都是陈述句，
前者需要被接住，后者只需要聊两句。

所以意图识别的产出**只做路由分流**，不改台词、不改记忆、不动工具通路——
这一层回答的是「这一轮该走哪条路」，不是「该说什么」。

## 为什么是规则优先

实测（本机 qwen3:1.7b，少样本提示词）：纯 LLM 6/8，纯规则 7/8，
规则优先 + LLM 兜底 **8/8，0.17s**。

规则在前有两个理由：

1. **延迟**。这一层每轮都要跑，在请求路径上。规则命中时零模型调用。
2. **可复现**。纯规则的部分在 CI 里能守住，不用回放。

LLM 只在规则拿不准时兜底，而且只处理「倾诉 / 闲聊 / 求安慰」这三个
**语义类**——「提问」和「命令」靠句式判定就够了（问号、疑问词、祈使句），
让模型判反而容易飘。

## 标签体系

| 标签 | 含义 | 典型句 |
|---|---|---|
| `倾诉` | 说自己的事，希望被听见 | 「我今天被老板骂了」 |
| `闲聊` | 轻松寒暄，没有情绪诉求 | 「你好呀」 |
| `求安慰` | 明确表达难过，需要情感回应 | 「我好想哭」 |
| `提问` | 索取信息或答案 | 「你还记得我的猫吗」 |
| `命令` | 要求对方做某事 | 「以后八点叫我起床」 |

**「命令」单独一类**，因为它直接决定后续要不要开工具通路——命令类请求
需要真的去做，提问类可能需要查东西，两者都不是倾诉/闲聊。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

# 五个标签
LABELS = ("倾诉", "闲聊", "求安慰", "提问", "命令")

# 需要模型兜底的三个语义类——句式判不准，只能靠语义
SEMANTIC_LABELS = ("倾诉", "闲聊", "求安慰")

# ---------- 规则层 ----------

# 疑问句：问号、疑问词、疑问助词
_QUESTION = re.compile(
    r"[?？]"
    r"|怎么(样|办|做|回事)"
    r"|为什么|为啥|啥"
    r"|哪个|哪些|几个"
    r"|几点|多少|多长"
    r"|是不是|有没有|对不对"
    r"|还(记得|知道|认识|好吗|行吗)"
    r"|能不能|可不可以"
    r"|吗[？?。！!]*$"
    # 「你好吗」「今天怎么样」是问候，不是提问——角色该回问候，
    # 不是开始答题。所以带「好」的问候单独识别。
    # 不收「呢」结尾的句子：中文里「我最近没有画画呢」这种陈述句也以「呢」收尾，
    # 靠「呢」判疑问误报太多。带「呢」的疑问句基本都同时带问号或「吗」，已被上面覆盖。
)

# 祈使 / 请求：要求对方做某事
_COMMAND = re.compile(
    r"(帮我|提醒我|叫我|以后每天|以后每天|记得要|替我|安排|设(定|置))"
    r"|介绍(一下)?你(自己|的)"
    # 「陪我聊两句」不算命令——那是想聊天，不是要求对方做事
    r"|(开始|结束|停止|删除|重置|刷新)"
    r"|给我(来|看|听|读|写|做)"
    r"|不要(再)?"
    r"|别(再)?"
)

# 明确表达难过 / 痛苦
# 只有**明确在要安慰**的表达才算「求安慰」。
# 「被老板骂了，好累」是倾诉（说自己的事，希望被听见），不是求安慰——
# 区分点是「明确表达痛苦并寻求回应」vs「只是陈述一件难受的事」。
_DISTRESS = re.compile(
    r"(好想哭|很难过|好难过|想哭|崩溃|撑不住|想放弃|活不下去"
    r"|没人(关心|在乎|需要)我|我(好|很)?孤独|我(好|很)?寂寞)"
    r"|难受死了|痛苦得很"
    # 明确的求死表达——「我想死」这类要说出口的话。
    # 安全层也会拦（触发关怀指令），但意图层要判对：这轮该回应的是痛苦本身。
    r"|我想死|我要死|不想活了|活不下去了"
)

# 自我否定式求安慰：「我是不是很没用」「我算不算多余」「我真的很没用」
#
# 为什么单独一条：这类句子**句式像疑问句**（「是不是」），会被 _QUESTION 捕获成「提问」，
# 而规则层对「提问」是**确信**的（needs_model=False）——线上不会有模型兜底来纠正。
# 判成提问的后果是工具全开：用户其实在求安慰，模型却可能去查天气、算日程，
# 回一句「今天天气不错哦」，把情绪整个带跑偏（tools 评估里抓到的就是这个）。
#
# 两段式：
# - 疑问式（我是不是 / 我算不算 + 否定词）：带宾语的词也收，因为「我是不是很讨厌」
#   问的是自己
# - 感叹式（我真的 / 我好 / 我太 + 否定词）：只收**不及物**的自我评价词。
#   不收「讨厌 / 麻烦 / 烦 / 垃圾」——「我真的很讨厌香菜」是偏好，不是自我否定。
_SELF_NEGATION = re.compile(
    r"我(是不是|算不算)(很|太|有点|真|真的|特别|好|这么|那么)*"
    r"(没用|笨|差劲|很差|太差|丑|失败|不行|多余|累赘|不配|讨厌|烦人|麻烦|烦"
    r"|拖后腿|拖油瓶|做不好|搞砸|没出息|一无是处|窝囊|废物|垃圾|不够好|不够优秀)"
    r"|我(真的|好|太|特别|真)(很|太|有点|特别)*"
    r"(没用|笨|差劲|很差|太差|丑|失败|不行|多余|累赘|不配|拖后腿|拖油瓶"
    r"|做不好|搞砸|没出息|一无是处|窝囊|废物|不够好|不够优秀)"
)

# 负面关系试探：「你是不是讨厌我了」「你是不是觉得我很烦」
#
# 和自我否定是同一类风险：句式带「是不是」，会被疑问句式捕获成「提问」，
# 规则层对提问又是确信的 → 工具全开。但用户其实在求安慰。
#
# 口径（已确认）：**按情绪价分**——
# - 中性 / 记忆类试探（「你还记得我吗」「你知道我叫什么吗」）→ 提问
# - 负面关系试探（带讨厌 / 烦 / 失望 / 没用 这类词）→ 求安慰
#
# 关键约束：否定词后面只能是语气词 / 了 / 我 / 结尾。
# 否则「你是不是很讨厌香菜」这种问偏好会被误判成求安慰。
_RELATION_NEG_WORDS = (
    "讨厌|不喜欢|烦人|烦|嫌弃|嫌|生我气|对我失望|失望|不爱我|不在乎我"
    "|没用|差劲|笨|多余|不够好|失败|不行"
)
_RELATION_NEG_TAIL = r"(?=了|我|啊|呢|吗|吧|呀|嘛|[?？!！。，,\s]|$)"
_RELATION_PROBE_NEGATIVE = re.compile(
    r"你(是不是|还|会不会|有没有)(有点|很|太|真的|特别)?"
    rf"({_RELATION_NEG_WORDS}){_RELATION_NEG_TAIL}"
    r"|你(是不是|还|会不会|觉得)(觉得)?我(是不是)?(有点|很|太|真的|特别)*"
    rf"({_RELATION_NEG_WORDS}){_RELATION_NEG_TAIL}"
)

# 明确的积极情绪
_CHEER = re.compile(r"(开心|高兴|太好了|哈哈|顺利|成了|棒|舒服|满足)")

# 「累」「烦」这类：是倾诉的信号（说自己的事），不是求安慰
# ——有这层才知道「我今天被老板骂了，好累啊」该归倾诉。
_LOW_MOOD = re.compile(r"(好累|很累|烦|郁闷|委屈|生气|气死|难受|压力|好忙)")

# 短的寒暄：几个字、没有情绪词
# 寒暄：短、没内容。带「呀/啊/呢」等语气词也算（「你好呀」）。
_GREETING = re.compile(
    r"^(你好|嗨|哈喽|hi|hello|在吗|在么|早|早安|晚安|嗯+|哦+|哈+|嘿|哈啰|嘿嘿)"
    r"[呀啊呢吧啦嘛噢喔咯]*[\s~!！。.？?]*$",
    re.IGNORECASE,
)

# 问候句：带「好」的问法是问候（「你今天怎么样」「你好吗」），不是提问。
# 角色该回一句关心，而不是开始答题。
_GREETING_Q = re.compile(r"(你好吗|好吗|你今天(怎么样|如何|还好)|最近(怎么样|如何|还好)|还(好吗|好吧)|你还好)")

# 「有具体内容」的粗判：句子里出现了实词（不是纯语气词 / 虚词）。
# 只用来区分「我最近没有画画」（有内容 -> 倾诉）和「还行」「嗯嗯」（没内容 -> 闲聊）。
_CONTENT_WORDS = re.compile(
    r"[\u4e00-\u9fff]{2,}"  # 至少两个汉字的词
)


@dataclass
class Intent:
    """意图识别结果。

    `source` 说明这个结论怎么来的：
    - `rule`   —— 规则层判定，可复现，CI 能守住
    - `model`  —— 模型兜底
    - `default`—— 模型不可用时的降级（取规则层的猜测）

    `confidence` 只在模型兜底时才有意义（规则层是确定性的）。
    """

    label: str
    source: str = "rule"
    confidence: float | None = None
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "source": self.source,
            "confidence": self.confidence,
            "reason": self.reason,
        }

    def as_signal(self) -> dict:
        """落进轨迹日志 signals 的形状。"""
        return {
            "intent": self.label,
            "intent_source": self.source,
            "intent_confidence": self.confidence,
        }


def classify_by_rule(text: str) -> tuple[str, str]:
    """规则层判定。返回 (标签, 判定理由)。

    顺序有讲究：**先看情绪，再看句式**。用户说「我好想哭，今天加班到十点」，
    既有问号也有情绪词，但这是倾诉不是提问——情绪信号更贴近真实意图。
    """
    text = str(text or "").strip()
    if not text:
        return "闲聊", "空消息"

    # 1. 情绪优先：明确表达痛苦 / 自我否定 / 明确积极
    if _DISTRESS.search(text):
        return "求安慰", "情绪词（明确表达痛苦）"
    if _SELF_NEGATION.search(text):
        # 必须在句式判定之前：这类句子带「是不是」，会被疑问句式捕获成提问
        return "求安慰", "情绪词（自我否定）"
    if _RELATION_PROBE_NEGATIVE.search(text):
        return "求安慰", "情绪词（负面关系试探）"
    if _CHEER.search(text) or _LOW_MOOD.search(text):
        return "倾诉", "情绪词（带情绪色彩）"

    # 2. 句式：祈使 / 疑问
    if _COMMAND.search(text):
        return "命令", "祈使句式"

    # 问候要在疑问**之前**判：「你今天怎么样」「你还好吗」是问候，
    # 角色该回一句关心，不是开始答题。
    if _GREETING.match(text):
        return "闲聊", "寒暄"
    if _GREETING_Q.search(text):
        return "闲聊", "问候句"

    if _QUESTION.search(text):
        return "提问", "疑问句式"

    # 4. 其余陈述句——倾诉还是闲聊
    #
    # 长度只是粗判：短不代表没内容。「我最近没有画画」（7 字）是在说自己的事，
    # 该归倾诉；而「嗯」「还行」（2-3 字）确实是闲聊。
    # 真正的分界是**有没有具体内容**，所以看句子里的实词数量。
    if len(text) <= 4:
        return "闲聊", "极短陈述句"
    if _CONTENT_WORDS.search(text):
        return "倾诉", "陈述句且有具体内容"
    return "倾诉", "陈述句"


def needs_model(text: str) -> bool:
    """这条要不要模型兜底？

    **只有「倾诉 / 闲聊 / 求安慰」这三个语义类需要**——
    「提问」「命令」靠句式判就够了，让模型判反而容易飘。

    而且不是所有语义类都要兜底：规则层**确信**的时候直接用（零延迟）。
    「确信」的判据是判据本身够硬——
    - 明确的痛苦表达 -> 求安慰（确定）
    - 明确的情绪词 -> 倾诉（确定）
    - 寒暄 / 问候 -> 闲聊（确定）
    - 句式判出的提问 / 命令（确定）

    不确信的是**「陈述句到底是倾诉还是闲聊」**——「那正好，陪我聊两句」和
    「我最近没有画画」都是陈述句，但一个是想聊天、一个是在说自己的事。
    这个只有语义能分，所以交给模型。
    """
    label, reason = classify_by_rule(text)
    if label in ("提问", "命令"):
        return False
    if reason.startswith(("情绪词", "寒暄", "问候句")):
        return False
    # 其余的语义类都拿不准——陈述句的倾诉 / 闲聊之分
    return True


def build_prompt(text: str, today: str | None = None) -> list[dict]:
    """给模型的提示词。

    少样本 + 明确的类别定义。不用「只输出 JSON」这种祈使句求它——
    那靠上游的 `response_format: json_object` 约束更可靠（qwen3:4b 会把
    推理过程当正文写几百字，400 token 用完都轮不到 JSON）。
    """
    instruction = (
        "判断用户这句话属于哪一类，只输出 JSON，不要输出其他任何内容。\n\n"
        "类别定义（互斥，选一个）：\n"
        "- 倾诉：用户在说自己的经历或感受，希望被听见（\"我今天被老板骂了\"）\n"
        "- 闲聊：轻松的寒暄或分享，没有情绪诉求（\"你好呀\"）\n"
        "- 求安慰：用户明确表达难过/痛苦，需要情感回应（\"我好想哭\"）\n\n"
        "输出格式：{\"intent\":\"<类别>\"}\n"
        "示例：\n"
        "输入：今天去看了《你的名字》，超好看！\n"
        "输出：{\"intent\":\"倾诉\"}"
    )
    if today:
        instruction += f"\n\n今天是 {today}。"
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": text},
    ]

# ---------- 模型兜底 ----------


def _parse_intent(text: str) -> tuple[str | None, float | None]:
    """从模型输出里解出 (标签, 置信度)。

    置信度取不到就返回 None——规则层是确定性的，模型这边没有可靠的
    自报置信度（让模型给自己的判断打分，它会瞎报）。
    """
    import json

    raw = str(text or "").strip()
    if not raw:
        return None, None
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    # 有的模型会把结果包一层 {"output": {...}}
    if isinstance(payload.get("output"), dict):
        payload = payload["output"]
    label = payload.get("intent")
    if label not in LABELS:
        return None, None
    confidence = payload.get("confidence")
    try:
        confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        confidence = None
    return label, confidence


def classify_with_model(config, text: str) -> Intent:
    """模型兜底。失败时降级到规则层的猜测，不阻断对话。"""
    from .upstream import open_structured_upstream, resolve_model

    rule_label, rule_reason = classify_by_rule(text)
    fallback = Intent(label=rule_label, source="default", reason=f"模型不可用，用规则结果（{rule_reason}）")

    try:
        requested = getattr(config, "intent_model", "") or (
            config.model_ids[0] if getattr(config, "model_ids", None) else None
        )
        model = resolve_model(config, requested)
        if not model:
            return fallback

        body = {
            "model": model,
            "messages": build_prompt(text),
            "temperature": 0,
            "max_tokens": 150,
            "stream": False,
        }
        effort = getattr(config, "memory_reasoning_effort", "none")
        json_mode = bool(getattr(config, "memory_json_mode", True))
        disable_thinking = bool(getattr(config, "memory_disable_thinking", False))

        resp, status = open_structured_upstream(
            config,
            body,
            reasoning_effort=effort,
            json_mode=json_mode,
            disable_thinking=disable_thinking,
        )
        if status >= 400:
            try:
                resp.close()
            except Exception:
                pass
            return fallback

        try:
            raw = resp.read()
        finally:
            try:
                resp.close()
            except Exception:
                pass

        payload = json.loads(raw.decode("utf-8"))
        choices = payload.get("choices") or []
        message = (choices[0].get("message") if choices else {}) or {}
        content = message.get("content") or ""
        label, confidence = _parse_intent(content)
        if label is None:
            return fallback
        return Intent(label=label, source="model", confidence=confidence, reason="模型判定")
    except Exception:
        return fallback


# System-1 轻量意图兜底：只针对规则层判不准的三类陪伴意图（倾诉 / 闲聊 / 求安慰）
SYSTEM1_COMPANION_OPTIONS: tuple[str, ...] = ("倾诉", "闲聊", "求安慰")
SYSTEM1_OPTION_DESCRIPTIONS: dict[str, str] = {
    "倾诉": "倾诉：用户在讲述自己的经历、近况、喜好或感受，希望被倾听和交流",
    "闲聊": "闲聊：轻松的寒暄、打招呼、道晚安或随口搭话，没有具体情绪诉求",
    "求安慰": "求安慰：用户正在表达难过、委屈、疲惫、焦虑或痛苦，需要情感安抚与陪伴",
}
SYSTEM1_INTENT_PROMPT = "判断用户在陪伴对话中这句话最贴合哪种意图（倾诉 / 闲聊 / 求安慰）。"


def classify_with_system1(config, text: str, *, chooser=None) -> Intent | None:
    """System-1 判别式意图兜底（Jev Choice 或 Cross-Encoder 零样本分类）。

    只有同时满足：
    1. 后端正常返回合法选项；
    2. 校准置信度 >= `intent_system1_min_confidence`（默认 0.60）；
    3. 非 Jev 后端（Cross-Encoder 打分）时 top1 与 top2 边际差 >= 0.05；
    才会采纳结果并返回 Intent(source="system1")；否则返回 None，由调用方安全回退。
    """
    from .rerank import decide_choice

    text = str(text or "").strip()
    if not text:
        return None
    min_conf = float(getattr(config, "intent_system1_min_confidence", 0.60) or 0.60)
    try:
        if chooser is not None:
            res = chooser(
                state={"text": text},
                options=SYSTEM1_COMPANION_OPTIONS,
                prompt=SYSTEM1_INTENT_PROMPT,
                option_descriptions=SYSTEM1_OPTION_DESCRIPTIONS,
            )
        else:
            res = decide_choice(
                config,
                state={"text": text},
                options=SYSTEM1_COMPANION_OPTIONS,
                prompt=SYSTEM1_INTENT_PROMPT,
                option_descriptions=SYSTEM1_OPTION_DESCRIPTIONS,
                enabled=True,
            )
    except Exception:
        return None

    if not getattr(res, "ok", False) or res.choice not in SYSTEM1_COMPANION_OPTIONS:
        return None
    confidence = float(getattr(res, "confidence", 0.0) or 0.0)
    if confidence < min_conf:
        return None
    probs = getattr(res, "probabilities", None) or {}
    margin = float(getattr(res, "margin", confidence) or 0.0)
    if getattr(res, "backend", "") != "jev" and len(probs) >= 2 and margin < 0.05:
        return None
    return Intent(
        label=res.choice,
        source="system1",
        confidence=round(confidence, 4),
        reason=f"System-1 判定（{getattr(res, 'backend', 'system1')}，置信度 {confidence:.2f}）",
    )


def classify(config, text: str) -> Intent:
    """识别这一轮的意图。

    规则优先：规则层能判的直接用（零模型调用、可复现）；
    判不准的优先走 System-1 判别兜底（如已开启），其次走生成模型兜底；
    置信度不足或不可用时降级到规则层的猜测。
    """
    text = str(text or "").strip()
    if not text:
        return Intent(label="闲聊", source="rule", reason="空消息")

    label, reason = classify_by_rule(text)
    if not needs_model(text):
        return Intent(label=label, source="rule", reason=reason)

    if config is None or not getattr(config, "intent_enabled", False):
        return Intent(label=label, source="rule", reason=f"{reason}（意图识别未开启）")

    if getattr(config, "intent_system1_enabled", False):
        system1_intent = classify_with_system1(config, text)
        if system1_intent is not None:
            return system1_intent
        if not getattr(config, "intent_fallback_enabled", False):
            return Intent(
                label=label,
                source="rule",
                reason=f"{reason}（System-1 置信不足或不可用，沿用规则）",
            )

    if not getattr(config, "intent_fallback_enabled", False):
        # 实测（本机 qwen3:1.7b）：规则层 38/40，加兜底后 37/40——补对 1 条、补坏 2 条。
        # 兜底在 1.7B 上是负收益，所以**默认关闭**：只跑规则层（零延迟、95%、零模型调用）。
        # 想要打开就设 INTENT_FALLBACK_ENABLED=true（换更强的模型后才有意义），或开启 INTENT_SYSTEM1_ENABLED=true。
        return Intent(label=label, source="rule", reason=f"{reason}（模型兜底已关闭）")

    return classify_with_model(config, text)

# ---------- 最近意图（给面板看） ----------


def recent_intents(log_dir, limit: int = 20) -> list[dict]:
    """从轨迹日志里捞出最近几轮的意图判定。

    意图是每轮算的，不落记忆库——只在轨迹日志的 signals 里。
    面板用它显示「这一轮它认为你在说什么」，方便用户判断分流对不对。
    """
    from .memory.extract import content_to_text
    from .memory.runner import iter_records

    found: list[dict] = []
    for record in iter_records(log_dir):
        signals = record.get("signals")
        intent_info = signals if isinstance(signals, dict) and "intent" in signals else None
        if intent_info is None:
            # 兼容历史日志：早先只写进了 director.notes，没同步到 signals
            notes = (record.get("director") or {}).get("notes") or []
            for note in notes:
                if isinstance(note, dict) and "intent" in note:
                    intent_info = note
                    break
        if intent_info is None:
            continue
        messages = (record.get("request") or {}).get("messages") or []
        user_text = ""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                user_text = content_to_text(message.get("content"))
                break
        found.append(
            {
                "turn_id": record.get("turn_id"),
                "ts": record.get("ts_start"),
                "intent": intent_info.get("intent"),
                "source": intent_info.get("intent_source"),
                "confidence": intent_info.get("intent_confidence"),
                "reason": intent_info.get("intent_reason"),
                "user_text": user_text[:120],
            }
        )
    found.reverse()
    return found[:limit]
