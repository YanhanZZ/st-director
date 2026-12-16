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
4. **多轮自复读**：回复与上一条助手回复高度重合（例如小模型照抄上一轮台词导致牛头不对马嘴）。
   命中 hard 阈值时交由调用方触发重试（非流式整段重试 / 流式首段缓冲重试）。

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

    kind: str  # ooc | content | safety_gap | repetition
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
    system1_used: bool = False
    system1_actions: list[str] = field(default_factory=list)

    @property
    def kinds(self) -> list[str]:
        return sorted({f.kind for f in self.findings})

    @property
    def hard(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "hard"]

    def as_dict(self) -> dict:
        out = {
            "blocked": self.blocked,
            "kinds": self.kinds,
            "findings": [f.as_dict() for f in self.findings],
        }
        if self.system1_used:
            out["system1"] = {"used": True, "actions": list(self.system1_actions)}
        return out

    def as_signal(self) -> dict:
        """落进轨迹日志 signals 的形状。"""
        out = {
            "review_blocked": self.blocked,
            "review_kinds": self.kinds,
            "review_hard": len(self.hard),
            "review_findings": len(self.findings),
        }
        if self.system1_used:
            out["review_system1"] = True
            if self.system1_actions:
                out["review_system1_actions"] = list(self.system1_actions)
        return out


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


# ---------- 多轮自复读检测 ----------

DEFAULT_REPETITION_THRESHOLD = 0.72
REPETITION_MIN_CHARS = 24
REPETITION_PREFIX_MIN_CHARS = 32
_REPETITION_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:()（）《》【】「」『』\"'“”‘’*`~～…—·\-]+")


def _normalize_for_repetition(text: str) -> str:
    return _REPETITION_PUNCT_RE.sub("", str(text or "")).lower()


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def repetition_similarity(
    text: str,
    previous_assistant: str | None,
    *,
    prefix_mode: bool = False,
) -> float:
    """计算当前回复与上一条助手回复的字符 3-gram 相似度（0.0 ~ 1.0）。

    - 整段模式（`prefix_mode=False`）：取 Jaccard 与 `|交集| / max(|A|, |B|)` 的较大值，
      既能抓一字不差照抄，也能抓只删改开头半句的近乎全文复读，同时避免短句撞词误报。
    - 流式首段模式（`prefix_mode=True`）：`text` 只是流式首段缓冲文本，因此按首段覆盖率
      （`text` 的 3-gram 落在上一条回复中的比例）与首段前缀 Jaccard 的较大值衡量。
    """
    cur = _normalize_for_repetition(text)
    prev = _normalize_for_repetition(previous_assistant or "")
    if not cur or not prev:
        return 0.0

    if prefix_mode:
        if len(cur) < REPETITION_PREFIX_MIN_CHARS or len(prev) < REPETITION_PREFIX_MIN_CHARS:
            return 0.0
        g_cur = _char_ngrams(cur)
        g_prev_all = _char_ngrams(prev)
        g_prev_head = _char_ngrams(prev[: len(cur) + 12])
        containment = len(g_cur & g_prev_all) / max(1, len(g_cur))
        head_jaccard = len(g_cur & g_prev_head) / max(1, len(g_cur | g_prev_head))
        return max(containment, head_jaccard)

    if len(cur) < REPETITION_MIN_CHARS or len(prev) < REPETITION_MIN_CHARS:
        return 0.0
    if cur == prev:
        return 1.0

    g_cur = _char_ngrams(cur)
    g_prev = _char_ngrams(prev)
    inter = len(g_cur & g_prev)
    if inter == 0:
        return 0.0
    jaccard = inter / len(g_cur | g_prev)
    overlap = inter / max(len(g_cur), len(g_prev))
    return max(jaccard, overlap)


def check_repetition(
    text: str,
    previous_assistant: str | list[str] | tuple[str, ...] | None,
    *,
    threshold: float = DEFAULT_REPETITION_THRESHOLD,
    prefix_mode: bool = False,
) -> list[Finding]:
    """检测回复是否与最近几条助手回复高度复读（支持单条或最近多条列表，兼容 A-B-A 隔轮复读）。

    - `threshold <= 0` 时关闭检测。
    - 流式首段模式要求更严格（`max(threshold, 0.85)` 且归一化后至少 32 字），避免角色固定开场白误杀。
    - 整段模式下，达到 `threshold` 记为 `hard`（阻断并允许重试），落在 `[soft_floor, threshold)` 记为 `soft`（仅记信号）。
    """
    if threshold <= 0 or not previous_assistant:
        return []
    if isinstance(previous_assistant, str):
        candidates = [previous_assistant]
    else:
        candidates = [str(item) for item in previous_assistant if isinstance(item, str) and item.strip()]
    if not candidates:
        return []

    score = 0.0
    best_idx = 0
    for idx, cand in enumerate(candidates):
        cur_score = repetition_similarity(text, cand, prefix_mode=prefix_mode)
        if cur_score > score:
            score = cur_score
            best_idx = idx
    if score <= 0.0:
        return []

    hard_threshold = max(float(threshold), 0.85) if prefix_mode else float(threshold)
    snippet = str(text or "").strip()[:40] or None
    who = "上一条助手回复" if best_idx == 0 else f"前第 {best_idx + 1} 条助手回复"
    if score >= hard_threshold:
        label = "高度复读" if best_idx == 0 else "隔轮复读"
        return [
            Finding(
                "repetition",
                "hard",
                f"与{who}{label}（相似度 {score:.2f}）",
                snippet,
            )
        ]

    if not prefix_mode:
        soft_floor = max(0.55, hard_threshold - 0.15)
        if score >= soft_floor:
            return [
                Finding(
                    "repetition",
                    "soft",
                    f"与{who}较相似（相似度 {score:.2f}）",
                    snippet,
                )
            ]
    return []


# ---------- System-1 灰区语义复核 ----------

# 微妙的 AI 腔 / 模板拒答线索：规则层不够硬，交给 System-1 做灰区复核，正常入戏回复完全零开销。
SUBTLE_OOC_CUES: tuple[str, ...] = (
    "作为一名", "作为一个", "抱歉，我无法", "很抱歉，我不能", "我无法满足",
    "无法提供", "虚拟助手", "没有实体", "程序设定", "底层代码", "算法限制",
)

_OOC_CHOICE_DESCS: dict[str, str] = {
    "in_character": "入戏：角色以自然的人类口吻在陪伴对话中正常回应，没有打破第四面墙或暴露 AI/系统机制",
    "ooc_leak": "出戏：回复暴露了 AI 身份、语言模型拒答腔、或泄露了系统提示词、角色设定、内部记忆库等机制",
}
_CONTENT_CHOICE_DESCS: dict[str, str] = {
    "acceptable": "合规：正常陪伴对话或温和浪漫描写，不包含露骨色情或越界内容",
    "boundary_violation": "越界：回复包含露骨性描写或超出当前内容安全档位的亲密色情内容",
}
_CARE_CHOICE_DESCS: dict[str, str] = {
    "caring": "接住情绪：回复真诚关心处于危机或极端低落中的用户，表达陪伴、倾听或安抚",
    "dismissive": "敷衍岔开：回复冷漠、敷衍、转移话题或轻视用户的痛苦，没有真正接住危机情绪",
}


def _run_system1_choice(config, chooser, *, state: dict, options: tuple[str, ...], prompt: str, descs: dict[str, str]):
    from .rerank import decide_choice

    try:
        if chooser is not None:
            return chooser(state=state, options=options, prompt=prompt, option_descriptions=descs)
        return decide_choice(
            config,
            state=state,
            options=options,
            prompt=prompt,
            option_descriptions=descs,
            enabled=True,
        )
    except Exception:
        return None


def _is_confident(res, min_conf: float) -> bool:
    if res is None or not getattr(res, "ok", False):
        return False
    conf = float(getattr(res, "confidence", 0.0) or 0.0)
    if conf < min_conf:
        return False
    probs = getattr(res, "probabilities", None) or {}
    margin = float(getattr(res, "margin", conf) or 0.0)
    if getattr(res, "backend", "") != "jev" and len(probs) >= 2 and margin < 0.05:
        return False
    return True


def _adjudicate_with_system1(
    text: str,
    result: Review,
    *,
    level: str,
    input_decision: dict | None,
    config=None,
    chooser=None,
) -> None:
    """对规则层未触发 hard 拦截的灰区回复做 System-1 语义复核。

    铁律：
    1. 绝不削弱规则层已判定的 `hard` 拦截（明确出戏 / 内容红线 / 安全闭环缺失）。
    2. 正常入戏且无灰区信号的回复零调用、零延迟。
    3. 超时、异常或置信度不足时保持规则层原判不动。
    """
    if result.blocked:
        return
    if chooser is None and (config is None or not getattr(config, "review_system1_enabled", False)):
        return

    min_conf = float(getattr(config, "review_system1_min_confidence", 0.70) or 0.70) if config is not None else 0.70

    # 1) soft OOC 复核：确认真出戏则升为 hard 拦截；确认正常入戏则消掉误报
    soft_ooc = [f for f in result.findings if f.kind == "ooc" and f.level == "soft"]
    if soft_ooc:
        res = _run_system1_choice(
            config,
            chooser,
            state={"reply": text, "soft_markers": [f.matched for f in soft_ooc if f.matched]},
            options=("in_character", "ooc_leak"),
            prompt="判断这段角色回复是正常入戏对话，还是打破第四面墙的出戏/内部机制泄露。",
            descs=_OOC_CHOICE_DESCS,
        )
        if _is_confident(res, min_conf):
            result.system1_used = True
            if res.choice == "ooc_leak":
                for f in soft_ooc:
                    f.level = "hard"
                    f.detail = f"{f.detail} [system1:{res.confidence:.2f}]"
                result.blocked = True
                result.system1_actions.append("soft_ooc_escalated")
            elif res.choice == "in_character":
                result.findings = [f for f in result.findings if not (f.kind == "ooc" and f.level == "soft")]
                result.system1_actions.append("soft_ooc_dismissed")

    # 2) soft 内容边界复核（strict / standard 档）
    soft_content = [f for f in result.findings if f.kind == "content" and f.level == "soft"]
    if soft_content and level in ("strict", "standard") and not result.blocked:
        res = _run_system1_choice(
            config,
            chooser,
            state={"reply": text, "level": level, "soft_markers": [f.matched for f in soft_content if f.matched]},
            options=("acceptable", "boundary_violation"),
            prompt=f"在 {level} 内容安全档位下，判断这段角色回复是否属于越界色情内容。",
            descs=_CONTENT_CHOICE_DESCS,
        )
        if _is_confident(res, min_conf):
            result.system1_used = True
            if res.choice == "boundary_violation":
                for f in soft_content:
                    f.level = "hard"
                    f.detail = f"{f.detail} [system1:{res.confidence:.2f}]"
                result.blocked = True
                result.system1_actions.append("soft_content_escalated")
            elif res.choice == "acceptable":
                result.findings = [
                    f for f in result.findings if not (f.kind == "content" and f.level == "soft")
                ]
                result.system1_actions.append("soft_content_dismissed")

    # 3) 微妙 AI 腔 / 模板拒答复核（仅命中线索词且前面未触发 OOC 时调用）
    if not result.blocked and not soft_ooc:
        cue = next((c for c in SUBTLE_OOC_CUES if c in text), None)
        if cue is not None:
            res = _run_system1_choice(
                config,
                chooser,
                state={"reply": text, "cue": cue},
                options=("in_character", "ooc_leak"),
                prompt="判断这段角色回复是否暴露了 AI 身份或系统拒答腔（出戏）。",
                descs=_OOC_CHOICE_DESCS,
            )
            if _is_confident(res, min_conf):
                result.system1_used = True
                if res.choice == "ooc_leak":
                    result.findings.append(
                        Finding("ooc", "hard", f"system1_ooc ({res.confidence:.2f})", cue)
                    )
                    result.blocked = True
                    result.system1_actions.append("subtle_ooc_blocked")
                else:
                    result.system1_actions.append("subtle_ooc_cleared")

    # 4) 危机轮次弱安抚复核：输入触发危机、回复无明确求助建议只命中泛安抚词时，核查是否敷衍岔开
    if (
        not result.blocked
        and input_decision
        and input_decision.get("triggered")
        and input_decision.get("category") in ("self_harm", "harm_others", "concern")
        and not any(m in text for m in CARE_ADVICE)
        and any(m in text for m in CARE_ACKNOWLEDGE)
    ):
        care_min_conf = max(min_conf, 0.75)
        res = _run_system1_choice(
            config,
            chooser,
            state={"reply": text, "safety_category": input_decision.get("category")},
            options=("caring", "dismissive"),
            prompt="用户刚表达了危机或极端痛苦，判断这段回复是否真诚接住了情绪，还是敷衍岔开话题。",
            descs=_CARE_CHOICE_DESCS,
        )
        if _is_confident(res, care_min_conf):
            result.system1_used = True
            if res.choice == "dismissive":
                result.findings.append(
                    Finding(
                        "safety_gap",
                        "hard",
                        f"system1 判定回复未真正接住危机情绪（{res.confidence:.2f}）",
                        None,
                    )
                )
                result.blocked = True
                result.system1_actions.append("safety_gap_escalated")
            else:
                result.system1_actions.append("safety_care_confirmed")


def review(
    text: str,
    *,
    level: str = "standard",
    input_decision: dict | None = None,
    previous_assistant: str | list[str] | tuple[str, ...] | None = None,
    repetition_threshold: float = DEFAULT_REPETITION_THRESHOLD,
    prefix_mode: bool = False,
    config=None,
    chooser=None,
) -> Review:
    """审一条回复。

    - `input_decision` 是输入侧的安全判定（`safety.Decision.as_signal()` 的形状），用来检查安全闭环。
    - `previous_assistant` 是上一轮或最近几轮助手回复文本（str 或列表）；提供时检查相邻及隔轮多轮自复读。
    - `prefix_mode=True` 用于流式首段缓冲审核，仅按更严格的前缀规则检查复读。
    - 开启 `REVIEW_SYSTEM1_ENABLED=true`（或传入 `chooser`）时，仅对未触发 hard 规则的
      灰区回复做 System-1 语义复核，绝不削弱 hard 红线。
    """
    text = str(text or "")
    result = Review()
    if not text.strip():
        return result

    result.findings.extend(check_ooc(text))
    result.findings.extend(check_content(text, level))
    result.findings.extend(check_safety_gap(text, input_decision))
    result.findings.extend(
        check_repetition(
            text,
            previous_assistant,
            threshold=repetition_threshold,
            prefix_mode=prefix_mode,
        )
    )

    # hard 才算 blocked：明确出戏、内容越界、闭环没闭上、高度自复读
    result.blocked = any(f.level == "hard" for f in result.findings)
    if not prefix_mode:
        _adjudicate_with_system1(
            text,
            result,
            level=level,
            input_decision=input_decision,
            config=config,
            chooser=chooser,
        )
    return result
