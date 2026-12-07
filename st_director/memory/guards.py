"""抽取结果的确定性护栏（第二道防线）。

`parse_extraction` 只负责把模型输出解析成结构；这里负责判断**这条东西该不该进记忆库**。
和瞬时状态护栏同一个思路：负面规则放在代码里，不堆在提示词里——实测把这类规则写进
提示词，qwen3:1.7b 会学成「什么都不抽」（召回 0.81 → 0.33）。

三条护栏，都是外部数据集（DuRecDial）暴露出来的：

1. **可追溯（grounding）**：事实必须在这句话里留下内容痕迹；待办事件的意图必须**基本**
   出现在这句话里。抓的是「照抄提示词里的例子」——无关轮次凭空多出一条
   `周五面试 due=2026-12-12`。事实用宽松的痕迹检查（严格版会误杀同义词和类别词），
   待办用严格的二元组重合（意图通常就是原话里的词）。
2. **言语行为不是事实**：谓词是「说 / 陈述 / 说话者 / 知道」这类，描述的是「用户说了话」，
   不是用户的事实。
3. **主体必须是用户本人**：`user_fact` / `user_preference` 说的是用户自己的事；
   用户在聊第三方（明星、朋友）时，关于第三方的信息不是用户事实。

每条都能单独关（`MEMORY_GUARD_*`），因为它们都会同时影响精确率和召回率，
需要分别看效果。
"""

from __future__ import annotations

import re

# 谓词是「说话这个动作」而不是「用户是什么样的人」
SPEECH_ACT_PREDICATES = {
    "说", "说话", "说话者", "陈述", "表示", "提到", "提及", "询问", "问", "回答", "答",
    "知道", "听说", "认为", "觉得", "声称", "表达", "描述", "评价", "评论", "吐槽",
}

# 抽取提示词 few-shot 例子里出现过的具体内容。模型会照抄它们（实测在无关轮次里
# 凭空抽出「周五面试 due=2026-12-12」），所以这些词在原文里没出现时一律不算数。
# tests/test_guards.py 里有一条测试守着它和 INSTRUCTION 保持同步。
EXAMPLE_TOKENS = ("插画师", "手冲咖啡", "周五面试", "加班", "报告", "面试")

FIRST_PERSON = ("我", "咱", "俺", "本人", "自己", "在下")
THIRD_PARTY_PRONOUNS = ("他", "她", "它", "他们", "她们", "这位", "对方", "那个人")

_PUNCT = re.compile(r"[\s，。！？、；：,.!?;:()（）《》【】\"'“”‘’…—·\-]+")


def normalize(text) -> str:
    """去空白和标点，只留字符——判「在不在原文里」用。"""
    return _PUNCT.sub("", str(text or "")).lower()


def _bigrams(text: str) -> set[str]:
    compact = normalize(text)
    return {compact[i : i + 2] for i in range(len(compact) - 1)} if len(compact) >= 2 else set()


def grounded(needle: str, haystack: str, *, threshold: float = 0.5) -> bool:
    """needle 能不能在 haystack 里找到依据。

    先看是不是子串；不是的话看 needle 的二元组有多少落在 haystack 里。
    后者是为了容忍正常改写：「周五面试」对「我周五要面试」是 2/3 = 0.67，算有依据；
    「周五面试」对「他可是我最喜欢的明星呢」是 0，不算。
    """
    n, h = normalize(needle), normalize(haystack)
    if not n or not h:
        return False
    if n in h:
        return True
    grams = _bigrams(needle)
    if not grams:
        return False
    hit = sum(1 for gram in grams if gram in h)
    return hit / len(grams) >= threshold


# 事实里这些字不承载内容，算「痕迹」时要跳过
STOP_CHARS = set("用户是了的在有和我你他她它这那也就都还又很吧呢啊哦嗯")


def has_trace(fact: dict, user_text: str) -> bool:
    """这条事实在原文里有没有留下**任何内容痕迹**。

    比 `grounded()` 宽松：只要谓词 / 取值 / 陈述里有任意一段连续 2 字以上的内容
    出现在原文里就算。原因是实测严格版本会误杀同义和类别词——
    「我和我妈一起住」抽出 `家人 / 母亲`（「母亲」不在原文）、「养了一只猫」抽出
    `养了一只猫 / 宠物`（「宠物」不在原文），这两条都是真事实。

    它拦不住「大部分内容是编的、但有一两个字碰巧撞上」的情况，
    拦得住的是**整条凭空出现**（照抄提示词例子、纯幻觉）。
    """
    haystack = normalize(user_text)
    if not haystack:
        return False
    for field in ("predicate", "object", "statement"):
        value = normalize(fact.get(field))
        # 切成连续的内容片段（按停用字断开），取长度 ≥ 2 的
        chunk = ""
        chunks: list[str] = []
        for char in value:
            if char in STOP_CHARS:
                if len(chunk) >= 2:
                    chunks.append(chunk)
                chunk = ""
            else:
                chunk += char
        if len(chunk) >= 2:
            chunks.append(chunk)
        if any(piece in haystack for piece in chunks):
            return True
    return False


def _third_party_context(user_text: str, obj: str, *, window: int = 4) -> bool:
    """取值前面紧跟着第三人称代词（「他曾经 3 次入围…」），多半说的是别人。"""
    text = str(user_text or "")
    target = str(obj or "")
    if not target:
        return False
    index = text.find(target)
    if index < 0:
        return False
    before = text[max(0, index - window) : index]
    return any(pronoun in before for pronoun in THIRD_PARTY_PRONOUNS)


def _leaks_example(fact: dict, user_text: str) -> str | None:
    """这条事实是不是把提示词例子里的内容搬过来了。返回命中的例子词。"""
    haystack = normalize(user_text)
    blob = normalize(f"{fact.get('predicate')}{fact.get('object')}{fact.get('statement')}")
    for token in EXAMPLE_TOKENS:
        if normalize(token) in blob and normalize(token) not in haystack:
            return token
    return None


def apply_guards(
    facts: list[dict],
    loops: list[dict],
    user_text: str,
    *,
    grounding: bool = True,
    grounding_facts: bool = False,
    grounding_loops: bool = True,
    example_leak: bool = True,
    speech_act: bool = True,
    subject: bool = True,
) -> tuple[list[dict], list[dict], list[str]]:
    """返回 (保留的 facts, 保留的 loops, 告警)。不修改传入的对象。

    开关分得细是因为它们的影响方向不一样（实测见 docs/eval.md 的护栏消融）：
    - `grounding` 是总开关；`grounding_facts` / `grounding_loops` 单独控制
    - 事实的痕迹检查默认**关**：它会误杀同义词（「母亲」对「我妈」），
      换来的精确率提升在现有三套评估集上不足以抵消召回损失
    - 待办的意图检查默认**开**：意图通常就是原话里的词，严格检查几乎不误杀，
      而且能拦住「照抄例子」这种凭空出现的待办
    """
    warnings: list[str] = []
    kept_facts: list[dict] = []
    kept_loops: list[dict] = []

    has_first_person = any(marker in str(user_text or "") for marker in FIRST_PERSON)

    for index, fact in enumerate(facts):
        kind = str(fact.get("kind") or "")
        predicate = str(fact.get("predicate") or "")
        obj = str(fact.get("object") or "")

        if speech_act and normalize(predicate) in {normalize(p) for p in SPEECH_ACT_PREDICATES}:
            warnings.append(f"facts[{index}] 谓词是言语行为（{predicate}），不是用户事实，已丢弃")
            continue

        if example_leak:
            leaked = _leaks_example(fact, user_text)
            if leaked:
                warnings.append(f"facts[{index}] 照抄了提示词例子里的「{leaked}」，原文没有，已丢弃")
                continue

        if grounding and grounding_facts and not has_trace(fact, user_text):
            warnings.append(f"facts[{index}] 在这句话里找不到任何内容痕迹，已丢弃：{obj}")
            continue

        if subject and kind in ("user_fact", "user_preference"):
            # 两个条件必须同时成立。只看「没有第一人称」会误杀
            # 「上周的面试已经结束了」「你不能用中文回复吗」这种中文里省掉主语的句子；
            # 只看「取值前有第三人称代词」会误杀「我和我妈一起住，她退休了」。
            if not has_first_person and _third_party_context(user_text, obj):
                warnings.append(
                    f"facts[{index}] 没有第一人称且取值「{obj}」前是第三人称代词，疑似第三方信息，已丢弃"
                )
                continue

        kept_facts.append(fact)

    for index, loop in enumerate(loops):
        intent = str(loop.get("intent") or "")
        if example_leak and not grounded(intent, user_text):
            # 只在「整体找不到依据」时才判泄漏：否则「周五面试」对「我周五有个面试」
            # 会因为子串对不上被误杀（实测事件召回 0.71 -> 0.57）
            haystack = normalize(user_text)
            blob = normalize(intent)
            leaked = next(
                (t for t in EXAMPLE_TOKENS if normalize(t) in blob and normalize(t) not in haystack), None
            )
            if leaked:
                warnings.append(f"open_loops[{index}] 照抄了提示词例子里的「{leaked}」，原文没有，已丢弃")
                continue
        if grounding and grounding_loops and not grounded(intent, user_text):
            warnings.append(f"open_loops[{index}] 意图「{intent}」在这句话里找不到依据，已丢弃")
            continue
        kept_loops.append(loop)

    return kept_facts, kept_loops, warnings
