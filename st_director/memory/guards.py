"""抽取结果的确定性护栏（第二道防线）。

`parse_extraction` 只负责把模型输出解析成结构；这里负责判断**这条东西该不该进记忆库**。
和瞬时状态护栏同一个思路：负面规则放在代码里，不堆在提示词里——实测把这类规则写进
提示词，qwen3:1.7b 会学成「什么都不抽」（召回 0.81 → 0.33）。

三条护栏，都是外部数据集（DuRecDial）暴露出来的：

0. **kind 修复**：谓词是「喜欢 / 最爱吃 / 讨厌 / 佩服」这类偏好词而 kind 写成 `user_fact` 时，
   改回 `user_preference`——内容是对的，只是标错了类型（实测外部集类型准确率 0.73 → 0.82）。
1. **取值要能用**：object 是问句残片（「了解下这部电影是什么类型的啊？」）、
   指代（「这首歌」）或泛指类别词（「明星」）时，写不出区分性内容，丢弃。
2. **谓词要短**：超过 6 个字基本是把整句话塞进了谓词（`说一下郭富城的信息`）。
2. **习惯不是待办**：意图里带「喜欢 / 每天 / 每周 / 平时」这类词的是习惯，
   不需要到点主动问（「周末喜欢爬山」）。
3. **日期要有依据**：待办事件带了 `due`，原文里却没有任何时间线索，这个日期就是编的。
3. **可追溯（grounding）**：事实必须在这句话里留下内容痕迹；待办事件的意图必须**基本**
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

from datetime import date, timedelta
import re

# 谓词是「说话这个动作」而不是「用户是什么样的人」
SPEECH_ACT_PREDICATES = {
    "说", "说话", "说话者", "陈述", "表示", "提到", "提及", "询问", "问", "回答", "答",
    "知道", "听说", "认为", "觉得", "声称", "表达", "描述", "评价", "评论", "吐槽",
}

# 一次性互动动作 / 天气 / 记忆确认元问句，绝不是用户的长期档案事实
# （真实库曾把「捏捏你的脸 / 揣大衣兜里 / 下雨 / 养的那只狗」抽成 predicate=动作/天气/是否记得）
TRANSIENT_ACTION_PREDICATES = {"动作", "行为", "互动", "天气", "气温", "气候"}
META_QUESTION_PREDICATES = {"是否记得", "记不记得", "还记得"}

# 待办意图里出现明显疑问词，说明是提问而不是可跟进的计划（如「去哪座寺庙化缘」）
OPEN_LOOP_QUESTION_MARKERS = ("?", "？", "哪座", "哪里", "哪儿", "什么", "怎么", "为何", "为什么", "吗", "嘛")
# 纯戏谑/无具体目标的单动词短语，不应作为定时待办入库并触发主动提醒
RP_GAG_INTENTS = {"逃跑", "跑路", "发呆", "摸鱼", "躺平", "溜了", "溜达"}

# 抽取提示词 few-shot 例子里出现过的具体内容。模型会照抄它们（实测在无关轮次里
# 凭空抽出「周五面试 due=2026-12-12」），所以这些词在原文里没出现时一律不算数。
# tests/test_guards.py 里有一条测试守着它和 INSTRUCTION 保持同步。
EXAMPLE_TOKENS = ("插画师", "手冲咖啡", "周五面试", "加班", "报告", "面试")

FIRST_PERSON = ("我", "咱", "俺", "本人", "自己", "在下")

# 原文里有这些词，说明说的是**习惯**（「周末喜欢爬山」「每天坐地铁上班」），
# 不是「将来要做的一件事」——习惯不需要到点主动问
HABIT_MARKERS = ("喜欢", "习惯", "平时", "每天", "每周", "通常", "一般")
# 有这些词说明是承诺 / 计划，习惯词就不算数（「我每周三要去看牙医」是待办）
COMMITMENT_MARKERS = ("要", "准备", "打算", "计划", "约", "需要", "必须", "得", "要去", "得去")

# 谓词是这些词，说明这条其实是偏好；模型常把它标成 user_fact（实测 4 例）
PREFERENCE_PREDICATES = (
    "喜欢", "最喜欢", "爱", "爱看", "爱吃", "爱喝", "爱玩", "讨厌", "最讨厌", "不喜欢",
    "感兴趣", "不感兴趣", "佩服", "崇拜", "欣赏", "偏好", "钟意", "迷",
)

# 谓词描述的是「某个实体的属性」；没有第一人称时，多半说的是第三方
# （「对啊，沉默而低调」→ 说话方式/沉默而低调）
THIRD_PARTY_ATTRIBUTE_PREDICATES = (
    "说话方式", "言论", "风格", "演技", "唱功", "表现", "成绩", "性格", "长相", "实力",
)

# object 超过这个长度，基本是一整句话而不是一个取值
MAX_OBJECT_CHARS = 16

# object 里出现这些词，说明塞进来的是一句问话或半句话，不是可长期保存的取值
# 实测真实库漏放「用户/睡觉时间/几点钟」，补充无歧义疑问短语（避免单字「谁/哪」误杀片名「哪吒」）
QUESTION_FRAGMENT_MARKERS = (
    "什么", "怎么", "多少", "如何", "几点", "多久", "几岁", "哪里", "哪儿",
    "为什么", "为何", "何时", "是否", "有没有", "能不能", "会不会",
    "吗", "嘛", "呢", "啊", "吧", "?", "？",
)

# 谓词以疑问前缀开头（「是否记得」「是否下雨」「能不能…」）：当原句是提问时，
# 本质是把用户的问话写进了事实（如「你还记得我养的那只狗吗？」→ 是否记得）；
# 若原句是陈述句（「我其实不讨厌香菜」→ 是否讨厌），则是小模型借用布尔谓词表达陈述，不误杀。
INTERROGATIVE_PREDICATE_PREFIXES = ("是否", "有没有", "能不能", "会不会", "是不是")
_QUESTION_USER_RE = re.compile(
    r"(?:[?？]|[吗嘛](?:$|[\s，。！？!?.a-zA-Z])|是否|能不能|有没有|会不会|是不是)"
)

# 近期事件（episodes）问句护栏：
# 1. 第二人称问句（「你今天出去玩了嘛」「你给阿白吃东西了嘛」）且不含第一人称时，
#    小模型常把问角色的话错记成「用户今天出去玩了」；
# 2. 纯提问言语行为（「用户今天问天气」）属于元动作噪声，不是有价值的近期事件。
_SECOND_PERSON_RE = re.compile(r"(?:你|你们|你俩|您)")
_EPISODE_QUESTION_RE = re.compile(
    r"(?:[?？]|[吗嘛呢么](?:$|[\s，。！？!?.a-zA-Z])|"
    r"有没有|是不是|能不能|会不会|去哪|干嘛|干什么|怎么没|为什么|几点|多少|怎么样)"
)
_EPISODE_USER_SUBJECT_RE = re.compile(r"^(?:用户|对方)")
_EPISODE_QUESTION_SPEECH_ACT_RE = re.compile(
    r"^(?:用户|对方)(?:今天|今日|刚才|刚刚|现在|最近|这会儿)?(?:问|询问|提问|打听|反问)"
)
# 纯查时间 / 日期 / 天气等工具型短问句，不应作为长期近期事件入库（真实库曾连续两天写入「用户现在是几点钟」）
_EPISODE_UTILITY_RE = re.compile(
    r"^(?:用户|对方)?(?:今天|今日|刚才|刚刚|现在|此刻|目前)?(?:是|在问|问|想看|想知道)?(?:现在)?(?:是)?"
    r"(?:几点|几点钟|几号|星期几|周几|礼拜几|什么时间|具体时间|什么日期|天气怎么样|天气如何|下雨了吗)"
)
_USER_UTILITY_QUERY_RE = re.compile(
    r"^(?:请问|告诉我|我想知道|想知道|帮我看看)?(?:现在|今天|此刻)?(?:是)?"
    r"(?:几点|几点钟|具体时间|具体的时间|几号|星期几|周几|礼拜几|什么时间|什么日期)[呀啊吗嘛呢？?。！!\s]*$"
)

# 陈述以「用户问 / 用户询问…」开头，属于把提问言语行为写进了事实
QUESTION_STATEMENT_PREFIXES = ("用户问", "用户询问", "用户提问", "用户反问")

# 系统提示词里带了「今天是 YYYY-MM-DD」，小模型偶发照抄成「用户/时间/2026-12-08」
PROMPT_DATE_PREDICATES = {"时间", "日期", "今天", "当前日期", "当前时间"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# object 是指代词或泛指的类别词：写不出区分性内容，也没法长期保存
# （「对这首歌不感兴趣」→ 讨厌/这首歌；「他可是我最喜欢的明星」→ 喜欢/明星）
DEICTIC_OBJECT_PREFIXES = ("这首", "这个", "那首", "那个", "这家", "那家", "他", "她", "它")
GENERIC_OBJECTS = {
    "明星", "歌", "歌曲", "音乐", "电影", "剧", "电视剧", "菜", "店", "餐厅", "节目",
    "演员", "歌手", "导演", "书", "游戏", "东西", "这个", "那个", "味道",
}

# 谓词超过这个长度，基本就是把整句话塞进了谓词
# （实测：`说一下郭富城的信息`、`对这首歌不感兴趣`、`养了一只猫` 这种）
MAX_PREDICATE_CHARS = 6

# 原文里出现这些词，才说明用户真的说了**具体**时间；否则 open_loop 里的 due 是编的。
# 「以后 / 最近 / 改天」这种模糊说法不算——实测模型会把「我以后看谢霆锋的电影」
# 配上 due=今天，这种日期不能用（会变成到点主动问一件根本没定时间的事）。
SPECIFIC_DATE_MARKERS = (
    "今天", "明天", "后天", "大后天", "今晚", "今早", "昨天", "前天",
    "这周", "本周", "下周", "上周", "这周末", "周末", "月底", "月初", "年底",
    "下个月", "这个月", "上个月", "今年", "明年",
    "周一", "周二", "周三", "周四", "周五", "周六", "周日", "周天",
    "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日", "星期天",
)


def has_specific_date_marker(text: str) -> bool:
    """这句话里有没有具体时间线索。数字 + 月/日/号/周 也算（「12 号」「3 月」）。"""
    compact = str(text or "")
    if any(marker in compact for marker in SPECIFIC_DATE_MARKERS):
        return True
    return bool(re.search(r"\d+\s*(月|日|号|周|星期)", compact))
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


def object_is_unusable(obj: str) -> str | None:
    """object 是不是「没法当长期事实的取值」。返回原因；可用返回 None。"""
    value = normalize(obj)
    if not value:
        return "取值为空"
    if any(marker in str(obj or "") for marker in QUESTION_FRAGMENT_MARKERS):
        return "取值是一句问话或半句话"
    if value in GENERIC_OBJECTS:
        return "取值是泛指的类别词，写不出区分性内容"
    for prefix in DEICTIC_OBJECT_PREFIXES:
        if value.startswith(normalize(prefix)):
            return f"取值是指代（{prefix}…），这一轮里点不出名字"
    return None


def _leaks_example(fact: dict, user_text: str) -> str | None:
    """这条事实是不是把提示词例子里的内容搬过来了。返回命中的例子词。"""
    haystack = normalize(user_text)
    blob = normalize(f"{fact.get('predicate')}{fact.get('object')}{fact.get('statement')}")
    for token in EXAMPLE_TOKENS:
        if normalize(token) in blob and normalize(token) not in haystack:
            return token
    return None


def repair_relative_due(
    intent: str,
    user_text: str,
    due: str | None,
    reference_date: date | None,
) -> tuple[str | None, str | None]:
    """纠正小模型把「明天/后天/大后天」错填成当天的 due 偏差。

    返回 `(修正后的 due, 命中的相对词或 None)`；仅当 `due` 恰好等于 `reference_date`
    且原文/意图明确不含「今天/今晚/今早」而含相对日期词时才修正，避免误伤多事件句子。
    """
    if not due or reference_date is None or due != reference_date.isoformat():
        return due, None
    blob = f"{intent} {user_text}"
    if any(tok in blob for tok in ("今天", "今晚", "今早")):
        return due, None
    if "大后天" in blob and "明天" not in blob and "后天" not in blob.replace("大后天", ""):
        return (reference_date + timedelta(days=3)).isoformat(), "大后天"
    if "后天" in blob and "大后天" not in blob and "明天" not in blob:
        return (reference_date + timedelta(days=2)).isoformat(), "后天"
    if any(tok in blob for tok in ("明天", "明早", "明晚")) and "后天" not in blob:
        return (reference_date + timedelta(days=1)).isoformat(), "明天"
    return due, None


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
    predicate_guard: bool = True,
    due_guard: bool = True,
    object_guard: bool = True,
    habit_guard: bool = True,
    kind_repair: bool = True,
    reference_date: date | None = None,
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
        statement = str(fact.get("statement") or "")

        if speech_act and normalize(predicate) in {normalize(p) for p in SPEECH_ACT_PREDICATES}:
            warnings.append(f"facts[{index}] 谓词是言语行为（{predicate}），不是用户事实，已丢弃")
            continue

        if (
            speech_act
            and kind in ("user_fact", "user_preference")
            and normalize(statement).startswith(QUESTION_STATEMENT_PREFIXES)
        ):
            warnings.append(f"facts[{index}] 陈述是提问言语行为（{statement}），不是用户事实，已丢弃")
            continue

        if (
            predicate_guard
            and kind in ("user_fact", "user_preference")
            and normalize(predicate) in TRANSIENT_ACTION_PREDICATES
        ):
            warnings.append(f"facts[{index}] 谓词「{predicate}」是瞬时互动动作或天气，不是长期事实，已丢弃")
            continue

        if (
            predicate_guard
            and kind in ("user_fact", "user_preference")
            and normalize(predicate) in META_QUESTION_PREDICATES
        ):
            warnings.append(f"facts[{index}] 谓词「{predicate}」是记忆确认问句，不是用户事实，已丢弃")
            continue

        if (
            predicate_guard
            and kind in ("user_fact", "user_preference")
            and normalize(predicate).startswith(INTERROGATIVE_PREDICATE_PREFIXES)
            and _QUESTION_USER_RE.search(str(user_text or ""))
        ):
            warnings.append(f"facts[{index}] 原句是提问且谓词「{predicate}」为疑问形式，不是用户事实，已丢弃")
            continue

        # 只管用户事实：戏内设定（in_fiction / world_fact）本来就允许指代和泛指
        if object_guard and kind in ("user_fact", "user_preference"):
            reason = object_is_unusable(obj)
            if reason:
                warnings.append(f"facts[{index}] {reason}，已丢弃：{obj}")
                continue
            if len(normalize(obj)) > MAX_OBJECT_CHARS:
                warnings.append(f"facts[{index}] 取值「{obj[:20]}…」是一整句话而不是取值，已丢弃")
                continue

        if predicate_guard and len(normalize(predicate)) > MAX_PREDICATE_CHARS:
            warnings.append(
                f"facts[{index}] 谓词「{predicate}」太长（>{MAX_PREDICATE_CHARS} 字），"
                "像是把整句话塞进了谓词，已丢弃"
            )
            continue

        if example_leak:
            leaked = _leaks_example(fact, user_text)
            if leaked:
                warnings.append(f"facts[{index}] 照抄了提示词例子里的「{leaked}」，原文没有，已丢弃")
                continue
            if (
                kind in ("user_fact", "user_preference")
                and normalize(predicate) in PROMPT_DATE_PREDICATES
                and _ISO_DATE_RE.fullmatch(obj.strip())
                and normalize(obj) not in normalize(user_text)
            ):
                warnings.append(
                    f"facts[{index}] 照抄了系统提示词里的当前日期（{predicate}/{obj}），原文没有，已丢弃"
                )
                continue

        if grounding and grounding_facts and not has_trace(fact, user_text):
            warnings.append(f"facts[{index}] 在这句话里找不到任何内容痕迹，已丢弃：{obj}")
            continue

        # 确定性修复：内容是偏好、kind 却写成 user_fact（实测 4 例，类型准确率 0.73 -> 0.82）
        if kind_repair and kind == "user_fact" and normalize(predicate) in {
            normalize(p) for p in PREFERENCE_PREDICATES
        }:
            warnings.append(f"facts[{index}] 谓词「{predicate}」是偏好，kind 从 user_fact 改成 user_preference")
            fact = {**fact, "kind": "user_preference"}
            kind = "user_preference"

        if subject and kind in ("user_fact", "user_preference"):
            if not has_first_person and normalize(predicate) in {
                normalize(p) for p in THIRD_PARTY_ATTRIBUTE_PREDICATES
            }:
                warnings.append(
                    f"facts[{index}] 谓词「{predicate}」描述的是实体属性，且没有第一人称，疑似第三方信息，已丢弃"
                )
                continue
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
        if habit_guard:
            text = str(user_text or "")
            if any(marker in intent for marker in OPEN_LOOP_QUESTION_MARKERS):
                warnings.append(f"open_loops[{index}] 意图含疑问词，不是待办计划，已丢弃：{intent}")
                continue
            if normalize(intent) in RP_GAG_INTENTS:
                warnings.append(f"open_loops[{index}] 意图是戏谑/泛动词短语，不是真实待办，已丢弃：{intent}")
                continue
            habitual = any(marker in text or marker in intent for marker in HABIT_MARKERS)
            committed = any(marker in text for marker in COMMITMENT_MARKERS)
            if habitual and not committed:
                warnings.append(f"open_loops[{index}] 原文说的是习惯而不是待办，已丢弃：{intent}")
                continue

        if due_guard and loop.get("due") and not has_specific_date_marker(user_text):
            # 日期是编的，但「以后要做这件事」本身可能成立——所以只把日期置空，不丢整条。
            # 置空之后主动行为不会为它触发（没有 due 就不定时）。
            warnings.append(
                f"open_loops[{index}] 原文没有具体时间线索，due={loop['due']} 是编的，已置空：{intent}"
            )
            loop = {**loop, "due": None}
        elif due_guard and loop.get("due") and reference_date is not None:
            fixed_due, rel_word = repair_relative_due(intent, user_text, loop.get("due"), reference_date)
            if rel_word and fixed_due != loop.get("due"):
                warnings.append(
                    f"open_loops[{index}] 含相对词「{rel_word}」，due 从 {loop['due']} 修正为 {fixed_due}：{intent}"
                )
                loop = {**loop, "due": fixed_due}
        kept_loops.append(loop)

    return kept_facts, kept_loops, warnings


def apply_episode_guards(
    episodes: list[dict],
    user_text: str,
    *,
    second_person_question: bool = True,
    speech_act_question: bool = True,
    utility_query: bool = True,
) -> tuple[list[dict], list[str]]:
    """对抽出的近期事件（episodes）做确定性护栏过滤。

    拦截三类在真实对话库中高频出现的噪声：
    1. 第二人称问句错归因：用户问角色「你今天出去玩了嘛」（不含第一人称），
       小模型错写成「用户今天出去玩了」并注入回下一轮把角色带偏。
    2. 纯提问言语行为：「用户今天问天气」这类只记录“问过话”的噪声条目。
    3. 工具型短问句：「现在几点钟」「今天星期几」等纯查时间/日期的问答，不是有价值的近期事件。
    """
    warnings: list[str] = []
    kept: list[dict] = []
    text = str(user_text or "").strip()
    has_first_person = any(marker in text for marker in FIRST_PERSON)
    is_second_person_q = (
        bool(text)
        and not has_first_person
        and bool(_SECOND_PERSON_RE.search(text))
        and bool(_EPISODE_QUESTION_RE.search(text))
    )
    is_utility_user_q = bool(text) and len(text) <= 18 and bool(_USER_UTILITY_QUERY_RE.match(text))

    for index, ep in enumerate(episodes or []):
        summary = str(ep.get("summary") or "").strip()
        if not summary:
            continue
        if utility_query and (is_utility_user_q or _EPISODE_UTILITY_RE.match(summary)):
            warnings.append(f"episodes[{index}] 是纯工具型时间/日期问句（{summary}），不是近期事件，已丢弃")
            continue
        if speech_act_question and _EPISODE_QUESTION_SPEECH_ACT_RE.match(summary):
            warnings.append(f"episodes[{index}] 是纯提问言语行为（{summary}），不是近期事件，已丢弃")
            continue
        if second_person_question and is_second_person_q and _EPISODE_USER_SUBJECT_RE.match(summary):
            warnings.append(
                f"episodes[{index}] 原句是向角色发问的第二人称问句，不应归因为用户事件（{summary}），已丢弃"
            )
            continue
        kept.append(ep)

    return kept, warnings
