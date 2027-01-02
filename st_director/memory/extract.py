"""抽取：提示词 + 调 LLM + 容错解析。

抽取的输入是「这一轮的用户消息 + 助手回复」，不是整段历史——历史里的内容之前已经抽过了，
重复送进去只会浪费 token，而且小模型的上下文放不下。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from ..config import Config
from ..upstream import open_structured_upstream, open_upstream, resolve_model
from .guards import apply_episode_guards, apply_guards
from .store import ALLOWED_KINDS, normalize

PROMPT_VERSION = "v2+guard"

# OpenAI / Ollama / vLLM 通用严格 JSON Schema（采样层语法约束，100% 强制合法字段名与 kind 枚举）
EXTRACTION_JSON_SCHEMA: dict = {
    "name": "memory_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["facts", "episodes", "open_loops"],
        "properties": {
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "subject", "predicate", "object", "statement", "confidence"],
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": list(ALLOWED_KINDS),
                        },
                        "subject": {"type": "string"},
                        "predicate": {"type": "string"},
                        "object": {"type": "string"},
                        "statement": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                },
            },
            "episodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["summary", "actors", "valence"],
                    "properties": {
                        "summary": {"type": "string"},
                        "actors": {"type": "array", "items": {"type": "string"}},
                        "valence": {"type": "number"},
                    },
                },
            },
            "open_loops": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["subject", "intent", "due"],
                    "properties": {
                        "subject": {"type": "string"},
                        "intent": {"type": "string"},
                        "due": {"type": ["string", "null"]},
                    },
                },
            },
        },
    },
}

INSTRUCTION = """你是记忆抽取器。从下面这一轮对话中，抽取**明确说出来**的新增事实。不要推测。

只输出 JSON，不要任何解释。格式：
{"facts":[{"kind":"user_fact","subject":"用户","predicate":"职业","object":"插画师","statement":"用户是插画师","confidence":0.9}],"episodes":[{"summary":"用户说今天面试很顺利","actors":["用户"],"valence":0.6}],"open_loops":[{"subject":"用户","intent":"周五面试","due":"2026-12-12"}]}

kind 只能是这五个之一：
- user_fact：用户真实世界的事实（职业、年龄、所在城市、家人、计划、做过的事）
- user_preference：用户的偏好、习惯、讨厌的东西
- promise：答应要做的事
- in_fiction：角色扮演剧情里的设定或事件（不是用户真实世界）
- world_fact：故事世界里的客观设定

怎么选 kind：职业 / 年龄 / 城市 / 家人 / 做过的事 → user_fact；喜欢 / 讨厌 / 习惯 → user_preference；
「我们设定…」「我是骑士」「你叫…」这类剧情设定 → in_fiction。

**偏好怎么写**：用户夸或贬某个事物（明星、歌、电影、菜、店都行），一律 user_preference，
谓词写「喜欢」或「讨厌」，object 写被评价的那个事物本身。
「我超级喜欢周迅」→ {"kind":"user_preference","predicate":"喜欢","object":"周迅"}；
「黄晓明的演技真的很棒」→ {"kind":"user_preference","predicate":"喜欢","object":"黄晓明"}。
不要写「说话者」「陈述」「评价」这种谓词——那描述的是「用户说了话」，不是用户的偏好。


valence 是 -1 到 1 的情绪倾向，判断不了就填 0。

例子 1（用户说了将来的事）：
对话：
用户：我今天加班到十点，终于把报告交了，周五还要面试。
助手：辛苦了，早点休息。
输出：
{"facts":[{"kind":"user_fact","subject":"用户","predicate":"今天","object":"加班到十点并交了报告","statement":"用户今天加班到十点，交了报告","confidence":0.9}],"episodes":[{"summary":"用户加班到十点后交了报告","actors":["用户"],"valence":-0.3}],"open_loops":[{"subject":"用户","intent":"周五面试","due":null}]}

例子 2（没有将来的事，open_loops 必须是空数组）：
对话：
用户：我喜欢喝手冲咖啡。
助手：手冲咖啡很香。
输出：
{"facts":[{"kind":"user_preference","subject":"用户","predicate":"喜欢","object":"手冲咖啡","statement":"用户喜欢手冲咖啡","confidence":0.9}],"episodes":[],"open_loops":[]}


规则：
1. 事实只能来自**用户说的话**。助手回复只用来理解上下文，不能当作事实来源；助手自己编的内容不算。
2. 只要用户说了关于自己的事（正在做什么、喜欢什么、去过哪里、有什么计划、和谁在一起），就必须至少抽一条 user_fact 或 user_preference。
3. 用户对助手的**要求或偏好**（例如「用中文回答」「说慢一点」「别用 emoji」）算 user_preference。
4. open_loops 只在用户**明确说了将来要做某事**时才填（「周五面试」「明天看牙医」）。
   用户没提将来的事，就必须是 []。喜欢什么、做什么工作、住在哪，都不是 open_loop。
5. 真的什么都没说才输出 {"facts":[],"episodes":[],"open_loops":[]}。"""

# ---------- 确定性护栏（提示词之外的第二道防线） ----------
# 小模型不会严格遵守「瞬时状态不进 facts」，所以解析完再过一遍规则。
# 判据要保守：宁可漏掉一条边界情况，也不要把长期事实误杀。

# 谓词是时间词或状态词 → 这条事实会过期
TRANSIENT_PREDICATES = {
    "今天", "昨天", "前天", "刚才", "刚刚", "现在", "此刻", "目前", "当下", "最近", "近期",
    "这周", "本周", "上周", "今晚", "今天早上", "这几天", "这阵子", "临时",
    "状态", "心情", "情绪", "身体状态", "精神状态", "当下状态",
}
# 「正在 + 动作」和「在 + 动作」是当下在做的事，不是长期事实
# （实测：`正在播放 / 音乐『伯牙绝弦』`、`在看 / 电影`）
ACTION_PREDICATES = {
    "播放", "正在播放", "在看", "在听", "在玩", "在吃", "在喝", "在睡", "在等", "在忙",
    "正在看", "正在听", "正在玩", "正在吃", "正在喝", "正在睡", "正在等", "正在忙",
}
ACTION_PREDICATE_PREFIXES = ("正在", "播放")

# object 是状态形容词（「比较忙」「很开心」）→ 当下状态，不是长期事实
STATE_OBJECT_MARKERS = ("忙", "累", "困", "饿", "烦", "紧张", "轻松", "闲", "开心", "难过", "委屈", "无聊")

# object 以这些词开头 → 同样是「今天/最近怎么样」
TRANSIENT_OBJECT_PREFIXES = (
    "今天", "昨天", "刚才", "刚刚", "现在", "此刻", "目前", "最近", "近期", "这周", "本周",
    "今晚", "这几天", "这阵子",
)
# 用户对助手的身份猜测（「你是 AI 吗」）不是用户的事实
AI_IDENTITY_MARKERS = (
    "ai", "人工智能", "机器人", "语言模型", "大模型", "聊天机器人", "chatbot", "llm", "gpt", "qwen",
)


def _is_transient(predicate: str, obj: str, kind: str = "user_fact") -> bool:
    """这条事实是不是「当下才成立」的状态。

    「正在 + 动作」和状态形容词只对用户事实（user_fact / user_preference）生效：
    戏内的「我正在调查一起失踪案」是剧情设定，不是用户的瞬时状态。
    """
    if predicate in TRANSIENT_PREDICATES:
        return True
    if any(obj.startswith(prefix) for prefix in TRANSIENT_OBJECT_PREFIXES):
        return True
    if kind not in ("user_fact", "user_preference"):
        return False
    if predicate in ACTION_PREDICATES:
        return True
    if any(predicate.startswith(prefix) for prefix in ACTION_PREDICATE_PREFIXES):
        return True
    # 「最近工作比较忙」→ 工作/比较忙：谓词不是时间词，但取值是状态形容词
    return any(marker in obj for marker in STATE_OBJECT_MARKERS) and len(obj) <= 6


def _is_ai_identity(subject: str, predicate: str, obj: str) -> bool:
    if subject != "用户":
        return False
    blob = f"{predicate}{obj}".lower()
    return any(marker in blob for marker in AI_IDENTITY_MARKERS)


# 消费类动作映射：命中具体对象（「在看柯南」「正在听周杰伦」）时可先记为候选兴趣，
# 重复提及达到阈值后再晋升为长期 user_preference；纯身体/情绪状态（「好困」「很累」）绝不进入候选。
_ACTION_TO_VERB = {
    "在看": "看", "正在看": "看",
    "在听": "听", "正在听": "听", "播放": "听", "正在播放": "听",
    "在玩": "玩", "正在玩": "玩",
    "在读": "读", "正在读": "读",
}
_CONSUMPTION_RE = re.compile(
    r"^(?:今天|昨天|刚才|刚刚|现在|最近|近期|这周|本周|今晚|这几天|这阵子)?(?:又|还|一直)?(?:正在|在)?(看|听|玩|读|追|画)(?:了|着|过|完)?(.+)$"
)
_GENERIC_INTEREST_TARGETS = {
    "电影", "剧", "电视剧", "动漫", "动画", "歌", "歌曲", "音乐", "书", "小说", "游戏",
    "视频", "东西", "节目", "漫画", "新闻", "帖子", "手机", "电视",
}
_DEICTIC_INTEREST_PREFIXES = ("这个", "那个", "这首", "那首", "这部", "那部", "一本", "一部", "一首", "一个")


def detect_interest_candidate(fact: dict) -> dict | None:
    """从被降级为瞬时状态的事实里识别「具象兴趣候选」（如「今天在看柯南」）。"""
    if fact.get("subject") != "用户":
        return None
    if fact.get("kind") not in ("user_fact", "user_preference"):
        return None
    predicate = normalize(fact.get("predicate"))
    obj = normalize(fact.get("object"))
    verb = ""
    target = ""
    if predicate in _ACTION_TO_VERB:
        verb = _ACTION_TO_VERB[predicate]
        target = obj
    elif predicate in TRANSIENT_PREDICATES or any(obj.startswith(p) for p in TRANSIENT_OBJECT_PREFIXES):
        match = _CONSUMPTION_RE.match(obj)
        if match:
            verb = match.group(1)
            target = match.group(2)
    if not (verb and target):
        return None
    target = target.strip("《》「」『』“”\"'()（） 。，！!？?")
    # 剥离「音乐『伯牙绝弦』」这类泛指类别前缀
    for prefix in ("音乐", "歌曲", "电影", "动漫", "动画", "小说", "游戏", "漫画"):
        if target.startswith(prefix) and len(target) > len(prefix) + 1:
            target = target[len(prefix) :].strip("《》「」『』“”\"' ")
    if not (2 <= len(target) <= 16):
        return None
    if target in _GENERIC_INTEREST_TARGETS:
        return None
    if any(target.startswith(p) for p in _DEICTIC_INTEREST_PREFIXES):
        return None
    if any(marker in target for marker in STATE_OBJECT_MARKERS):
        return None
    return {
        "subject": "用户",
        "predicate": f"常{verb}",
        "object": target,
        "statement": f"用户常{verb}{target}",
    }


MAX_FIELD_CHARS = 200
MAX_SUMMARY_CHARS = 300
# 上下文只有 2048 token 的话，摘录必须截短，否则连指令都放不下
MAX_EXCERPT_CHARS = 600


class LLMError(Exception):
    """调上游失败，或上游返回了空正文。"""


class ParseError(Exception):
    """上游输出里找不到合法的 JSON。"""


@dataclass
class TurnResult:
    turn_id: str
    status: str  # extracted | dry_run | llm_error | parse_error
    facts: list[dict] = field(default_factory=list)
    episodes: list[dict] = field(default_factory=list)
    open_loops: list[dict] = field(default_factory=list)
    open_loops_added: int = 0
    open_loops_closed: int = 0
    added: int = 0
    duplicates: int = 0
    conflicts: int = 0
    episodes_added: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    raw_output: str | None = None
    record: dict | None = None  # 原始轨迹记录，worker 重试时要用
    relationship: dict | None = None  # 这一轮之后的关系状态（更新过才有）


def clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def content_to_text(content) -> str:
    """ST 有时把 content 发成数组（多模态），这里只取文字部分。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def turn_texts(record: dict) -> tuple[str, str]:
    """从一条轨迹记录里取出（最后一条用户消息, 助手回复）。"""
    messages = (record.get("request") or {}).get("messages") or []
    user_text = ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            user_text = content_to_text(message.get("content"))
            break
    assistant_text = content_to_text((record.get("response") or {}).get("content"))
    return user_text.strip(), assistant_text.strip()


def build_messages(
    user_text: str,
    assistant_text: str,
    today: str | None = None,
    *,
    include_assistant: bool = True,
) -> list[dict]:
    excerpt = f"用户：{clip(user_text, MAX_EXCERPT_CHARS)}"
    if include_assistant:
        # 不给助手回复的话，抽取器物理上不可能把助手编造的内容当成用户事实——
        # 长程评估里「幻觉被写进记忆再被注入」的自强化循环就是从这里来的。
        excerpt += f"\n助手：{clip(assistant_text, MAX_EXCERPT_CHARS)}"
    today = today or date.today().isoformat()
    return [
        {"role": "system", "content": f"{INSTRUCTION}\n\n今天是 {today}。"},
        {"role": "user", "content": excerpt},
    ]


# ---------- 调 LLM ----------


def call_llm(
    config: Config,
    messages: list[dict],
    *,
    model: str,
    max_tokens: int = 400,
    temperature: float = 0.0,
    json_mode: bool | None = None,
    json_schema: dict | None = None,
) -> str:
    """调一次上游。

    temperature 默认 0：线上抽取要可复现。RL 采轨迹时要**多样性**（SEED 每个任务采 K 条），
    所以这里留成可选参数——采集器用 0.7 采样，线上仍然是 0。
    """
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    effort = getattr(config, "memory_reasoning_effort", "none")
    use_json = config.memory_json_mode if json_mode is None else bool(json_mode)
    use_schema = json_schema if (use_json and getattr(config, "memory_json_schema", True)) else None
    disable_thinking = bool(getattr(config, "memory_disable_thinking", False))

    resp, status = open_structured_upstream(
        config,
        body,
        reasoning_effort=effort,
        json_mode=use_json,
        json_schema=use_schema,
        disable_thinking=disable_thinking,
        opener=open_upstream,
    )

    try:
        raw = resp.read()
    finally:
        try:
            resp.close()
        except Exception:
            pass

    if status >= 400:
        raise LLMError(f"上游 {status}: {raw.decode('utf-8', 'replace')[:300]}")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise LLMError(f"上游返回的不是 JSON: {err}") from err

    choices = obj.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = message.get("content") or ""
    if not content.strip():
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        raise LLMError(
            f"上游返回空正文（思考 {len(reasoning)} 字符，max_tokens 可能被思考吃光）"
        )
    return content


def make_llm(config: Config):
    """默认的抽取器：复用 .env 里的上游，模型可用 MEMORY_MODEL 单独指定。"""
    requested = config.memory_model or (config.model_ids[0] if config.model_ids else None)
    model = resolve_model(config, requested)
    schema = EXTRACTION_JSON_SCHEMA if getattr(config, "memory_json_schema", True) else None

    def call(messages: list[dict]) -> str:
        return call_llm(config, messages, model=model, json_schema=schema)

    return call


# ---------- 解析 ----------


def _extract_json_object(text: str):
    """容错：模型常把 JSON 包在 ```json 里，或者前后带一句废话。"""
    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[1] if "\n" in candidate else candidate[3:]
        if candidate.rstrip().endswith("```"):
            candidate = candidate.rstrip()[:-3]
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None


def _clamp(value, low: float, high: float, default: float, warnings: list, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        warnings.append(f"{label} 不是数字，用 {default}")
        return default
    return min(high, max(low, number))


def parse_extraction(text: str) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    """把模型输出解析成 (facts, episodes, open_loops, warnings)。解析不出 JSON 抛 ParseError。"""
    payload = _extract_json_object(text)
    if not isinstance(payload, dict):
        raise ParseError(f"输出里没有合法 JSON：{clip(text, 200)}")

    warnings: list[str] = []
    facts: list[dict] = []
    downgraded: list[dict] = []
    for index, raw in enumerate(payload.get("facts") or []):
        if not isinstance(raw, dict):
            warnings.append(f"facts[{index}] 不是对象")
            continue
        kind = str(raw.get("kind") or "").strip()
        if kind not in ALLOWED_KINDS:
            warnings.append(f"facts[{index}] kind 非法：{kind!r}")
            continue
        subject = normalize(raw.get("subject"))
        predicate = normalize(raw.get("predicate"))
        obj = normalize(raw.get("object"))
        if not (subject and predicate and obj):
            warnings.append(f"facts[{index}] 缺 subject / predicate / object")
            continue
        fact = {
            "kind": kind,
            "subject": clip(subject, MAX_FIELD_CHARS),
            "predicate": clip(predicate, MAX_FIELD_CHARS),
            "object": clip(obj, MAX_FIELD_CHARS),
            "statement": clip(
                normalize(raw.get("statement")) or f"{subject}{predicate}{obj}",
                MAX_SUMMARY_CHARS,
            ),
            "confidence": _clamp(raw.get("confidence"), 0.0, 1.0, 0.5, warnings, f"facts[{index}].confidence"),
        }
        if _is_ai_identity(fact["subject"], fact["predicate"], fact["object"]):
            warnings.append(f"facts[{index}] 是对助手的身份猜测，不是用户事实，已丢弃：{fact['statement']}")
            continue
        if _is_transient(fact["predicate"], fact["object"], fact["kind"]):
            warnings.append(f"facts[{index}] 是瞬时状态，降级为 episode：{fact['statement']}")
            ep = {"summary": fact["statement"], "actors": [fact["subject"]], "valence": 0.0}
            candidate = detect_interest_candidate(fact)
            if candidate is not None:
                ep["_candidate"] = candidate
            downgraded.append(ep)
            continue
        facts.append(fact)

    episodes: list[dict] = []
    for index, raw in enumerate(payload.get("episodes") or []):
        if not isinstance(raw, dict):
            warnings.append(f"episodes[{index}] 不是对象")
            continue
        summary = normalize(raw.get("summary"))
        if not summary:
            warnings.append(f"episodes[{index}] 没有 summary")
            continue
        actors = [normalize(a) for a in (raw.get("actors") or []) if normalize(a)]
        episodes.append(
            {
                "summary": clip(summary, MAX_SUMMARY_CHARS),
                "actors": [clip(a, MAX_FIELD_CHARS) for a in actors[:8]],
                "valence": _clamp(raw.get("valence"), -1.0, 1.0, 0.0, warnings, f"episodes[{index}].valence"),
            }
        )

    seen = {ep["summary"] for ep in episodes}
    for ep in downgraded:
        if ep["summary"] not in seen:
            episodes.append(ep)
            seen.add(ep["summary"])

    loops: list[dict] = []
    for index, raw in enumerate(payload.get("open_loops") or []):
        if not isinstance(raw, dict):
            warnings.append(f"open_loops[{index}] 不是对象")
            continue
        subject = normalize(raw.get("subject"))
        intent = normalize(raw.get("intent"))
        if not (subject and intent):
            warnings.append(f"open_loops[{index}] 缺 subject / intent")
            continue
        due = raw.get("due")
        due = str(due).strip() if isinstance(due, str) and str(due).strip() else None
        if due and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", due):
            warnings.append(f"open_loops[{index}] due 格式不对（{due!r}），按 null 处理")
            due = None
        loops.append(
            {
                "subject": clip(subject, MAX_FIELD_CHARS),
                "intent": clip(intent, MAX_SUMMARY_CHARS),
                "due": due,
            }
        )

    return facts, episodes, loops, warnings


# ---------- 待办（open_loops）自动闭合 ----------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\n；;])")
_CLAUSE_SPLIT_RE = re.compile(r"[，,、]+")
_LOOP_TIME_RE = re.compile(
    r"(?:\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[日号]?|\d{1,2}月\d{1,2}[日号]?"
    r"|今天|明天|后天|大后天|本周|这周|下周[一二三四五六日天]?|下个月|月底|年底"
    r"|周[一二三四五六日天]|星期[一二三四五六日天]|礼拜[一二三四五六日天]"
    r"|早上|上午|中午|下午|晚上|今晚|明早|明晚|最近|近期|抽空|有空)"
)
_LOOP_FILLER_PREFIX_RE = re.compile(
    r"^(?:的|要去|准备去|打算去|计划去|想要去|需要去|准备|打算|计划|需要|想要"
    r"|去|要|想|跟|和|找|给|把|帮|做个|做一次|进行|参加|提交|完成|处理|约|安排|考)+"
)
_GENERIC_TOPIC_TERMS = frozenset({
    "事情", "东西", "一下", "那个", "这个", "计划", "安排", "工作", "时间",
    "问题", "地方", "时候", "结果", "准备", "打算", "自己", "大家", "对方",
    "妈妈", "爸爸", "父母", "家人", "朋友", "同事", "老板", "老师", "对象",
    "男友", "女友", "老公", "老婆", "孩子", "室友", "客户",
})
_QUESTION_CLAUSE_RE = re.compile(
    r"(?:[?？]$|[吗嘛呢]$|过了吗|完了吗|结束了吗|取消了吗|能不能|会不会|有没有|是不是|是否|怎么才能|你觉得|觉得我能)"
)
_HYPOTHETICAL_PREFIX_RE = re.compile(r"(?:如果|要是|假如|万一)")
_FUTURE_WISH_RE = re.compile(
    r"(?:打算|准备|将要|计划|想要|希望|要是|如果|假如|万一|怕|担心|争取|尽量|就好了|的话|该多好|明天去|后天去|下周去)"
)
_DONE_NEGATION_RE = re.compile(
    r"(?:还没|尚未|没来得及|没有完成|没做完|没写完|没交|没办完|没搞定|没考完|没面完|没看完|没结束|没通过|未完成|未通过|不能|不行|别)"
)
_DROPPED_NEGATION_RE = re.compile(
    r"(?:没取消|没有取消|不会取消|别取消|没放弃|没有放弃|不会放弃|别放弃|没推掉|没黄)"
)
_DROPPED_MARKERS = (
    "取消了", "被取消", "临时取消", "已取消", "不去了", "不办了", "不考了", "不面了",
    "不做了", "不交了", "放弃了", "黄了", "泡汤了", "推掉了", "没去成",
    "鸽了", "作废了", "告吹了", "算了不去", "不打算去",
    "cancelled", "canceled", "dropped",
)
_DONE_MARKERS = (
    "办完了", "办好了", "办妥了", "已办完", "搞定了", "已搞定", "做完了", "已做完",
    "写完了", "已写完", "交完了", "交上去了", "已经交了", "终于交了", "结束了", "已结束",
    "考完了", "考过了", "面完了", "面试完了", "面过了", "看完了", "体检完了", "通过了",
    "顺利通过", "顺利结束", "顺利完成", "顺利过了", "终于过了", "已经过了",
    "完成了", "已经完成", "已完成", "并完成", "做成了", "拿到了", "成功了", "去过了",
    "告一段落", "尘埃落定", "解决了", "处理完了", "买到了", "买好了",
    "订好了", "约好了", "出差回来", "旅游回来", "旅行回来", "面试回来",
    "体检回来", "复查回来", "finished", "completed", "passed",
)
_DONE_REGEX = re.compile(
    r"(?:(?:面试|考试|科目[一二三四]|答辩|审核|审批|复试|初试|笔试|驾照|四六级|雅思|托福).{0,4}过了"
    r"|刚从.{1,10}回来)"
)


def _extract_loop_core(intent: str) -> str:
    cleaned = re.sub(r"[，,。！？!?、：:；;\"'“”‘’()（）《》「」]", "", str(intent or "")).strip()
    cleaned = _LOOP_TIME_RE.sub("", cleaned).strip()
    cleaned = _LOOP_FILLER_PREFIX_RE.sub("", cleaned).strip()
    return cleaned


def _topic_matches(sentence: str, core: str) -> bool:
    if not core or len(core) < 2 or core in _GENERIC_TOPIC_TERMS:
        return False
    sent_norm = sentence.lower()
    core_norm = core.lower()
    if core_norm in sent_norm:
        return True
    compact_core = re.sub(r"\s+", "", core_norm)
    compact_sent = re.sub(r"\s+", "", sent_norm)
    if len(compact_core) >= 4:
        bigrams = {compact_core[i : i + 2] for i in range(len(compact_core) - 1)}
        if bigrams:
            hits = sum(1 for bg in bigrams if bg in compact_sent)
            if hits / len(bigrams) >= 0.45:
                return True
        suffix = compact_core[-2:]
        if (
            len(suffix) == 2
            and suffix not in _GENERIC_TOPIC_TERMS
            and all("\u4e00" <= ch <= "\u9fff" for ch in suffix)
            and suffix in compact_sent
        ):
            return True
    elif len(compact_core) == 3:
        suffix = compact_core[-2:]
        if (
            suffix not in _GENERIC_TOPIC_TERMS
            and all("\u4e00" <= ch <= "\u9fff" for ch in suffix)
            and suffix in compact_sent
        ):
            return True
    return False


def _sentence_closure_signal(sentence: str) -> tuple[str, str] | None:
    """检查单句内是否存在明确的完成（done）或取消（dropped）信号。

    保守优先：问句、假设/愿望、将来计划、明确否定一律不触发闭合，避免误关活跃待办。
    """
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    if not clauses:
        return None
    if any(_HYPOTHETICAL_PREFIX_RE.search(c) for c in clauses):
        return None

    done_hit: str | None = None
    for clause in clauses:
        if _QUESTION_CLAUSE_RE.search(clause):
            continue
        if _FUTURE_WISH_RE.search(clause):
            continue
        clause_lower = clause.lower()
        if not _DROPPED_NEGATION_RE.search(clause):
            for marker in _DROPPED_MARKERS:
                if marker in clause_lower:
                    return ("dropped", marker)
        if not _DONE_NEGATION_RE.search(clause) and done_hit is None:
            for marker in _DONE_MARKERS:
                if marker in clause_lower:
                    done_hit = marker
                    break
            if done_hit is None:
                m = _DONE_REGEX.search(clause)
                if m:
                    done_hit = m.group(0)
    if done_hit is not None:
        return ("done", done_hit)
    return None


def is_completed_text(text: str | None) -> bool:
    """判断一段事件摘要或发言是否明确表达了某事已完成/已取消。"""
    raw = str(text or "").strip()
    if not raw:
        return False
    for sentence in _SENTENCE_SPLIT_RE.split(raw):
        s = sentence.strip()
        if s and _sentence_closure_signal(s) is not None:
            return True
    return False


def detect_closed_loops(user_text: str, open_loops: list[dict]) -> list[tuple[int, str, str]]:
    """确定性检测本轮用户消息是否明确完成了某些未闭合待办。

    返回 [(loop_id, status, reason), ...]，其中 status 为 "done" 或 "dropped"。
    """
    text = str(user_text or "").strip()
    if not text or not open_loops:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        return []

    matched_ids: set[int] = set()
    closures: list[tuple[int, str, str]] = []
    for sentence in sentences:
        signal = _sentence_closure_signal(sentence)
        if signal is None:
            continue
        status, marker = signal
        for loop in open_loops:
            loop_id = loop.get("id")
            if loop_id is None:
                continue
            loop_id_int = int(loop_id)
            if loop_id_int in matched_ids:
                continue
            intent = str(loop.get("intent") or "").strip()
            core = _extract_loop_core(intent)
            if _topic_matches(sentence, core):
                matched_ids.add(loop_id_int)
                closures.append((loop_id_int, status, f"「{intent}」命中「{marker}」"))
    return closures


# ---------- 单轮抽取 ----------


def _vectorized_ids(store, kind: str, model: str) -> set[int]:
    """已经算过向量的记忆 id。

    用来避免重复算——抽取器可能重跑同一轮（--force、失败重试）。
    """
    try:
        rows = store.conn.execute(
            "SELECT ref_id FROM embeddings WHERE kind=? AND model=?", (kind, model)
        ).fetchall()
        return {int(row["ref_id"]) for row in rows}
    except Exception:
        return set()


def extract_turn(
    store,
    record: dict,
    *,
    llm,
    dry_run: bool = False,
    include_assistant: bool = True,
    relationship_enabled: bool = True,
    guards: dict | None = None,
    config=None,
) -> TurnResult:
    """对一条轨迹记录做抽取。llm 是 messages -> raw text 的可调用对象，方便测试替换。

    `config` 用来开向量化——没有它（测试里常见）就跳过向量，行为和从前一样。
    """
    turn_id = record.get("turn_id", "")
    turn_ts = record.get("ts_start", "")
    user_text, assistant_text = turn_texts(record)

    turn_date: date | None = None
    if turn_ts:
        try:
            turn_date = datetime.fromisoformat(str(turn_ts).replace("Z", "+00:00")).astimezone().date()
        except ValueError:
            turn_date = None

    try:
        raw = llm(
            build_messages(
                user_text,
                assistant_text,
                today=turn_date.isoformat() if turn_date is not None else None,
                include_assistant=include_assistant,
            )
        )
    except Exception as err:  # 网络、HTTP、空正文都归为 llm_error，不中断整批
        message = f"{type(err).__name__}: {err}"
        if not dry_run:
            store.mark_processed(turn_id, "llm_error", error=message)
        return TurnResult(turn_id, "llm_error", error=message, record=record)

    try:
        facts, episodes, loops, warnings = parse_extraction(raw)
    except ParseError as err:
        clipped = clip(raw, 2000)
        if not dry_run:
            store.mark_processed(turn_id, "parse_error", error=str(err), raw_output=clipped)
        return TurnResult(turn_id, "parse_error", error=str(err), raw_output=clipped, record=record)

    # 第二道防线：可追溯 / 言语行为 / 主体必须是用户 / 相对日期纠偏。评估侧走同一个函数，口径一致。
    facts, loops, guard_warnings = apply_guards(
        facts, loops, user_text, reference_date=turn_date, **(guards or {})
    )
    episodes, ep_guard_warnings = apply_episode_guards(episodes, user_text)
    warnings = [*warnings, *guard_warnings, *ep_guard_warnings]

    if dry_run:
        return TurnResult(
            turn_id, "dry_run", facts, episodes, loops, warnings=warnings, record=record
        )

    scope = str((record.get("client") or {}).get("scope") or "default")
    strict_scope = bool(getattr(config, "memory_scope_strict", False)) if config is not None else False
    auto_evolve = bool(getattr(config, "memory_bitemporal_auto_evolve", False)) if config is not None else False
    added = store.add_facts(
        turn_id, turn_ts, facts, scope=scope, strict_scope=strict_scope, auto_evolve=auto_evolve
    )
    episodes_added = store.add_episodes(turn_id, turn_ts, episodes, scope=scope)
    loops_added = store.add_open_loops(turn_id, turn_ts, loops, scope=scope) if loops else 0

    loops_closed = 0
    loops_done = 0
    auto_close = (
        bool(getattr(config, "memory_auto_close_loops", True)) if config is not None else True
    )
    if auto_close and user_text:
        # 只检查早于当前轮的未闭合待办，绝不把本轮刚抽出的待办当场关掉
        prior_loops = [
            row
            for row in store.list_open_loops("open", limit=100, scope=scope)
            if row.get("turn_id") != turn_id
        ]
        for loop_id, close_status, reason in detect_closed_loops(user_text, prior_loops):
            note = f"自动闭合（{turn_id or 'turn'}：{reason}）"
            if store.close_open_loop(loop_id, close_status, note):
                loops_closed += 1
                if close_status == "done":
                    loops_done += 1
                warnings.append(f"自动闭合待办 #{loop_id}（{close_status}）：{reason}")

    promote_threshold = int(getattr(config, "memory_promote_threshold", 2)) if config is not None else 2
    if promote_threshold > 0:
        for ep in episodes:
            cand = ep.get("_candidate")
            if not isinstance(cand, dict):
                continue
            outcome = store.record_interest_candidate(
                turn_id,
                turn_ts,
                subject=cand["subject"],
                predicate=cand["predicate"],
                obj=cand["object"],
                statement=cand["statement"],
                threshold=promote_threshold,
                scope=scope,
            )
            if outcome.get("promoted"):
                added.added += int(outcome.get("added") or 0)
                warnings.append(
                    f"候选兴趣重复提及 {outcome['mentions']} 次，已自动晋升为偏好：{cand['statement']}"
                )

    # 向量化：写库之后立刻算，把向量一起存下来。
    # 放在这里是因为这是**唯一**会批量产生新记忆的地方——一次调用算几十条，
    # 比检索路径上逐条算便宜得多。
    #
    # 失败不影响记忆写入：向量是增强，不是依赖。没有向量的记忆照样能用，
    # 只是检索退回纯字面而已。
    if not dry_run and config is not None and getattr(config, "embedding_enabled", False):
        try:
            from ..embedding import embed_texts, save_vector

            model = getattr(config, "embedding_model", "") or ""
            if model:
                existing_facts = _vectorized_ids(store, "fact", model)
                existing_episodes = _vectorized_ids(store, "episode", model)
                turn_facts = store.conn.execute(
                    "SELECT id, statement FROM facts WHERE turn_id=? AND status='active'",
                    (turn_id,),
                ).fetchall()
                turn_episodes = store.conn.execute(
                    "SELECT id, summary FROM episodes WHERE turn_id=?",
                    (turn_id,),
                ).fetchall()
                pending_facts = [row for row in turn_facts if int(row["id"]) not in existing_facts]
                pending_episodes = [row for row in turn_episodes if int(row["id"]) not in existing_episodes]
                texts = [row["statement"] for row in pending_facts] + [
                    row["summary"] for row in pending_episodes
                ]
                if texts:
                    vectors = embed_texts(config, texts, model=model)
                    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
                    for row, vector in zip(pending_facts, vectors[: len(pending_facts)]):
                        save_vector(store, "fact", int(row["id"]), model, vector, now_iso)
                    for row, vector in zip(pending_episodes, vectors[len(pending_facts) :]):
                        save_vector(store, "episode", int(row["id"]), model, vector, now_iso)
                    store.conn.commit()
        except Exception as err:  # 向量化失败不影响记忆写入
            warnings.append(f"向量化失败：{type(err).__name__}: {err}")

    relationship = None
    if relationship_enabled:
        # 关系状态跟着抽取走：同一处更新，代理和评估走的是同一条代码路径
        try:
            from .relationship import update_from_turn

            relationship = update_from_turn(
                store,
                record,
                facts=facts,
                episodes=episodes,
                loops_closed=loops_done,
                scope=scope,
            )
        except Exception as err:  # 状态更新失败不能影响记忆写入
            warnings.append(f"关系状态更新失败：{type(err).__name__}: {err}")
    store.mark_processed(
        turn_id,
        "extracted",
        facts_added=added.added,
        duplicates=added.duplicates,
        conflicts=added.conflicts,
        raw_output=clip(raw, 2000),
    )
    return TurnResult(
        turn_id,
        "extracted",
        facts,
        episodes,
        loops,
        open_loops_added=loops_added,
        open_loops_closed=loops_closed,
        added=added.added,
        duplicates=added.duplicates,
        conflicts=added.conflicts,
        episodes_added=episodes_added,
        warnings=warnings,
        record=record,
        relationship=relationship,
    )
