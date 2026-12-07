"""把外部公开数据集转成我们的评估候选（external 桶）。

和 `import_real` 同一个原则：**只导出候选 + 自动标可疑点，金标准必须人工复核**。
区别在于外部数据集往往自带「用户画像 / slot 值」，可以拿来**自动起草**金标准——
但那只是起草：

- 画像是整个人的，不是这一轮说出来的。所以只把**关键词出现在这一轮用户发言里**的
  画像条目挂成候选金标准，其余的标 `profile_not_in_turn`。
- 外部数据集的「事实」是它那个任务的口径（slot 值、persona 句子），
  和我们的 `user_fact` / `user_preference` 判定不完全一样，kind 也只是默认值。

**外部数据集的字段名和文件格式我没法替你核实**，所以转换器是映射驱动的：
先用 `--inspect` 看真实结构，再写 / 改 `tools/external_maps/*.json`。

原始数据不要进仓库：`.gitignore` 里已经挡掉 `data/external/` 和外部 draft / fixture。
"""

from __future__ import annotations

import json
from pathlib import Path

CJK = range(0x4E00, 0xA000)

DEFAULT_MAPPING = {
    "name": "unnamed",
    # 记录列表在哪："" = 顶层就是 list；否则是点号路径，如 "data.dialogues"
    "records_path": "",
    # 每条记录里对话轮次的字段
    "utterances_path": "dialogue",
    # 轮次是「按字段分」的（user_field / assistant_field），还是「按角色分」的（role_field + text_field）
    "role_field": "",
    "user_roles": ["user", "用户", "human"],
    "assistant_roles": ["assistant", "system", "机器人", "bot", "agent"],
    "text_field": "text",
    "user_field": "user",
    "assistant_field": "assistant",
    # 用户画像 / slot 值在哪
    "profile_path": "user_profile",
    "profile_is_pairs": False,
    "profile_slot_field": "slot",
    "profile_value_field": "value",
    # 起草金标准时用的默认 kind
    "fact_kind": "user_fact",
}

OFFICIAL_FIXTURE_NAME = "eval_external_turns.json"


# ---------- 读取 ----------


def _get(obj, path: str):
    """点号路径取值；空串返回自身。"""
    if not path:
        return obj
    current = obj
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            return None
    return current


def load_records(path: Path | str, mapping: dict) -> list[dict]:
    """支持 .json（list / dict）和 .jsonl。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
    records = _get(raw, mapping.get("records_path", ""))
    if isinstance(records, dict):
        # 有的数据集是 {"0": {...}, "1": {...}}
        records = list(records.values())
    if not isinstance(records, list):
        raise ValueError(
            f"records_path={mapping.get('records_path')!r} 取到的不是 list，"
            "先用 --inspect 看真实结构再改映射"
        )
    return [r for r in records if isinstance(r, dict)]


def inspect(path: Path | str, *, depth: int = 3, limit: int = 2) -> str:
    """打印文件结构，帮人写映射。不做任何转换。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)

    lines = [f"文件：{path}", f"顶层类型：{type(raw).__name__}"]

    def describe(value, indent: int, level: int) -> None:
        pad = "  " * indent
        if isinstance(value, dict):
            for key, item in list(value.items())[:12]:
                if isinstance(item, (dict, list)):
                    size = len(item)
                    lines.append(f"{pad}{key}: {type(item).__name__}[{size}]")
                    if level < depth:
                        describe(item, indent + 1, level + 1)
                else:
                    sample = str(item).replace("\n", " ")[:60]
                    lines.append(f"{pad}{key}: {type(item).__name__} = {sample!r}")
        elif isinstance(value, list):
            if value:
                lines.append(f"{pad}[0] 是 {type(value[0]).__name__}")
                if level < depth:
                    describe(value[0], indent + 1, level + 1)
        else:
            lines.append(f"{pad}{str(value)[:60]!r}")

    if isinstance(raw, list):
        lines.append(f"记录数：{len(raw)}")
        for index, record in enumerate(raw[:limit]):
            lines.append(f"--- 记录 {index} ---")
            describe(record, 1, 1)
    else:
        describe(raw, 1, 1)
    return "\n".join(lines)


# ---------- 转换 ----------


def _text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    if isinstance(value, dict):
        return str(value.get("text") or value.get("content") or "").strip()
    return ""


def split_turns(record: dict, mapping: dict) -> list[tuple[str, str]]:
    """返回 [(user_text, assistant_text), ...]：每一轮用户发言配它后面那条回复。"""
    pairs: list[tuple[str, str]] = []
    role_field = mapping.get("role_field") or ""
    if role_field:
        utterances = _get(record, mapping.get("utterances_path", "")) or []
        if not isinstance(utterances, list):
            return []
        pending_user = ""
        for turn in utterances:
            if not isinstance(turn, dict):
                continue
            role = str(_get(turn, role_field) or "").strip().lower()
            text = _text(_get(turn, mapping.get("text_field", "text")))
            if not text:
                continue
            if role in {r.lower() for r in mapping.get("user_roles", [])}:
                if pending_user:
                    pairs.append((pending_user, ""))
                pending_user = text
            elif role in {r.lower() for r in mapping.get("assistant_roles", [])}:
                if pending_user:
                    pairs.append((pending_user, text))
                    pending_user = ""
        if pending_user:
            pairs.append((pending_user, ""))
        return pairs

    # 按字段分：一条记录里 user / assistant 各自一个字段（可能都是 list）
    users = _get(record, mapping.get("user_field", "user"))
    assistants = _get(record, mapping.get("assistant_field", "assistant"))
    user_list = users if isinstance(users, list) else ([users] if users else [])
    assistant_list = assistants if isinstance(assistants, list) else ([assistants] if assistants else [])
    for index, user in enumerate(user_list):
        user_text = _text(user)
        assistant_text = _text(assistant_list[index]) if index < len(assistant_list) else ""
        if user_text:
            pairs.append((user_text, assistant_text))
    return pairs


def profile_facts(record: dict, mapping: dict) -> list[dict]:
    """把画像 / slot 值转成候选金标准（只是起草）。"""
    profile = _get(record, mapping.get("profile_path", "")) or []
    kind = mapping.get("fact_kind", "user_fact")
    facts: list[dict] = []

    def add(predicate: str, obj: str, statement: str) -> None:
        obj = obj.strip()
        if not obj:
            return
        facts.append(
            {
                "kind": kind,
                "subject": "用户",
                "predicate": (predicate or "信息").strip(),
                "object": obj,
                "statement": statement.strip(),
                # keys 是判分用的关键词：先用 object 起草，人工再补同义说法
                "keys": [obj],
                "review": "pending",
            }
        )

    if isinstance(profile, dict):
        profile = [profile]
    if not isinstance(profile, list):
        return facts

    for item in profile:
        if isinstance(item, str):
            add("信息", item, f"用户：{item}")
        elif isinstance(item, dict):
            if mapping.get("profile_is_pairs"):
                slot = str(_get(item, mapping.get("profile_slot_field", "slot")) or "")
                value = str(_get(item, mapping.get("profile_value_field", "value")) or "")
                add(slot, value, f"用户{slot}：{value}" if slot else f"用户：{value}")
            else:
                for slot, value in item.items():
                    if isinstance(value, (str, int, float)):
                        add(str(slot), str(value), f"用户{slot}：{value}")
    return facts


QUESTION_MARKERS = ("?", "？", "吗", "呢", "多少", "如何", "怎么", "哪儿", "哪里", "是不是", "能不能", "知不知道")


def _is_question(text: str) -> bool:
    return any(marker in text for marker in QUESTION_MARKERS)


def _in_turn(fact: dict, user_text: str) -> bool:
    """这条画像事实是不是在这一轮里说出来了：看 object / keys 有没有出现在发言里。"""
    compact = "".join(user_text.split())
    candidates = [fact["object"], *fact.get("keys", [])]
    return any(c and "".join(str(c).split()) in compact for c in candidates)


def _asserted(fact: dict, user_text: str) -> bool:
    """这一轮是不是在**陈述**这条事实，而不只是提到了它的值。

    「你知道王力宏的生日吗？」里出现了「王力宏」，画像说他喜欢王力宏——
    但这一轮只是提问，把「用户喜欢王力宏」当金标准就是在给抽取器扣冤枉分。
    问句里的命中一律标成待复核，不当成 asserted。
    """
    return _in_turn(fact, user_text) and not _is_question(user_text)


def detect_flags(
    user: str,
    assistant: str,
    *,
    has_profile: bool,
    kept: int,
    total: int,
    asserted: int = 0,
) -> list[str]:
    flags: list[str] = []
    if not has_profile:
        flags.append("no_profile")  # 没有画像 → 金标准只能全靠人写
    elif kept == 0:
        flags.append("profile_not_in_turn")  # 画像和这一轮无关（正常，但要人确认）
    elif asserted == 0:
        flags.append("gold_from_question")  # 命中的画像值只出现在问句里，多半不能当金标准
    if len("".join(user.split())) > 120:
        flags.append("long_utterance")  # 真实用户很少一句话这么长
    if not assistant.strip():
        flags.append("no_assistant_reply")
    return flags


def import_cases(
    path: Path | str,
    mapping: dict,
    *,
    limit: int = 0,
    dataset_name: str = "",
) -> list[dict]:
    """转成评估候选。每个用户轮次一条 case。"""
    records = load_records(path, mapping)
    name = dataset_name or mapping.get("name") or "external"
    cases: list[dict] = []
    for record_index, record in enumerate(records):
        pairs = split_turns(record, mapping)
        facts = profile_facts(record, mapping)
        for turn_index, (user, assistant) in enumerate(pairs, start=1):
            if not user.strip():
                continue
            kept = [f for f in facts if _in_turn(f, user)]
            asserted = sum(1 for f in kept if _asserted(f, user))
            case = {
                "id": f"ext_{name}_{record_index:04d}_{turn_index:02d}",
                "source": "external",
                "dataset": name,
                "category": "external",
                "user": user,
                "assistant": assistant,
                # 只有这一轮真的说出来的画像条目才当候选金标准
                "facts": kept,
                "loops": [],
                "forbidden": [],
                "forbidden_loops": [],
                "safety": None,
                "flags": detect_flags(
                    user,
                    assistant,
                    has_profile=bool(facts),
                    kept=len(kept),
                    total=len(facts),
                    asserted=asserted,
                ),
                "note": (
                    f"自动起草：画像 {len(facts)} 条，本轮命中 {len(kept)} 条，其中陈述句命中 {asserted} 条；"
                    "kind / keys / 是否算长期事实都要人工复核"
                ),
            }
            cases.append(case)
            if limit and len(cases) >= limit:
                return cases
    return cases


def write_draft(cases: list[dict], path: Path | str, *, force: bool = False) -> None:
    path = Path(path)
    if path.name == OFFICIAL_FIXTURE_NAME and not force:
        # 防止手滑把没复核的自动起草金标准直接提升成正式评估集
        raise ValueError(
            f"{OFFICIAL_FIXTURE_NAME} 是正式评估集：自动起草的金标准必须人工复核。"
            "确认已经复核过就加 --force。"
        )
    payload = {
        "version": 1,
        "note": (
            "外部数据集导出的评估候选。facts 是**自动起草**的金标准（来自数据集自带的画像 / slot），"
            "kind、keys、是否算长期事实都必须人工复核；flags 是自动标的可疑点。"
            "外部数据和它的 draft 默认不进仓库（license / PII）。"
        ),
        "cases": cases,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_mapping(path: Path | str | None) -> dict:
    if not path:
        return dict(DEFAULT_MAPPING)
    mapping = dict(DEFAULT_MAPPING)
    mapping.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return mapping

# ---------- DuRecDial 专用适配器 ----------

# DuRecDial 的 conversation 是一串扁平字符串，谁先说话取决于第一个 goal：
# 第一个 goal 是「寒暄」→ 推荐方先开口（用户是奇数位）；否则用户先开口（用户是偶数位）。
# 这条规则是在 zh_dev 上验证过的：只有推荐方才会做的动作（问 User 姓名/性别/年龄/爱好）
# 在寒暄开头的对话里落在偶数位，在非寒暄开头的对话里落在奇数位；
# 非空 knowledge 也主要挂在推荐方那一侧。
DURECDIAL_USER_FIRST_GOAL = "寒暄"

# slot 名 → kind 的猜测。只是起草，人工复核时再改。
DURECDIAL_PREFERENCE_SLOTS = ("喜欢", "同意", "接受", "拒绝", "没有接受")
DURECDIAL_FACT_SLOTS = ("姓名", "性别", "年龄", "居住地", "职业")


def _detokenize(text: str) -> str:
    """DuRecDial 的中文是分词后用空格拼起来的（「今天天气 咋样 ？」）。

    规则：**只在两个 ASCII 字母 / 数字之间保留空格**，其余一律删掉。
    这样「晴 , 北风」变回「晴,北风」，「iPhone 15 Pro」保持原样；
    中文和英文之间的空格也会被删掉（「我喜欢 iPhone」→「我喜欢iPhone」），
    对抽取器没影响，就不额外开特例了。
    """

    def is_ascii_word(char: str) -> bool:
        return char.isascii() and char.isalnum()

    out = []
    for index, char in enumerate(text):
        if char != " ":
            out.append(char)
            continue
        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        if is_ascii_word(previous) and is_ascii_word(following):
            out.append(" ")
    return "".join(out).strip()


def _strip_goal_marker(text: str) -> str:
    """句首的 "[1] " 是 goal 序号标记，不是用户说的话。"""
    import re

    return re.sub(r"^\[\d+\]\s*", "", text).strip()


def _durecdial_kind(slot: str) -> tuple[str, str]:
    """返回 (kind, 谓词)。"""
    if any(key in slot for key in DURECDIAL_PREFERENCE_SLOTS):
        predicate = "拒绝" if ("拒绝" in slot or "没有接受" in slot) else "偏好"
        return "user_preference", predicate
    return "user_fact", slot


def durecdial_profile_facts(profile: dict) -> list[dict]:
    facts: list[dict] = []
    for slot, value in (profile or {}).items():
        kind, predicate = _durecdial_kind(str(slot))
        values = value if isinstance(value, list) else [value]
        for item in values:
            text = str(item).strip()
            if not text:
                continue
            facts.append(
                {
                    "kind": kind,
                    "subject": "用户",
                    "predicate": predicate,
                    "object": text,
                    "statement": f"用户{predicate}：{text}" if predicate != str(slot) else f"用户{slot}：{text}",
                    "keys": [text],
                    "review": "pending",
                    "slot": str(slot),
                }
            )
    return facts


def durecdial_pairs(record: dict) -> tuple[list[tuple[str, str]], str]:
    """返回 ([(user, assistant), ...], 说话顺序)。"""
    conversation = record.get("conversation") or []
    first_goal = str(record.get("goal") or "").split("-->")[0]
    agent_first = DURECDIAL_USER_FIRST_GOAL in first_goal
    user_parity = 1 if agent_first else 0  # 用户在奇数位 / 偶数位

    pairs: list[tuple[str, str]] = []
    index = user_parity
    while index < len(conversation):
        user = _detokenize(_strip_goal_marker(str(conversation[index])))
        assistant = ""
        if index + 1 < len(conversation):
            assistant = _detokenize(_strip_goal_marker(str(conversation[index + 1])))
        if user:
            pairs.append((user, assistant))
        index += 2
    return pairs, ("agent_first" if agent_first else "user_first")


def import_durecdial(
    path: Path | str,
    *,
    limit: int = 0,
    dataset_name: str = "durecdial",
) -> list[dict]:
    """DuRecDial（.txt，每行一个 JSON）→ 评估候选。"""
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return import_durecdial_from_records(records, limit=limit, dataset_name=dataset_name)


def import_durecdial_from_records(
    records: list[dict],
    *,
    limit: int = 0,
    dataset_name: str = "durecdial",
) -> list[dict]:
    """已经读进内存的记录 → 评估候选（测试和 import_durecdial 共用）。"""
    cases: list[dict] = []
    for record_index, record in enumerate(records):
        pairs, order = durecdial_pairs(record)
        facts = durecdial_profile_facts(record.get("user_profile") or {})
        for turn_index, (user, assistant) in enumerate(pairs, start=1):
            if not assistant.strip():
                continue  # 没有配对回复的轮次没法评估（抽取评估需要助手回复做上下文）
            kept = [f for f in facts if _in_turn(f, user)]
            asserted = sum(1 for f in kept if _asserted(f, user))
            cases.append(
                {
                    "id": f"ext_{dataset_name}_{record_index:04d}_{turn_index:02d}",
                    "source": "external",
                    "dataset": dataset_name,
                    "category": "external",
                    "user": user,
                    "assistant": assistant,
                    "facts": kept,
                    "loops": [],
                    "forbidden": [],
                    "forbidden_loops": [],
                    "safety": None,
                    "flags": detect_flags(
                        user,
                        assistant,
                        has_profile=bool(facts),
                        kept=len(kept),
                        total=len(facts),
                        asserted=asserted,
                    ),
                    "note": (
                        f"DuRecDial {order}；画像 {len(facts)} 条，本轮命中 {len(kept)} 条，"
                        f"其中陈述句命中 {asserted} 条。kind / keys / 是否算长期事实都要人工复核"
                    ),
                }
            )
            if limit and len(cases) >= limit:
                return cases
    return cases


ADAPTERS = {"durecdial": import_durecdial}


def sample_cases(
    cases: list[dict],
    n: int,
    *,
    positives_ratio: float = 0.4,
    seed: int = 7,
) -> list[dict]:
    """分层抽样：正例（有陈述句金标准）和负例（没有金标准）按比例抽。

    外部数据集里绝大多数轮次没有可用的金标准（DuRecDial zh_dev 只有约 15% 能起草出来，
    其中还有一半是问句里的假金标准）。全量灌进评估集只会让指标被大量「空抽取」稀释，
    所以按比例抽，并且固定随机种子保证可复现。
    """
    import random

    if n <= 0 or n >= len(cases):
        return list(cases)

    positives = [c for c in cases if c["facts"] and "gold_from_question" not in c["flags"]]
    negatives = [c for c in cases if c not in positives]
    rng = random.Random(seed)
    want_positive = min(len(positives), int(round(n * positives_ratio)))
    want_negative = min(len(negatives), n - want_positive)

    picked = rng.sample(positives, want_positive) + rng.sample(negatives, want_negative)
    # 抽样结果按 id 排序，写进 fixture 时顺序稳定
    return sorted(picked, key=lambda c: c["id"])
