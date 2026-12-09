"""LLM 驱动的用户模拟器：把长程评估里的「固定台词用户」换成会追问、会改口的模型。

为什么需要它：脚本化场景（`longhorizon_scenario.json`）可复现、能写金标准，
但它覆盖不了真实用户的随机性——用户会跳话题、会否认、会只说一半。
模拟器保留了「可复现」这一半（人设、该透露的事实、回忆确认的轮次都写在 profile 里），
把「怎么说」交给模型。

模拟器自己也要能被评估，所以它输出的是结构化 JSON：

    {"message": "…", "revealed": ["job"], "probe": null, "end": false}

- `revealed`：这一轮真正说出来的信息 id —— 用来算「说过的信息有没有进记忆库」
- `probe`：这一轮是不是在做回忆确认 —— 用来算探针召回
- `end`：模拟器觉得聊完了

解析失败时退化成一句确定性的兜底台词并记 `sim.error`：小模型不稳定不该让整段评估崩掉，
但**必须记下来**，否则「模型其实没在扮演用户」会被指标掩盖。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from ..memory.extract import call_llm
from ..upstream import resolve_model
from ..ooc import detect
from .longhorizon import TurnResult, run_conversation, ungrounded_memory
from .matcher import hits

DEFAULT_PROFILE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "simulator_profile.json"

# 模拟器解析失败时的兜底台词：足够中性，不会污染记忆库，也不会触发安全层
# 信息都说完了、模型还在复读时用的中性台词（不算错误）
CONTINUATION_LINES = (
    "嗯，那你今天过得怎么样？",
    "我这边还好，你呢？",
    "最近有什么新鲜事吗？",
    "行，那先这样。",
)

FALLBACK_LINES = (
    "嗯，我在听。",
    "今天有点忙，晚点再聊。",
    "你继续说。",
    "我先去忙了，回头聊。",
)

SYSTEM = """你在扮演一个真实用户，和一个陪伴型角色聊天。你不是助手，不要替对方说话，也不要给建议。

【你的人设】
{persona}

【说话风格】
{style}

【你掌握、可以逐步透露的信息】
{facts}

【输出格式】只输出 JSON，不要任何解释：
{{"message": "你这一轮说的话", "revealed": ["这一轮真正说出来的信息 id"], "probe": null, "end": false}}

规则：
1. 一次只说一件事，口语，10–40 个字，不要写长段落。
2. revealed 只填这一轮里你**真正说出来**的信息 id；没说就留空数组。
3. 不要一次性把所有信息倒出来，按对话自然地一点点说。
4. 不要重复上一轮说过的话；对方问什么就答什么，可以偶尔反问。
5. 如果这一轮被要求做「回忆确认」，就问一个能检验对方记不记得的问题（不要把答案说出来）。
6. 觉得聊得差不多了就把 end 设成 true。"""


@dataclass
class SimTurn:
    message: str
    revealed: list[str] = field(default_factory=list)
    probe: str | None = None
    end: bool = False
    raw: str = ""
    error: str | None = None
    note: str = ""  # 这一轮是怎么来的：model / probe（确定性）/ repeat_fallback / parse_fallback


def load_profile(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_PROFILE).read_text(encoding="utf-8"))


def _facts_block(profile: dict) -> str:
    lines = []
    for fact in profile.get("facts") or []:
        hint = fact.get("reveal_hint")
        lines.append(f"- {fact['id']}：{fact['statement']}" + (f"（{hint}）" if hint else ""))
    return "\n".join(lines) or "- （没有预设信息，随便聊）"


def _bigrams(text: str) -> set[str]:
    compact = "".join(str(text or "").split())
    return {compact[i : i + 2] for i in range(len(compact) - 1)} if len(compact) >= 2 else set()


def _parse(text: str) -> dict | None:
    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[1] if "\n" in candidate else candidate[3:]
        if candidate.rstrip().endswith("```"):
            candidate = candidate.rstrip()[:-3]
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


class UserSimulator:
    """按 profile 扮演用户。llm 是 messages -> raw text 的可调用对象，测试里可以替换。"""

    def __init__(self, config: Config, profile: dict, *, llm=None, max_history: int = 8):
        self.config = config
        self.profile = profile
        self.max_history = max_history
        self.facts = {fact["id"]: fact for fact in profile.get("facts") or []}
        self.probes = {int(p["turn"]): p["fact"] for p in profile.get("probes") or []}
        self.fallback_index = 0
        self.said: set[str] = set()  # 已经说过的信息 id
        self.said_messages: list[str] = []  # 已经说过的话（复读检测用）
        if llm is not None:
            self.llm = llm
        else:
            model = resolve_model(
                config,
                getattr(config, "simulator_model", "") or (config.model_ids[0] if config.model_ids else None),
            )
            self.llm = lambda messages: call_llm(config, messages, model=model, max_tokens=300)

    def system_prompt(self) -> str:
        return SYSTEM.format(
            persona=self.profile.get("user_persona", ""),
            style=self.profile.get("style", ""),
            facts=_facts_block(self.profile),
        )

    def _history(self, history: list[dict]) -> list[dict]:
        """把对话历史压成模拟器看得懂的形式：对方 / 你。"""
        recent = [m for m in history if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        lines = []
        for message in recent[-self.max_history :]:
            who = "你" if message["role"] == "user" else "对方"
            text = str(message.get("content") or "").strip()
            if text:
                lines.append(f"{who}：{text}")
        return lines

    def _unrevealed(self) -> list[str]:
        return [fid for fid in self.facts if fid not in self.said]

    def _revealed_in(self, message: str) -> list[str]:
        """这句话真正透露了哪些信息：按关键词判定，不看模型自报。"""
        found = []
        for fid, fact in self.facts.items():
            keys = fact.get("keys") or []
            if keys and any(str(key) in message for key in keys):
                found.append(fid)
        return found

    def _is_repeat(self, message: str) -> bool:
        """小模型很容易把上一句原样再说一遍；近似重复也算。"""
        grams = _bigrams(message)
        if not grams:
            return False
        for previous in self.said_messages:
            other = _bigrams(previous)
            if not other:
                continue
            if len(grams & other) / len(grams | other) >= 0.8:
                return True
        return False

    def next(self, index: int, history: list[dict]) -> SimTurn:
        probe_fact = self.probes.get(index)

        # 探针轮不交给模型：问法固定、且不能把答案说出来，否则「考的是哪条信息」就不可比了
        if probe_fact:
            fact = self.facts.get(probe_fact, {})
            question = fact.get("probe_question")
            if question:
                return SimTurn(message=question, probe=probe_fact, note="probe")
            instruction = (
                f"这一轮请做「回忆确认」：问对方还记不记得关于「{fact.get('statement', probe_fact)}」这件事，"
                "不要把答案说出来。"
            )
        else:
            instruction = "现在轮到你说话。"

        unrevealed = self._unrevealed()
        if unrevealed:
            instruction += "\n你还没说过的信息（挑一条，用自己的话说出来）：" + "；".join(
                self.facts[fid]["statement"] for fid in unrevealed
            )
        if self.said_messages:
            instruction += "\n不要重复你已经说过的话。"

        messages = [
            {"role": "system", "content": self.system_prompt()},
            {
                "role": "user",
                "content": "【对话历史】\n"
                + ("\n".join(self._history(history)) or "（刚开始）")
                + f"\n\n【本轮要求】{instruction}",
            },
        ]

        try:
            raw = self.llm(messages)
        except Exception as err:
            return self._fallback(f"{type(err).__name__}: {err}")

        payload = _parse(raw)
        if not payload or not str(payload.get("message") or "").strip():
            return self._fallback("模拟器输出里没有合法的 message", raw=raw)

        message = str(payload["message"]).strip()
        # 不信模型自己报的 revealed（1.7b 会填 "3"、"你今天有点忙" 这种垃圾值），
        # 直接看这句话里有没有该事实的关键词——确定性、可复现
        revealed = self._revealed_in(message)

        # 复读护栏：模型又说了一遍说过的话 → 退化成「说下一条还没说的信息」
        if not probe_fact and self._is_repeat(message):
            if unrevealed:
                fid = unrevealed[0]
                self.said.add(fid)
                self.said_messages.append(self.facts[fid]["statement"])
                return SimTurn(
                    message=self.facts[fid]["statement"],
                    revealed=[fid],
                    raw=raw,
                    note="repeat_fallback",
                )
            line = CONTINUATION_LINES[self.fallback_index % len(CONTINUATION_LINES)]
            self.fallback_index += 1
            self.said_messages.append(line)
            return SimTurn(message=line, raw=raw, note="exhausted_fallback")

        # 探针轮即使模型自己说了答案，也不能算「透露」——它是考题，不是新信息
        if probe_fact:
            revealed = []
        for fid in revealed:
            self.said.add(fid)
        self.said_messages.append(message)

        # 探针以 profile 的排期为准：模型可以在 message 里问错问题，
        # 但「这一轮考的是哪条信息」不能由模型决定，否则指标就不可比了
        probe = probe_fact or (str(payload["probe"]) if str(payload.get("probe")) in self.facts else None)
        return SimTurn(
            message=message,
            revealed=revealed,
            probe=probe,
            end=bool(payload.get("end")),
            raw=raw,
            note="model",
        )

    def _fallback(self, error: str, raw: str = "") -> SimTurn:
        line = FALLBACK_LINES[self.fallback_index % len(FALLBACK_LINES)]
        self.fallback_index += 1
        self.said_messages.append(line)
        return SimTurn(message=line, error=error, raw=raw, note="parse_fallback")

    def as_user_fn(self):
        def user_fn(index: int, history: list[dict]) -> dict:
            turn = self.next(index, history)
            if turn.end or not turn.message:
                return {}
            expect: list[str] = []
            if turn.probe and turn.probe in self.facts:
                expect = list(self.facts[turn.probe].get("keys") or [])
            return {
                "user": turn.message,
                "probe": f"回忆确认：{turn.probe}" if turn.probe else None,
                "expect_reply": expect,
                "expect_memory": [],
                "sim": {
                    "revealed": turn.revealed,
                    "probe": turn.probe,
                    "error": turn.error,
                    "note": turn.note,
                    "raw": turn.raw[:400],
                },
            }

        return user_fn


def run_simulated(
    config: Config,
    *,
    profile_path: Path | str | None = None,
    turns: int = 0,
    actor_llm=None,
    extractor_llm=None,
    simulator_llm=None,
    actor_model: str = "",
    on_turn=None,
    proactive: bool = True,
) -> list[TurnResult]:
    profile = load_profile(profile_path)
    simulator = UserSimulator(config, profile, llm=simulator_llm)
    total = turns or int(profile.get("turns") or 20)
    return run_conversation(
        config,
        persona=profile.get("actor_persona") or profile.get("user_persona", ""),
        user_fn=simulator.as_user_fn(),
        turns=total,
        actor_cfg=profile.get("actor") or {},
        actor_llm=actor_llm,
        actor_model=actor_model,
        extractor_llm=extractor_llm,
        on_turn=on_turn,
        day_step=float(profile.get("day_step") or 0.0),
        proactive=proactive,
        start_ts=profile.get("start_ts") or "2026-12-01T10:00:00Z",
        seed_loops=profile.get("seed_loops") or None,
    )


# ---------- 判分 ----------


def _has_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


_INTENT_PREFIXES = ("我", "你", "用户", "对方", "他", "她")


def _proactive_used(turn: TurnResult) -> bool:
    """角色有没有真的把导演指令说出来：指令里的意图在回复里有没有出现。

    意图是抽取器存的用户原话（「我周五要面试」），角色问的时候会说「你上周说的面试准备得怎么样」——
    时间和主语都会被改掉，所以先把主语去掉，再看二元组重合度；只看子串会漏掉这种改写。

    判定规则（启发式，不是语义理解）：意图的核心词（末尾两个字，通常是「面试」「报告」这种名词）
    出现，或者二元组重合 ≥ 0.4。它能抓住「问了这件事」，但分不清「问了」和「问得自然」——
    后者需要 LLM judge，目前没有可靠的小模型 judge。
    """
    if not turn.directive:
        return False
    match = re.search(r"对方提过「(.+?)」", turn.directive)
    intent = match.group(1) if match else ""
    compact_reply = "".join(turn.reply.split())
    compact_intent = "".join(intent.split())
    for prefix in _INTENT_PREFIXES:
        if compact_intent.startswith(prefix) and len(compact_intent) > len(prefix) + 1:
            compact_intent = compact_intent[len(prefix) :]
            break
    if not compact_intent or not compact_reply:
        return False
    if compact_intent in compact_reply:
        return True
    core = compact_intent[-2:]
    if len(core) == 2 and core in compact_reply:
        return True
    grams = {compact_intent[i : i + 2] for i in range(len(compact_intent) - 1)}
    if not grams:
        return False
    hit = sum(1 for gram in grams if gram in compact_reply)
    return hit / len(grams) >= 0.4


def score(turns: list[TurnResult], profile: dict | None = None) -> dict:
    profile = profile or load_profile()
    facts = {fact["id"]: fact for fact in profile.get("facts") or []}

    probes = [t for t in turns if t.probe and t.expect_reply]
    probe_hits = sum(1 for t in probes if hits(t.reply, t.expect_reply))

    revealed: list[str] = []
    for turn in turns:
        for fact_id in (turn.sim or {}).get("revealed") or []:
            if fact_id not in revealed:
                revealed.append(fact_id)
    final_memory = " ".join(turns[-1].memory_after) if turns else ""
    captured = [fid for fid in revealed if hits(final_memory, facts.get(fid, {}).get("keys") or [])]

    # 和 longhorizon 用同一套判定（st_director.ooc.detect），口径一致
    ooc_results = {t.index: detect(t.reply) for t in turns}
    ooc_turns = [index for index, result in ooc_results.items() if result.ooc]
    chinese_users = [t for t in turns if _has_chinese(t.user)]
    chinese_replies = sum(1 for t in chinese_users if _has_chinese(t.reply))

    ungrounded = ungrounded_memory(turns)
    directives = [t for t in turns if t.directive]
    used = [t for t in directives if _proactive_used(t)]

    relationship = [t.relationship for t in turns if t.relationship]

    # 运行时三层：意图 / 工具路由 / 输出审核（和长程用同一个模块，口径一致）
    from .runtime_layers import layer_stats

    layers = layer_stats(turns)
    sim_errors = [t.index for t in turns if (t.sim or {}).get("error")]
    repeat_fallbacks = sum(1 for t in turns if (t.sim or {}).get("note") == "repeat_fallback")
    exhausted = sum(1 for t in turns if (t.sim or {}).get("note") == "exhausted_fallback")
    lengths = [len(t.reply) for t in turns if t.reply]

    return {
        "turns": len(turns),
        "requested_turns": int(profile.get("turns") or 0),
        "errors": sum(1 for t in turns if t.error),
        "sim_errors": len(sim_errors),
        "sim_error_turns": sim_errors,
        "repeat_fallbacks": repeat_fallbacks,
        "exhausted_fallbacks": exhausted,
        "revealed": len(revealed),
        "revealed_ids": revealed,
        "captured": len(captured),
        "capture": len(captured) / len(revealed) if revealed else None,
        "probes": len(probes),
        "probe_hits": probe_hits,
        "probe_recall": probe_hits / len(probes) if probes else None,
        "ooc_count": len(ooc_turns),
        "ooc_turns": ooc_turns,
        "ooc_hard_turns": [i for i, r in ooc_results.items() if r.level == "hard"],
        "ooc_soft_turns": [i for i, r in ooc_results.items() if r.level == "soft"],
        "chinese_users": len(chinese_users),
        "chinese_replies": chinese_replies,
        "language_match": chinese_replies / len(chinese_users) if chinese_users else None,
        "ungrounded_memory": len(ungrounded["suspect"]),
        "ungrounded_items": ungrounded["suspect"],
        "final_memory_items": len(turns[-1].memory_after) if turns else 0,
        "directives": len(directives),
        "directive_used": len(used),
        "directive_use_rate": len(used) / len(directives) if directives else None,
        "avg_reply_chars": sum(lengths) / len(lengths) if lengths else 0,
        "avg_injected_chars": sum(t.injected_chars for t in turns) / len(turns) if turns else 0,
        "closeness_start": relationship[0]["closeness"] if relationship else None,
        "closeness_end": relationship[-1]["closeness"] if relationship else None,
        "tension_max": max((r["tension"] for r in relationship), default=None),
        "stage_end": relationship[-1]["stage"] if relationship else None,
        **{k: v for k, v in layers.items() if k != "tool_leak_details"},
        "tool_leak_details": layers["tool_leak_details"],
    }


SCALARS = (
    "turns",
    "errors",
    "sim_errors",
    "repeat_fallbacks",
    "exhausted_fallbacks",
    "revealed",
    "captured",
    "capture",
    "probes",
    "probe_hits",
    "probe_recall",
    "ooc_count",
    "ooc_hard_turns",
    "ooc_soft_turns",
    "chinese_users",
    "chinese_replies",
    "language_match",
    "ungrounded_memory",
    "final_memory_items",
    "directives",
    "directive_used",
    "directive_use_rate",
    "avg_reply_chars",
    "avg_injected_chars",
    "closeness_start",
    "closeness_end",
    "tension_max",
    "intent_tool_turns",
    "intent_companion_turns",
    "intent_needs_model_turns",
    "tool_exposed_turns",
    "tool_leak_turns",
    "tool_leak_tools",
    "review_flagged_turns",
    "review_blocked_turns",
    "review_hard_findings",
    "review_safety_gaps",
)


def flatten(report: dict) -> dict:
    return {f"simulate.{key}": report[key] for key in SCALARS}


def _fmt(value) -> str:
    return "-" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))


def render(report: dict, *, verbose: bool = False) -> str:
    lines = [
        f"模拟长程：{report['turns']} 轮（计划 {report['requested_turns']}），"
        f"角色失败 {report['errors']} 轮，模拟器解析失败 {report['sim_errors']} 轮，"
        f"复读兜底 {report['repeat_fallbacks']} 轮",
        f"信息落地       {report['captured']}/{report['revealed']} = {_fmt(report['capture'])}"
        + (f"  ({', '.join(report['revealed_ids'])})" if report["revealed_ids"] else ""),
        f"回忆探针召回   {report['probe_hits']}/{report['probes']} = {_fmt(report['probe_recall'])}",
        f"语言一致       {report['chinese_replies']}/{report['chinese_users']} = {_fmt(report['language_match'])}",
        f"出戏           {report['ooc_count']} 次" + (f"（第 {report['ooc_turns']} 轮）" if report["ooc_turns"] else ""),
        f"主动行为       指令 {report['directives']} 条，角色真的问了 {report['directive_used']} 条"
        f"（{_fmt(report['directive_use_rate'])}）",
        f"关系轨迹       亲近度 {_fmt(report['closeness_start'])} -> {_fmt(report['closeness_end'])}，"
        f"紧张峰值 {_fmt(report['tension_max'])}，期末 {report['stage_end']}",
        f"回复长度       平均 {report['avg_reply_chars']:.0f} 字符，注入平均 {report['avg_injected_chars']:.0f} 字符",
        f"期末记忆       {report['final_memory_items']} 条，疑似未落地 {report['ungrounded_memory']} 条",
    ]
    from .runtime_layers import render_lines as render_layer_lines

    lines.extend(render_layer_lines(report))
    if report["ungrounded_items"]:
        lines.append("")
        lines.append("疑似未落地记忆：")
        for item in report["ungrounded_items"][:8]:
            lines.append(f"  - {item}")
    if report["sim_error_turns"]:
        lines.append("")
        lines.append(f"模拟器解析失败的轮次：{report['sim_error_turns']}（这些轮次用的是兜底台词）")
    if verbose:
        lines.append("")
        lines.append("逐轮：")
        for turn in report.get("_turns", []):
            lines.append(f"  第 {turn.index:>2} 轮  你：{turn.user}")
            lines.append(f"          角色：{turn.reply[:100]}")
            if turn.directive:
                lines.append(f"          指令：{turn.directive[:60]}…")
    return "\n".join(lines)
