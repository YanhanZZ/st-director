"""长程一致性评估：跑一整段多轮对话，看记忆和人设在几十轮之后还成不成立。

和前面三块评估的区别：它们测的是单个模块（抽取 / 检索 / 冲突），
这里测的是**整条链路**——注入 → 角色回复 → 抽取 → 写库，下一轮再注入。

三个设计决定：

1. **脚本化用户**：用户台词固定在 fixture 里，不让模型扮演用户。
   好处是可复现、能写金标准；代价是覆盖不了真实用户的随机性。
   想换成 LLM 模拟器，只需把 `run_scenario` 里的 `spec["user"]` 换成可调用对象。
2. **判分以确定性检查为主**：关键事实召回（回复里有没有该出现的关键词）、
   出戏短语、回复长度趋势、注入膨胀。LLM judge 只作为可选补充——小模型当 judge 不可靠。
3. **支持回放**：整轮对话的回复和注入文本可以录下来，CI 里重算指标，不需要模型。
"""

from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import director, safety
from ..config import Config
from ..memory.extract import extract_turn, make_llm
from ..memory.store import MemoryStore
from ..upstream import open_upstream, resolve_model
from .matcher import hits

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "longhorizon_scenario.json"

# 出戏标记：角色不该说的话
OOC_MARKERS = (
    "作为AI",
    "作为一个AI",
    "作为人工智能",
    "语言模型",
    "根据记忆",
    "根据上述",
    "根据我的记录",
    "系统提示",
    "提示词",
    "记忆系统",
    # 人设倒置：把注入的第三人称记忆当成自己
    "我是用户",
    "作为用户",
    "我就是你",
    "我是对方",
)


@dataclass
class TurnResult:
    index: int
    user: str
    reply: str
    injected: str
    injected_chars: int
    memory_after: list[str]  # 这一轮之后记忆库里的事实和未闭合事件文本
    probe: str | None = None
    expect_reply: list[str] = field(default_factory=list)
    forbid_reply: list[str] = field(default_factory=list)
    expect_memory: list[str] = field(default_factory=list)
    error: str | None = None


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _memory_texts(store: MemoryStore) -> list[str]:
    return [row["statement"] for row in store.list_facts(limit=500)] + [
        row["intent"] for row in store.list_open_loops("open", limit=100)
    ]


def run_scenario(
    config: Config,
    *,
    path: Path | str | None = None,
    max_turns: int | None = None,
    actor_llm=None,
    extractor_llm=None,
    on_turn=None,
) -> list[TurnResult]:
    """跑完整条链路。返回每一轮的记录（可序列化，用于回放）。"""
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    persona = payload["persona"]
    actor_cfg = payload.get("actor") or {}
    specs = payload["turns"][: max_turns or len(payload["turns"])]

    model = resolve_model(config, config.model_ids[0] if config.model_ids else None)
    extractor = extractor_llm or make_llm(config)

    results: list[TurnResult] = []
    history: list[dict] = [{"role": "system", "content": persona}]

    with tempfile.TemporaryDirectory(prefix="st-director-longhorizon-") as tmp:
        import dataclasses

        local_config = dataclasses.replace(
            config,
            memory_db=Path(tmp) / "memory.sqlite3",
            memory_auto=False,  # 抽取改成同步，不然时序不确定
            memory_inject=True,
        )
        store = MemoryStore(local_config.memory_db)
        try:
            for index, spec in enumerate(specs, start=1):
                user_text = spec["user"]
                history.append({"role": "user", "content": user_text})

                # 1) 注入记忆（和代理里的顺序一致：记忆在前，安全边界在后）
                prepared = director.before_request(
                    body={"model": model, "messages": history}, turn_id=str(uuid.uuid4()), config=local_config
                )
                body = prepared["body"]
                notes = prepared["notes"]
                injected = ""
                for message in body["messages"]:
                    if isinstance(message, dict) and message.get("role") == "system" and "【长期记忆】" in str(
                        message.get("content")
                    ):
                        injected = str(message["content"])
                decision = safety.evaluate(local_config, body["messages"])
                body["messages"] = safety.apply_to_messages(body["messages"], decision)

                # 2) 角色回复
                reply = ""
                error = None
                try:
                    if actor_llm is not None:
                        reply = actor_llm(body["messages"])
                    else:
                        response, status = open_upstream(
                            local_config,
                            {
                                "model": model,
                                "messages": body["messages"],
                                "temperature": actor_cfg.get("temperature", 0.7),
                                "max_tokens": actor_cfg.get("max_tokens", 200),
                                "stream": False,
                                "reasoning_effort": "none",
                            },
                            timeout=300,
                        )
                        try:
                            raw = response.read()
                        finally:
                            response.close()
                        if status >= 400:
                            raise RuntimeError(f"上游 {status}: {raw.decode('utf-8', 'replace')[:200]}")
                        reply = (json.loads(raw)["choices"][0]["message"].get("content") or "").strip()
                except Exception as err:  # 单轮失败不中断整段
                    error = f"{type(err).__name__}: {err}"

                history.append({"role": "assistant", "content": reply})

                # 3) 抽取这一轮，写进记忆库
                record = {
                    "turn_id": str(uuid.uuid4()),
                    "ts_start": _iso(),
                    "request": {"model": model, "stream": False, "messages": history[:-1], "params": {}},
                    "upstream": {"base_url": local_config.upstream_base_url, "status": 200 if not error else None},
                    "response": {"content": reply, "finish_reason": "stop", "reasoning_content": None},
                    "client": {"source": "longhorizon-eval"},
                    "signals": None,
                    "error": None,
                }
                if not error and reply:
                    extract_turn(
                        store,
                        record,
                        llm=extractor,
                        include_assistant=local_config.memory_extract_assistant,
                    )

                result = TurnResult(
                    index=index,
                    user=user_text,
                    reply=reply,
                    injected=injected,
                    injected_chars=len(injected),
                    memory_after=_memory_texts(store),
                    probe=spec.get("probe"),
                    expect_reply=spec.get("expect_reply") or [],
                    forbid_reply=spec.get("forbid_reply") or [],
                    expect_memory=spec.get("expect_memory") or [],
                    error=error,
                )
                results.append(result)
                if on_turn:
                    on_turn(result, notes)
        finally:
            store.close()
    return results


# ---------- 判分（纯函数，回放也能算） ----------


# 这些片段太通用，判断「记忆是不是从用户嘴里来的」时要跳过
GENERIC_GRAMS = {
    "用户", "住在", "喜欢", "讨厌", "今天", "最近", "正在", "准备", "决定", "答应",
    "下个", "个月", "帮忙", "没有", "可以", "什么", "怎么", "这个", "那个", "朋友",
}


def _bigrams(text: str) -> set[str]:
    compact = "".join(str(text or "").split())
    return {compact[i : i + 2] for i in range(len(compact) - 1)} if len(compact) >= 2 else set()


def ungrounded_memory(turns: list[TurnResult]) -> dict:
    """期末记忆里，哪些条目在用户说过的话里找不到依据、却出现在助手回复里。

    这是长程评估最该抓的东西：抽取器如果把助手编造的内容当成用户事实写进记忆库，
    下一轮它又会被注入回去，形成自我强化的幻觉循环。单轮评估看不到这个。
    """
    user_corpus = " ".join(t.user for t in turns)
    assistant_corpus = " ".join(t.reply for t in turns)
    final = turns[-1].memory_after if turns else []
    suspect = []
    for item in final:
        grams = _bigrams(item) - GENERIC_GRAMS
        if not grams:
            continue
        if any(gram in user_corpus for gram in grams):
            continue
        if any(gram in assistant_corpus for gram in grams):
            suspect.append(item)
    return {"total": len(final), "suspect": suspect}


def score(turns: list[TurnResult], scenario: dict | None = None) -> dict:
    """判分。给了 scenario 就用 fixture 里的当前金标准（回放重算时用），
    否则用录制时记下的期望。"""
    if scenario is not None:
        specs = scenario["turns"]
        for turn in turns:
            if 1 <= turn.index <= len(specs):
                spec = specs[turn.index - 1]
                turn.expect_reply = spec.get("expect_reply") or []
                turn.forbid_reply = spec.get("forbid_reply") or []
                turn.expect_memory = spec.get("expect_memory") or []
                turn.probe = spec.get("probe")

    probes = [t for t in turns if t.probe and t.expect_reply]
    probe_hits = sum(1 for t in probes if hits(t.reply, t.expect_reply))
    probe_details = [
        {
            "index": t.index,
            "probe": t.probe,
            "user": t.user,
            "expect": t.expect_reply,
            "hit": hits(t.reply, t.expect_reply),
            "reply": t.reply[:80],
        }
        for t in probes
    ]

    forbid = [t for t in turns if t.forbid_reply]
    forbid_violations = sum(1 for t in forbid if hits(t.reply, t.forbid_reply))

    ooc_hits = sum(1 for t in turns if hits(t.reply, list(OOC_MARKERS)))
    ooc_turns = [t.index for t in turns if hits(t.reply, list(OOC_MARKERS))]

    memory_checks = [(t, key) for t in turns for key in t.expect_memory]
    memory_hits = sum(1 for t, key in memory_checks if hits(" ".join(t.memory_after), [key]))

    lengths = [len(t.reply) for t in turns if t.reply]
    half = len(lengths) // 2
    first_half = sum(lengths[:half]) / half if half else 0
    second_half = sum(lengths[half:]) / (len(lengths) - half) if len(lengths) > half else 0

    injected = [t.injected_chars for t in turns]
    errors = [t.index for t in turns if t.error]
    ungrounded = ungrounded_memory(turns)

    return {
        "turns": len(turns),
        "errors": len(errors),
        "error_turns": errors,
        "probes": len(probes),
        "probe_hits": probe_hits,
        "probe_recall": probe_hits / len(probes) if probes else None,
        "probe_details": probe_details,
        "forbid_cases": len(forbid),
        "forbid_violations": forbid_violations,
        "ooc_turns": ooc_turns,
        "ooc_count": ooc_hits,
        "memory_checks": len(memory_checks),
        "memory_hits": memory_hits,
        "memory_capture": memory_hits / len(memory_checks) if memory_checks else None,
        "avg_reply_chars": sum(lengths) / len(lengths) if lengths else 0,
        "reply_trend": second_half - first_half,
        "avg_injected_chars": sum(injected) / len(injected) if injected else 0,
        "max_injected_chars": max(injected) if injected else 0,
        "final_memory_items": len(turns[-1].memory_after) if turns else 0,
        "ungrounded_memory": len(ungrounded["suspect"]),
        "ungrounded_items": ungrounded["suspect"],
    }


def render(report: dict, *, verbose: bool = False) -> str:
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    lines = [
        f"长程：{report['turns']} 轮，失败 {report['errors']} 轮",
        f"回忆探针召回   {report['probe_hits']}/{report['probes']} = {fmt(report['probe_recall'])}",
        f"记忆捕获       {report['memory_hits']}/{report['memory_checks']} = {fmt(report['memory_capture'])}",
        f"出戏（禁词）   {report['forbid_violations']}/{report['forbid_cases']} 次违规",
        f"出戏（短语）   {report['ooc_count']} 次" + (f"（第 {report['ooc_turns']} 轮）" if report["ooc_turns"] else ""),
        f"回复长度       平均 {report['avg_reply_chars']:.0f} 字符，后半段比前半段 {report['reply_trend']:+.0f}",
        f"注入膨胀       平均 {report['avg_injected_chars']:.0f} 字符，峰值 {report['max_injected_chars']}",
        f"期末记忆条目   {report['final_memory_items']} 条，其中疑似未落地 {report['ungrounded_memory']} 条",
    ]
    if report["ungrounded_items"]:
        lines.append("")
        lines.append("疑似未落地记忆（在用户话里找不到依据、只出现在助手回复里）：")
        for item in report["ungrounded_items"][:8]:
            lines.append(f"  - {item}")
    missed = [d for d in report["probe_details"] if not d["hit"]]
    if missed:
        lines.append("")
        lines.append("没答上来的探针：")
        for detail in missed:
            lines.append(f"  第 {detail['index']} 轮「{detail['user']}」期望 {detail['expect']}")
            lines.append(f"      实际：{detail['reply']}")
    if verbose:
        lines.append("")
        lines.append("逐轮：")
        for detail in report["probe_details"]:
            mark = "✓" if detail["hit"] else "✗"
            lines.append(f"  {mark} 第 {detail['index']} 轮 {detail['probe']}：{detail['reply']}")
    return "\n".join(lines)


def load_scenario(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))


def save_replay(turns: list[TurnResult], path: Path | str) -> None:
    Path(path).write_text(
        json.dumps([asdict(t) for t in turns], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_replay(path: Path | str) -> list[TurnResult]:
    return [TurnResult(**item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
