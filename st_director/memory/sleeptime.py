"""Sleep-Time Compute（空闲期后台反思与预编译记忆卡，Letta / UC Berkeley 范式）。

把原本挤在用户对话热路径里的多源记忆拼接与整理，转移到对话空闲窗口离线完成：
1. **自动规则整理**：空闲期周期性执行零模型 `consolidate --mode rule`，持续清理重复与历史噪声；
2. **预编译核心记忆简报（Compiled Memory Card）**：把散落的活跃事实、近期高显著事件、
   双时态历史演进与关系状态离线凝练成一张 ~200–320 字的紧凑简报缓存进 SQLite；
3. **热路径 0ms 稳定注入**：对话时直接按主键读取缓存卡片（内容仅在记忆指纹变化时更新，
   天然契合 KV-Cache 前缀稳定，同时减轻 4B 小模型阅读碎片列表的负担）。

支持 `rule`（零模型确定性编译，默认）与 `llm`（本地小模型反思编译，失败自动回退 `rule`）两种模式。
"""

from __future__ import annotations

import json
import re
from datetime import date

from ..upstream import open_structured_upstream, open_upstream, resolve_model
from .consolidate import run_consolidate
from .extract import clip
from .retrieve import is_stale_open_loop
from .store import DEFAULT_SCOPE, MemoryStore, normalize, normalize_scope

CARD_HEADER = (
    "【核心记忆简报】以下是后台预先整理好的关于**对方**的稳定画像、近期脉络与变化，"
    "不是关于你自己的设定。请自然融入对话，不要逐条复述或提及「简报/记忆」。"
)

_DEFAULT_PROFILE_PREDS = ("职业", "城市", "所在城市", "居住地", "年龄", "家人", "宠物", "学历", "名字", "身份")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_META_LEAK_RE = re.compile(r"(?:作为\s*AI|语言模型|根据(?:以上|上述|提供的)(?:记忆|资料|信息))", re.IGNORECASE)

SLEEPTIME_SYSTEM_PROMPT = """你是离线记忆反思编译器（Sleep-Time Memory Compiler）。
请将下面关于「对方（用户）」的零散记忆素材，凝练成一段紧凑、自然、第三人称视角的中文核心记忆简报。

严格要求：
1. 只陈述素材里明确出现的事实、偏好、近期事件、历史变化与关系阶段，绝不编造任何新信息；
2. 控制在 {max_chars} 字以内，分 2~4 条简洁短句，去掉重复和废话；
3. 如有「曾为 X，现为 Y」的历史演进，用一句简明交代过去与现状；
4. 直接输出简报正文，不要标题、不要解释、不要说「根据以上信息」。"""


def _clip_sentence(text: str, limit: int) -> str:
    cleaned = normalize(text)
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[: max(20, limit - 1)]
    for sep in ("。", "；", "\n", "，"):
        idx = cut.rfind(sep)
        if idx >= limit * 0.55:
            return cut[: idx + 1].rstrip()
    return cut.rstrip("，、；： ") + "…"


def compile_card_rule(
    store: MemoryStore,
    *,
    scope: str = "",
    strict_scope: bool = False,
    profile_predicates: tuple[str, ...] = _DEFAULT_PROFILE_PREDS,
    max_chars: int = 320,
    max_loop_stale_days: int = 0,
    today: date | None = None,
) -> tuple[str, dict]:
    """零模型确定性编译核心记忆简报，返回 `(card_text, counts)`。"""
    query_scope = scope if scope and scope != "*" else ""
    facts = store.list_facts(limit=120, include_retracted=False, scope=query_scope, strict_scope=strict_scope)
    episodes = store.list_episodes(limit=40, scope=query_scope)
    raw_loops = store.list_open_loops("open", limit=20 if max_loop_stale_days > 0 else 10, scope=query_scope)
    if max_loop_stale_days > 0:
        ref_day = today or date.today()
        loops = [l for l in raw_loops if not is_stale_open_loop(l, ref_day, max_loop_stale_days)][:10]
    else:
        loops = raw_loops[:10]
    superseded = store.list_superseded_facts(limit=10, scope=query_scope, strict_scope=strict_scope)
    rel = store.get_relationship(scope=query_scope or DEFAULT_SCOPE)

    counts = {
        "facts_count": len(facts),
        "episodes_count": len(episodes),
        "loops_count": len(loops),
        "history_count": len(superseded),
    }
    if not facts and not episodes and not loops and not superseded:
        return "", counts

    # 每个 (subject, predicate) 仅留最新活跃事实，避免卡片啰嗦
    newest: dict[tuple[str, str], dict] = {}
    for row in facts:
        key = (str(row["subject"]), str(row["predicate"]))
        cur = newest.get(key)
        if cur is None or str(row["turn_ts"]) > str(cur["turn_ts"]):
            newest[key] = row
    dedup_facts = sorted(newest.values(), key=lambda r: str(r["turn_ts"]), reverse=True)

    profile_items: list[str] = []
    pref_items: list[str] = []
    other_items: list[str] = []
    for row in dedup_facts:
        stmt = normalize(row.get("statement"))
        if not stmt:
            continue
        pred = str(row.get("predicate") or "")
        kind = str(row.get("kind") or "")
        if kind in ("user_fact", "user_preference") and any(k and k in pred for k in profile_predicates):
            profile_items.append(stmt)
        elif kind == "user_preference":
            pref_items.append(stmt)
        else:
            other_items.append(stmt)

    # 近期事件：优先有情绪显著度与较近的，最多 3 条
    ranked_eps = sorted(
        episodes,
        key=lambda e: (1 if abs(float(e.get("valence") or 0.0)) >= 0.25 else 0, str(e.get("turn_ts") or ""), int(e["id"])),
        reverse=True,
    )
    ep_items = [clip(normalize(e.get("summary")), 36) for e in ranked_eps[:3] if normalize(e.get("summary"))]

    # 双时态历史演进：最多 2 条
    evo_items: list[str] = []
    for row in superseded[:2]:
        old_obj = normalize(row.get("object"))
        new_obj = normalize(row.get("superseded_object"))
        pred = normalize(row.get("predicate"))
        if pred and old_obj and new_obj and old_obj != new_obj:
            evo_items.append(f"{pred}曾为{old_obj}（现为{new_obj}）")
        elif normalize(row.get("statement")):
            evo_items.append(f"曾{normalize(row.get('statement'))}")

    lines: list[str] = []
    if profile_items:
        lines.append("画像：" + "；".join(profile_items[:5]) + "。")
    if pref_items:
        lines.append("偏好：" + "；".join(pref_items[:4]) + "。")
    if other_items and len(lines) < 3:
        lines.append("要点：" + "；".join(other_items[:3]) + "。")
    if evo_items:
        lines.append("变化：" + "；".join(evo_items) + "。")
    if ep_items:
        lines.append("近况：" + "；".join(ep_items) + "。")
    if loops:
        loop_bits = [
            f"{normalize(l['intent'])}{('(' + l['due'] + ')') if l.get('due') else ''}"
            for l in loops[:3]
        ]
        lines.append("待跟进：" + "；".join(loop_bits) + "。")
    if int(rel.get("turns") or 0) > 0 and rel.get("stage"):
        lines.append(f"关系阶段：{rel['stage']}（已互动 {int(rel['turns'])} 轮）。")

    budget = max(120, int(max_chars or 320))
    while lines and len("\n".join(lines)) > budget and len(lines) > 1:
        lines.pop()
    text = _clip_sentence("\n".join(lines), budget)
    return text, counts


def make_sleeptime_llm(config, *, model: str = ""):
    """构造 Sleep-Time 反思模型调用器（离线空闲运行，不阻塞热路径）。"""
    requested = (
        model
        or getattr(config, "sleeptime_model", "")
        or getattr(config, "memory_model", "")
        or (config.model_ids[0] if getattr(config, "model_ids", None) else None)
    )
    resolved = resolve_model(config, requested)

    def call(messages: list[dict]) -> str:
        body = {
            "model": resolved,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 280,
            "stream": False,
        }
        resp, status = open_structured_upstream(
            config,
            body,
            reasoning_effort=getattr(config, "memory_reasoning_effort", "none"),
            json_mode=False,
            disable_thinking=bool(getattr(config, "memory_disable_thinking", False)),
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
            raise RuntimeError(f"上游 {status}: {raw.decode('utf-8', 'replace')[:200]}")
        obj = json.loads(raw.decode("utf-8"))
        choices = obj.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content") or ""
        if not content.strip():
            raise RuntimeError("上游返回空正文")
        return content

    return call


def compile_card_llm(
    config,
    store: MemoryStore,
    *,
    scope: str = "",
    strict_scope: bool = False,
    profile_predicates: tuple[str, ...] = _DEFAULT_PROFILE_PREDS,
    max_chars: int = 320,
    max_loop_stale_days: int = 0,
    llm=None,
) -> tuple[str, dict, str]:
    """用本地小模型把结构化记忆素材凝练成自然简报；失败或输出不合格时自动回退 rule 模式。"""
    rule_text, counts = compile_card_rule(
        store,
        scope=scope,
        strict_scope=strict_scope,
        profile_predicates=profile_predicates,
        max_chars=max(max_chars, 500),
        max_loop_stale_days=max_loop_stale_days,
    )
    if not rule_text:
        return "", counts, "empty"

    budget = max(120, int(max_chars or 320))
    caller = llm or make_sleeptime_llm(config)
    messages = [
        {"role": "system", "content": SLEEPTIME_SYSTEM_PROMPT.format(max_chars=budget)},
        {"role": "user", "content": f"记忆素材：\n{rule_text}"},
    ]
    try:
        raw = caller(messages)
        cleaned = _THINK_BLOCK_RE.sub("", str(raw or "")).strip()
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
        if len(cleaned) >= 12 and not _META_LEAK_RE.search(cleaned):
            return _clip_sentence(cleaned, budget), counts, "llm"
    except Exception:
        pass
    # 兜底：无条件回退到零延迟 rule 卡片，绝不阻塞
    return _clip_sentence(rule_text, budget), counts, "rule_fallback"


def render_compiled_card(card: dict | None, *, max_chars: int = 420) -> str | None:
    """将 SQLite 里的预编译记忆卡渲染为可直接注入的 system 消息。"""
    if not isinstance(card, dict):
        return None
    body = str(card.get("card_text") or "").strip()
    if not body:
        return None
    text = f"{CARD_HEADER}\n{body}"
    if len(text) > max_chars:
        text = _clip_sentence(text, max_chars)
    return text


def run_sleeptime_cycle(
    config,
    store: MemoryStore,
    *,
    scope: str = "",
    use_llm: bool | None = None,
    llm=None,
    run_consolidate_rule: bool = True,
    force: bool = False,
    max_chars: int | None = None,
    should_continue=None,
) -> dict:
    """执行一轮 Sleep-Time 空闲整理与记忆卡预编译。

    - 支持 `should_continue()` 中途让路，前台对话进来立即停止不抢 GPU；
    - 通过 `memory_fingerprint()` 指纹校验实现幂等跳过：记忆库无变动时零模型调用、零写盘。
    """
    can_continue = should_continue or (lambda: True)
    want_llm = bool(getattr(config, "sleeptime_use_llm", False)) if use_llm is None else bool(use_llm)
    strict_scope = bool(getattr(config, "memory_scope_strict", False))
    card_budget = int(max_chars or getattr(config, "sleeptime_card_max_chars", 320) or 320)
    max_loop_stale_days = int(getattr(config, "memory_open_loop_max_stale_days", 0) or 0)
    raw_preds = getattr(config, "memory_profile_predicates", "") or ""
    profile_preds = tuple(k.strip() for k in raw_preds.split(",") if k.strip()) or _DEFAULT_PROFILE_PREDS

    consolidated_actions = 0
    if run_consolidate_rule and can_continue():
        report = run_consolidate(
            store,
            mode="rule",
            dry_run=False,
            scope=scope,
            max_actions=int(getattr(config, "memory_consolidate_max_actions", 10) or 10),
            stale_days=int(getattr(config, "memory_consolidate_stale_days", 14) or 14),
        )
        consolidated_actions = sum(1 for a in report.actions if a.applied)

    if scope and scope != "*":
        target_scopes = [normalize_scope(scope)]
    else:
        target_scopes = store.list_active_scopes() or [DEFAULT_SCOPE]

    cards_updated = 0
    cards_skipped = 0
    compiled_results: list[dict] = []

    for sc in target_scopes:
        if not can_continue():
            break
        query_scope = "" if sc == DEFAULT_SCOPE else sc
        fp = store.memory_fingerprint(scope=query_scope, strict_scope=strict_scope)
        existing = store.get_compiled_card(sc)

        if (
            not force
            and existing is not None
            and existing.get("source_hash") == fp
            and (not want_llm or existing.get("mode") == "llm")
        ):
            cards_skipped += 1
            compiled_results.append(
                {
                    "scope": sc,
                    "status": "unchanged",
                    "mode": existing.get("mode"),
                    "chars": len(existing.get("card_text") or ""),
                }
            )
            continue

        if want_llm:
            card_text, counts, mode_used = compile_card_llm(
                config,
                store,
                scope=query_scope,
                strict_scope=strict_scope,
                profile_predicates=profile_preds,
                max_chars=card_budget,
                max_loop_stale_days=max_loop_stale_days,
                llm=llm,
            )
        else:
            card_text, counts = compile_card_rule(
                store,
                scope=query_scope,
                strict_scope=strict_scope,
                profile_predicates=profile_preds,
                max_chars=card_budget,
                max_loop_stale_days=max_loop_stale_days,
            )
            mode_used = "rule" if card_text else "empty"

        if not card_text:
            if existing is not None:
                store.delete_compiled_card(sc)
            cards_skipped += 1
            compiled_results.append({"scope": sc, "status": "empty", "mode": mode_used, "chars": 0})
            continue

        store.save_compiled_card(
            sc,
            card_text,
            fp,
            mode=mode_used,
            facts_count=counts["facts_count"],
            episodes_count=counts["episodes_count"],
            loops_count=counts["loops_count"],
        )
        cards_updated += 1
        compiled_results.append(
            {
                "scope": sc,
                "status": "updated",
                "mode": mode_used,
                "chars": len(card_text),
                "card_text": card_text,
            }
        )

    return {
        "consolidated_actions": consolidated_actions,
        "scopes_checked": len(compiled_results),
        "cards_updated": cards_updated,
        "cards_skipped": cards_skipped,
        "cards": compiled_results,
    }
