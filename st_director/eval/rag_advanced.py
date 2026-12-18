"""RAG 进阶专项评估：量化 Adaptive RAG / 指代补全 / 1-Hop 实体图扩展的真实收益与防幻觉边界。

纯离线、确定性、零 LLM 调用，用于指导哪些 RAG 进阶能力值得开启以及防止回归。
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..memory.retrieve import contextualize_query, render, select
from ..memory.store import MemoryStore
from .matcher import hits
from .retrieval import _seed

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_rag_advanced.json"
)


def _eval_config(
    store: MemoryStore,
    queries: list[dict],
    now: datetime,
    params: dict,
    loop_intents: list[str],
    *,
    adaptive_rag: bool,
    contextual_query: bool,
    graph_expand: bool,
) -> dict:
    expected_total = 0
    expected_hit = 0
    forbid_total = 0
    forbid_hits = 0
    retrieval_items = 0
    useful_items = 0
    loop_missing = 0
    chars_total = 0
    greeting_total = 0
    greeting_skipped = 0
    greeting_chars = 0
    by_category: dict[str, dict] = {}
    details: list[dict] = []

    for q in queries:
        cat = str(q.get("category") or "other")
        bucket = by_category.setdefault(
            cat,
            {
                "queries": 0,
                "expected_total": 0,
                "expected_hit": 0,
                "forbid_hits": 0,
                "skipped": 0,
                "chars": 0,
            },
        )
        bucket["queries"] += 1

        raw_query = str(q["query"])
        if contextual_query and q.get("history"):
            messages = [*q["history"], {"role": "user", "content": raw_query}]
            effective_query = contextualize_query(messages)
        else:
            effective_query = raw_query

        sel = select(
            store,
            effective_query,
            now=now,
            core_facts=params.get("core_facts", 3),
            top_k=params.get("top_k", 5),
            open_loops=params.get("open_loops", 3),
            half_life_days=params.get("half_life_days", 30.0),
            min_score=params.get("min_score", 0.35),
            weights=tuple(params.get("weights", (0.7, 0.2, 0.1))),
            profile_predicates=tuple(params.get("profile_predicates", ())),
            profile_facts=params.get("profile_facts", 3),
            adaptive_rag=adaptive_rag,
            graph_expand=graph_expand,
            graph_boost=float(params.get("graph_boost", 0.25)),
        )
        text = render(sel, max_chars=params.get("max_chars", 650)) or ""
        chars_total += len(text)
        bucket["chars"] += len(text)

        if sel.adaptive_skipped:
            bucket["skipped"] += 1
        if q.get("expect_skip"):
            greeting_total += 1
            greeting_chars += len(text)
            if sel.adaptive_skipped:
                greeting_skipped += 1

        expected = q.get("expect") or []
        missed = [k for k in expected if not hits(text, [k])]
        expected_total += len(expected)
        expected_hit += len(expected) - len(missed)
        bucket["expected_total"] += len(expected)
        bucket["expected_hit"] += len(expected) - len(missed)

        forbid = q.get("forbid") or []
        bad = [k for k in forbid if hits(text, [k])]
        forbid_total += len(forbid)
        forbid_hits += len(bad)
        bucket["forbid_hits"] += len(bad)

        driven = [*sel.relevant, *sel.episodes]
        retrieval_items += len(driven)
        useful_items += sum(1 for p in driven if expected and hits(p.text, expected))

        for intent in loop_intents:
            if not hits(text, [intent]):
                loop_missing += 1

        details.append(
            {
                "id": q["id"],
                "category": cat,
                "query": raw_query,
                "effective_query": effective_query,
                "expected": expected,
                "missed": missed,
                "forbid_hit": bad,
                "adaptive_skipped": sel.adaptive_skipped,
                "graph_hits": sel.graph_hits,
                "chars": len(text),
            }
        )

    recall = expected_hit / expected_total if expected_total else 1.0
    precision = useful_items / retrieval_items if retrieval_items else 1.0
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0

    for cat, bucket in by_category.items():
        et = bucket["expected_total"]
        bucket["recall"] = bucket["expected_hit"] / et if et else None
        bucket["avg_chars"] = bucket["chars"] / bucket["queries"] if bucket["queries"] else 0.0

    return {
        "queries": len(queries),
        "expected_total": expected_total,
        "expected_hit": expected_hit,
        "recall": recall,
        "retrieval_items": retrieval_items,
        "useful_items": useful_items,
        "noise_items": retrieval_items - useful_items,
        "precision": precision,
        "f1": f1,
        "forbid_total": forbid_total,
        "forbid_hits": forbid_hits,
        "open_loop_missing": loop_missing,
        "avg_chars": chars_total / len(queries) if queries else 0.0,
        "greeting_skip_rate": greeting_skipped / greeting_total if greeting_total else 0.0,
        "greeting_avg_chars": greeting_chars / greeting_total if greeting_total else 0.0,
        "by_category": by_category,
        "details": details,
    }


def run_rag_advanced(path: Path | str | None = None) -> dict:
    """运行 5 组消融对照：baseline / +adaptive / +contextual / +graph / +all。"""
    fixture = Path(path) if path else DEFAULT_FIXTURE
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(payload["now"].replace("Z", "+00:00")).astimezone(timezone.utc)
    params = payload.get("params") or {}
    queries = payload.get("queries") or []

    configs = (
        ("baseline", False, False, False),
        ("+adaptive", True, False, False),
        ("+contextual", False, True, False),
        ("+graph", False, False, True),
        ("+all", True, True, True),
    )

    with tempfile.TemporaryDirectory() as tmp:
        with MemoryStore(Path(tmp) / "rag_adv.sqlite3") as store:
            seeded = _seed(store, payload.get("memory") or {}, now)
            runs = {
                name: _eval_config(
                    store,
                    queries,
                    now,
                    params,
                    seeded["open_loops"],
                    adaptive_rag=adapt,
                    contextual_query=ctx,
                    graph_expand=graph,
                )
                for name, adapt, ctx, graph in configs
            }

    return {
        "fixture": str(fixture),
        "queries": len(queries),
        "runs": runs,
    }


def flatten_rag_advanced(report: dict) -> dict[str, float | int]:
    flat: dict[str, float | int] = {"rag_advanced.queries": report["queries"]}
    for name in ("baseline", "+all"):
        run = report["runs"][name]
        prefix = f"rag_advanced.{name.lstrip('+')}"
        for key in (
            "expected_hit",
            "expected_total",
            "recall",
            "precision",
            "f1",
            "noise_items",
            "forbid_hits",
            "open_loop_missing",
            "greeting_skip_rate",
        ):
            flat[f"{prefix}.{key}"] = run[key]
    return flat


def render_rag_advanced(report: dict) -> str:
    lines = [
        f"== RAG 进阶消融评估（{report['queries']} 个查询）==",
        f"{'配置':<14} {'召回':<14} {'精度':<8} {'F1':<7} {'寒暄跳过':<9} {'违禁命中':<8} {'均字符':<6}",
    ]
    for name in ("baseline", "+adaptive", "+contextual", "+graph", "+all"):
        r = report["runs"][name]
        rec_s = f"{r['expected_hit']}/{r['expected_total']}={r['recall']:.2f}"
        lines.append(
            f"{name:<14} {rec_s:<14} {r['precision']:<8.2f} {r['f1']:<7.2f} "
            f"{r['greeting_skip_rate']:<9.0%} {r['forbid_hits']:<8} {r['avg_chars']:<6.0f}"
        )

    lines.append("\n分类召回对比（baseline -> +all）：")
    base_cats = report["runs"]["baseline"]["by_category"]
    all_cats = report["runs"]["+all"]["by_category"]
    for cat in ("adaptive_greeting", "contextual_followup", "graph_hop", "control"):
        if cat not in base_cats:
            continue
        b, a = base_cats[cat], all_cats[cat]
        if b["expected_total"]:
            lines.append(
                f"  {cat:<20} {b['expected_hit']}/{b['expected_total']} ({b['recall']:.2f}) -> "
                f"{a['expected_hit']}/{a['expected_total']} ({a['recall']:.2f})"
            )
        else:
            lines.append(
                f"  {cat:<20} 跳过 {b['skipped']}/{b['queries']} -> {a['skipped']}/{a['queries']}，"
                f"均字符 {b['avg_chars']:.0f} -> {a['avg_chars']:.0f}"
            )
    return "\n".join(lines)
