"""检索评估：注入的文本里有没有该出现的记忆。

看的是 `render()` 的最终文本（模型真正看到的），而不是中间候选集——
预算裁剪掉的记忆也算没注入。
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..memory.retrieve import render, select
from ..memory.store import MemoryStore
from .matcher import hits

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_retrieval.json"


def _ts(now: datetime, days_ago: float) -> str:
    return (now - timedelta(days=days_ago)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _seed(store: MemoryStore, memory: dict, now: datetime) -> dict:
    """把 fixture 里的记忆写进库，返回各类 id。"""
    for fact in memory.get("facts") or []:
        store.add_facts(
            "seed",
            _ts(now, fact.get("days_ago", 0)),
            [
                {
                    "kind": fact["kind"],
                    "subject": fact["subject"],
                    "predicate": fact["predicate"],
                    "object": fact["object"],
                    "statement": fact.get("statement") or f"{fact['subject']}{fact['predicate']}{fact['object']}",
                    "confidence": fact.get("confidence", 0.9),
                }
            ],
        )
    for episode in memory.get("episodes") or []:
        store.add_episodes(
            "seed",
            _ts(now, episode.get("days_ago", 0)),
            [{"summary": episode["summary"], "actors": [], "valence": episode.get("valence", 0.0)}],
        )
    store.add_open_loops(
        "seed",
        _ts(now, 0),
        [
            {"subject": loop["subject"], "intent": loop["intent"], "due": loop.get("due")}
            for loop in memory.get("open_loops") or []
        ],
    )
    return {
        "open_loops": [loop["intent"] for loop in memory.get("open_loops") or []],
    }


def evaluate_queries(
    store: MemoryStore,
    queries: list[dict],
    now: datetime,
    params: dict,
    loop_intents: list[str],
    vector_map: dict | None = None,
    rerank_fn=None,
) -> dict:
    """在一份已经写好的记忆库上跑所有查询并算指标。扫参数时复用同一个库。

    `vector_map` 是录好的向量（CI 里回放，不调模型）：
    {"query": {("fact", id): 分数, ...}} —— 分数是**已经重标定到字面量纲**的。

    给了它就跑混合召回，不给就是纯字面——两条路径共用同一套打分逻辑。
    """
    expected_total = 0
    expected_hit = 0
    retrieval_items = 0
    useful_items = 0
    loop_missing = 0
    chars_total = 0
    core_items = 0
    details = []

    for query in queries:
        selection = select(
            store,
            query["query"],
            now=now,
            vector_scores=(vector_map or {}).get(query["query"]),
            embedding_weight=params.get("embedding_weight", 0.5),
            core_facts=params.get("core_facts", 3),
            top_k=params.get("top_k", 5),
            open_loops=params.get("open_loops", 3),
            half_life_days=params.get("half_life_days", 30.0),
            min_score=params.get("min_score", 0.15),
            weights=tuple(params.get("weights", (0.5, 0.3, 0.2))),
            profile_predicates=tuple(params.get("profile_predicates", ())),
            profile_facts=params.get("profile_facts", 5),
            adaptive_rag=bool(params.get("adaptive_rag", False)),
            graph_expand=bool(params.get("graph_expand", False)),
            graph_boost=float(params.get("graph_boost", 0.25)),
            rerank_fn=rerank_fn,
            rerank_top_n=int(params.get("rerank_top_n", 15)),
            rerank_weight=float(params.get("rerank_weight", 0.6)),
            rerank_min_score=float(params.get("rerank_min_score", 0.0)),
        )
        text = render(selection, max_chars=params.get("max_chars", 600)) or ""
        chars_total += len(text)
        expected = query.get("expect") or []
        missed = [key for key in expected if not hits(text, [key])]
        expected_total += len(expected)
        expected_hit += len(expected) - len(missed)

        # 噪声只看「检索驱动」的部分（相关事实 + 事件）；核心档案和未闭合事件是策略注入的
        driven = [*selection.relevant, *selection.episodes]
        retrieval_items += len(driven)
        useful_items += sum(1 for pick in driven if expected and hits(pick.text, expected))
        core_items += len(selection.core)

        for intent in loop_intents:
            if not hits(text, [intent]):
                loop_missing += 1
        details.append(
            {
                "id": query["id"],
                "query": query["query"],
                "expected": expected,
                "missed": missed,
                "chars": len(text),
            }
        )

    recall = expected_hit / expected_total if expected_total else None
    precision = useful_items / retrieval_items if retrieval_items else None
    if recall is None or precision is None or (recall + precision) == 0:
        f1 = None
    else:
        f1 = 2 * recall * precision / (recall + precision)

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
        "core_items": core_items,
        "open_loop_missing": loop_missing,
        "avg_chars": chars_total / len(queries) if queries else 0,
        "details": details,
    }


VECTOR_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_retrieval_vectors.json"


def _decode_vectors(raw: dict) -> dict:
    """解向量。fixture 用 base64(float16) 编码存——体积减半，余弦误差 0.00004。

    也认直接的列表格式（老的 fixture 那样录的）。
    """
    import base64
    import struct

    out: dict[str, list[float]] = {}
    for key, value in raw.items():
        if isinstance(value, str):
            blob = base64.b64decode(value)
            count = len(blob) // 2
            out[key] = list(struct.unpack(f"<{count}e", blob))
        elif isinstance(value, list):
            out[key] = [float(x) for x in value]
    return out


def build_vector_map(store: MemoryStore, payload: dict, now: datetime, queries: list[dict]) -> dict:
    """从录好的向量 fixture 构造「查询 -> {(kind, id): 分数}」。

    记忆和查询的向量都在 fixture 里（CI 不调模型）。这里做的是：
    算余弦 -> 重标定到字面量纲 -> 变成 select() 能用的分数表。

    **记忆 id 要和种子库里的一致**——所以要按 statement 文本反查 id。
    """
    vector_payload = payload.get("vectors")
    if not vector_payload:
        return {}

    from ..embedding import cosine
    from ..memory.retrieve import EPISODE_VECTOR_FLOOR, normalize_vector_score

    fact_vectors = _decode_vectors(vector_payload.get("facts") or {})
    episode_vectors = _decode_vectors(vector_payload.get("episodes") or {})
    query_vectors = _decode_vectors(vector_payload.get("queries") or {})

    # statement -> id（种子库里按文本反查）
    fact_ids: dict[str, int] = {}
    for row in store.list_facts(limit=10000, include_retracted=False):
        fact_ids.setdefault(row["statement"], row["id"])
    episode_ids: dict[str, int] = {}
    for row in store.list_episodes(limit=10000):
        episode_ids.setdefault(row["summary"], row["id"])

    out: dict[str, dict] = {}
    for query in queries:
        text = query["query"]
        qvec = query_vectors.get(text)
        if not qvec:
            continue
        scores: dict[tuple[str, int], float] = {}
        for statement, vector in fact_vectors.items():
            fid = fact_ids.get(statement)
            if fid is not None:
                scores[("fact", fid)] = normalize_vector_score(cosine(qvec, vector))
        for summary, vector in episode_vectors.items():
            eid = episode_ids.get(summary)
            if eid is None:
                continue
            raw = cosine(qvec, vector)
            # 事件卡片的门槛：挡住「句式像、内容不像」的
            if raw < EPISODE_VECTOR_FLOOR:
                continue
            scores[("episode", eid)] = normalize_vector_score(raw)
        if scores:
            out[text] = scores
    return out


def run_retrieval(path: Path | str | None = None, params: dict | None = None) -> dict:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    now = datetime.fromisoformat(payload["now"].replace("Z", "+00:00"))
    effective = {**(payload.get("params") or {}), **(params or {})}

    with tempfile.TemporaryDirectory(prefix="st-director-eval-retrieval-") as tmp:
        store = MemoryStore(Path(tmp) / "memory.sqlite3")
        try:
            seeded = _seed(store, payload["memory"], now)
            vector_map = {}
            if effective.get("use_vectors"):
                vector_payload = json.loads(VECTOR_FIXTURE.read_text(encoding="utf-8"))
                vector_map = build_vector_map(store, {"vectors": vector_payload}, now, payload["queries"])
            report = evaluate_queries(
                store, payload["queries"], now, effective, seeded["open_loops"], vector_map
            )
            report["use_vectors"] = bool(effective.get("use_vectors"))
            return report
        finally:
            store.close()


def render_retrieval(report: dict) -> str:
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    lines = [
        f"检索：{report['queries']} 个查询",
        f"召回       {report['expected_hit']}/{report['expected_total']} = {fmt(report['recall'])}",
        f"精度       {report['useful_items']}/{report['retrieval_items']} = {fmt(report['precision'])}"
        f"   F1 {fmt(report['f1'])}",
        f"未闭合事件漏注入 {report['open_loop_missing']} 次（应该为 0）",
        f"核心档案   {report['core_items']} 条    平均注入 {report['avg_chars']:.0f} 字符",
    ]
    missed = [d for d in report["details"] if d["missed"]]
    if missed:
        lines.append("")
        lines.append("漏掉的：")
        for detail in missed:
            lines.append(f"  {detail['id']} 「{detail['query']}」-> {detail['missed']}")
    return "\n".join(lines)
