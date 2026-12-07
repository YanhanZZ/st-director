"""检索参数扫描：固定记忆库和查询，扫一遍参数组合，看召回 / 精度 / F1。

注意区分两类东西：
- 「策略注入」的部分（核心档案、未闭合事件）由 core_facts / open_loops 决定
- 「检索驱动」的部分（相关事实 + 事件）才是 min_score / top_k / weights 真正影响的

指标只看后者算精度，召回则看最终注入文本里有没有该出现的关键词。
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from itertools import product
from pathlib import Path

from ..memory.store import MemoryStore
from .retrieval import DEFAULT_FIXTURE, _seed, evaluate_queries

DEFAULT_GRID = {
    "weights": [(0.5, 0.3, 0.2), (0.3, 0.4, 0.3), (0.2, 0.5, 0.3), (0.7, 0.2, 0.1)],
    "min_score": [0.15, 0.25, 0.35, 0.45],
    "top_k": [3, 5, 8],
    "open_loops": [4, 6],
    "core_facts": [2, 3, 5],
    "profile_facts": [3, 5, 8],
    "half_life_days": [30.0],
}


def sweep(path: Path | str | None = None, grid: dict | None = None) -> list[dict]:
    payload = json.loads(Path(path or DEFAULT_FIXTURE).read_text(encoding="utf-8"))
    now = datetime.fromisoformat(payload["now"].replace("Z", "+00:00"))
    base = payload.get("params") or {}
    keys = list((grid or DEFAULT_GRID).keys())
    values = [(grid or DEFAULT_GRID)[key] for key in keys]

    results = []
    with tempfile.TemporaryDirectory(prefix="st-director-eval-sweep-") as tmp:
        store = MemoryStore(Path(tmp) / "memory.sqlite3")
        try:
            seeded = _seed(store, payload["memory"], now)
            for combo in product(*values):
                params = {**base, **dict(zip(keys, combo))}
                metrics = evaluate_queries(store, payload["queries"], now, params, seeded["open_loops"])
                results.append({**dict(zip(keys, combo)), **metrics})
        finally:
            store.close()
    return results


def best(results: list[dict], min_recall: float = 0.0) -> dict | None:
    """召回不低于 min_recall 的组合里，F1 最高的那个。"""
    eligible = [r for r in results if (r["recall"] or 0) >= min_recall]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["f1"] or 0, -(r["noise_items"])))


def render_sweep(results: list[dict], top: int = 12) -> str:
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    ranked = sorted(results, key=lambda r: (r["f1"] or 0), reverse=True)[:top]
    lines = [f"共 {len(results)} 组参数，按 F1 排序前 {len(ranked)}：", ""]
    header = (
        f"{'权重(相关/时间/显著)':<20}{'min':>6}{'topK':>6}{'loops':>7}{'core':>6}{'prof':>6}"
        f"{'召回':>7}{'精度':>7}{'F1':>7}{'噪声':>6}{'漏注入':>7}{'字符':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for item in ranked:
        weights = "/".join(f"{w:g}" for w in item["weights"])
        lines.append(
            f"{weights:<20}{item['min_score']:>6.2f}{item['top_k']:>6}{item['open_loops']:>7}"
            f"{item['core_facts']:>6}{item.get('profile_facts', 0):>6}"
            f"{fmt(item['recall']):>7}{fmt(item['precision']):>7}{fmt(item['f1']):>7}"
            f"{item['noise_items']:>6}{item['open_loop_missing']:>7}{item['avg_chars']:>7.0f}"
        )
    return "\n".join(lines)
