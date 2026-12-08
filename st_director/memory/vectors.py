"""给存量记忆补向量。

为什么需要这个入口：向量化是**入库时**做的，但记忆库在这之前就有一批存量记忆
（还有导入的、迁移来的）。它们没有向量，混合召回对它们就等于没开。

所以要能单独跑一遍，把缺的补上。幂等——已经有向量的跳过。

也负责换模型后的重算：模型名记在向量表里，换了模型就等于全部没有向量，
这时用 `--model` 指定新模型重算一遍就行。
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..config import Config
from ..embedding import embed_texts, save_vector, vector_count
from .store import MemoryStore


def backfill_vectors(config: Config, *, model: str | None = None, dry_run: bool = False) -> dict:
    """给没有向量的记忆补上向量。

    返回统计：算了多少条、跳过多少条、失败原因。
    """
    name = model or getattr(config, "embedding_model", "") or ""
    if not name:
        return {"ok": False, "error": "没有指定 embedding 模型"}

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    with MemoryStore(config.memory_db) as store:
        existing = {
            (row["kind"], row["ref_id"])
            for row in store.conn.execute(
                "SELECT kind, ref_id FROM embeddings WHERE model=?", (name,)
            ).fetchall()
        }
        facts = store.list_facts(limit=100000, include_retracted=False)
        episodes = store.list_episodes(limit=100000)

        pending: list[tuple[str, int, str]] = []
        for row in facts:
            if ("fact", row["id"]) not in existing:
                pending.append(("fact", row["id"], row["statement"]))
        for row in episodes:
            if ("episode", row["id"]) not in existing:
                pending.append(("episode", row["id"], row["summary"]))

        skipped = len(existing)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "model": name,
                "pending": len(pending),
                "skipped": skipped,
                "samples": [text for _, _, text in pending[:5]],
            }
        if not pending:
            return {
                "ok": True,
                "model": name,
                "computed": 0,
                "skipped": skipped,
                "total": vector_count(store, name),
            }

        try:
            vectors = embed_texts(config, [text for _, _, text in pending], model=name)
        except Exception as err:
            return {"ok": False, "error": f"{type(err).__name__}: {err}", "pending": len(pending)}

        for (kind, ref_id, _), vector in zip(pending, vectors):
            save_vector(store, kind, ref_id, name, vector, now_iso)
        store.conn.commit()

        return {
            "ok": True,
            "model": name,
            "computed": len(pending),
            "skipped": skipped,
            "total": vector_count(store, name),
        }
