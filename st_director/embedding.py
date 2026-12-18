"""向量化：把记忆变成向量，让检索能抓到语义关联。

## 为什么需要

字面匹配（字符二元组 IDF 加权 Jaccard）抓不到语义关联。评估集里三个漏网的例子：

| 查询 | 该召回 | 为什么字面抓不到 |
|---|---|---|
| 「最近睡不好」 | 「用户说失眠了」 | 睡 ≠ 失眠 |
| 「我工作上出了点问题」 | 「用户说和老板吵架了」 | 「工作」vs「老板」零字面重合 |
| 「有什么好吃的推荐」 | 「用户说学会了一道新菜」 | 「推荐」vs「新菜」 |

实测（bge-m3，facts + episodes 一起向量化）：召回 0.81 → **0.90**，三个漏检全部解掉。

## 架构上的关键取舍

**查询向量每轮算，记忆向量提前算好存起来。**

实测延迟：单条 embedding 49ms，批量 36 条 1.3s。

- 每轮检索只需要算**一条**（用户这句话）→ 49ms，可以接受
- 但如果每次检索都把全部记忆重新向量化 → 1.3s，而且本地只有一个 GPU，
  会挤掉用户的下一句话

所以记忆的向量**入库时算一次、存进 SQLite**，检索时只算查询向量。

## 零依赖

项目是纯标准库，没有 numpy。所以：
- 向量用 `struct.pack` 打包成 float32 blob 存进 SQLite
- 余弦相似度用纯 Python 算——几百条记忆、1024 维，一次检索几毫秒
- 向量维度会变（换模型），所以表里记 `model`，维度对不上就当作没有向量

## 失败怎么办

embedding 模型不可用（没装、没起来、离线）时，**检索退回纯字面**——
和现在完全一样，不会因为向量功能挂了而整个记忆注入失效。

这一点很重要：向量是增强，不是依赖。
"""

from __future__ import annotations

import json
import math
import struct
import threading
import urllib.error
import urllib.request
from pathlib import Path

from .config import Config
from .upstream import urlopen_smart

# 向量存进 SQLite 的表
VECTOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,      -- fact | episode
    ref_id      INTEGER NOT NULL,   -- 对应 facts.id / episodes.id
    model       TEXT NOT NULL,      -- 用的哪个 embedding 模型
    dim         INTEGER NOT NULL,   -- 向量维度
    vec         BLOB NOT NULL,     -- float32 打包的向量
    created_at  TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_embedding_ref ON embeddings (kind, ref_id, model);
"""

DEFAULT_MODEL = "bge-m3"


# ---------- 向量存取 ----------


def pack(vector: list[float]) -> bytes:
    """打包成 float32 blob。

    float32 而不是 float64：维度 1024 时省一半空间，
    而余弦相似度用 float32 精度完全够（实测差异在 1e-6 量级）。
    """
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度。纯 Python，几百条 × 1024 维也就几毫秒。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


# ---------- 调 embedding 模型 ----------


def embed_texts(
    config: Config,
    texts: list[str],
    *,
    model: str | None = None,
    timeout: float | None = None,
) -> list[list[float]]:
    """把文本变成向量。失败抛异常（调用方负责降级）。"""
    texts = [str(t or "") for t in texts]
    if not texts:
        return []
    name = model or getattr(config, "embedding_model", "") or DEFAULT_MODEL
    base = getattr(config, "embedding_base_url", "") or _ollama_base(config)
    url = base.rstrip("/") + "/api/embed"

    body = json.dumps({"model": name, "input": texts}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    effective_timeout = getattr(config, "embedding_timeout_s", 60.0) if timeout is None else timeout
    try:
        with urlopen_smart(request, timeout=effective_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as err:
        raise RuntimeError(f"embedding 模型不可用：{err}") from err

    vectors = payload.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise RuntimeError("embedding 返回的向量数量不对")
    result = []
    for item in vectors:
        if not isinstance(item, list) or not item:
            raise RuntimeError("embedding 返回了空向量")
        result.append([float(x) for x in item])
    return result


def _ollama_base(config: Config) -> str:
    """从上游地址推 Ollama 的 embedding 地址。

    上游是 http://127.0.0.1:11434/v1 这种 OpenAI 兼容地址，
    embedding 接口在 /api/embed（不带 /v1）。
    """
    base = (getattr(config, "upstream_base_url", "") or "").rstrip("/")
    if base.endswith("/v1"):
        return base[:-3]
    return base


# ---------- 记忆库里的向量 ----------

_VECTOR_CACHE_LOCK = threading.Lock()
_VECTOR_CACHE: dict[tuple[str, str, int | None], tuple[tuple[int, int, int, str], dict[tuple[str, int], list[float]]]] = {}
_VECTOR_CACHE_MAX = 16


def _cache_db_key(store) -> str | None:
    path = getattr(store, "path", None)
    if path is None or str(path) == ":memory:":
        return None
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _vector_fingerprint(store, model: str) -> tuple[int, int, int, str]:
    row = store.conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS max_id, "
        "COALESCE(SUM(id), 0) AS sum_id, COALESCE(MAX(created_at), '') AS max_ts "
        "FROM embeddings WHERE model=?",
        (model,),
    ).fetchone()
    return (int(row["n"]), int(row["max_id"]), int(row["sum_id"]), str(row["max_ts"]))


def clear_vector_cache(store=None) -> None:
    """清空进程内向量缓存（指定 store 时只清该库）。"""
    db_key = _cache_db_key(store) if store is not None else None
    with _VECTOR_CACHE_LOCK:
        if db_key is None:
            _VECTOR_CACHE.clear()
        else:
            for key in [k for k in _VECTOR_CACHE if k[0] == db_key]:
                _VECTOR_CACHE.pop(key, None)


def save_vector(store, kind: str, ref_id: int, model: str, vector: list[float], now_iso: str) -> None:
    """把一条记忆的向量存起来。"""
    store.conn.execute(
        "INSERT INTO embeddings (kind, ref_id, model, dim, vec, created_at) VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(kind, ref_id, model) DO UPDATE SET dim=?, vec=?, created_at=?",
        (kind, ref_id, model, len(vector), pack(vector), now_iso, len(vector), pack(vector), now_iso),
    )
    clear_vector_cache(store)


def delete_vectors_for(store, kind: str, ref_id: int) -> None:
    """删除某条记忆的全部模型向量（用户改写事实时失效旧向量）。"""
    store.conn.execute("DELETE FROM embeddings WHERE kind=? AND ref_id=?", (kind, ref_id))
    clear_vector_cache(store)


def load_vectors(store, model: str, dim: int | None = None) -> dict[tuple[str, int], list[float]]:
    """读出全部向量。key 是 (kind, ref_id)。

    维度对不上的直接跳过——换模型后旧向量不能用。
    使用进程内缓存 + SQLite 摘要指纹，避免每轮对话重复反序列化全部 float32 blob。
    """
    db_key = _cache_db_key(store)
    cache_key = (db_key, model, dim) if db_key is not None else None
    fp = _vector_fingerprint(store, model) if cache_key is not None else None

    if cache_key is not None:
        with _VECTOR_CACHE_LOCK:
            cached = _VECTOR_CACHE.get(cache_key)
            if cached is not None and cached[0] == fp:
                return dict(cached[1])

    sql = "SELECT kind, ref_id, dim, vec FROM embeddings WHERE model=?"
    rows = store.conn.execute(sql, (model,)).fetchall()
    out: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if dim is not None and row["dim"] != dim:
            continue
        out[(row["kind"], row["ref_id"])] = unpack(row["vec"])

    if cache_key is not None and fp is not None:
        with _VECTOR_CACHE_LOCK:
            if len(_VECTOR_CACHE) >= _VECTOR_CACHE_MAX and cache_key not in _VECTOR_CACHE:
                _VECTOR_CACHE.pop(next(iter(_VECTOR_CACHE)))
            _VECTOR_CACHE[cache_key] = (fp, dict(out))
    return out


def vector_count(store, model: str | None = None) -> int:
    if model:
        row = store.conn.execute(
            "SELECT COUNT(*) AS n FROM embeddings WHERE model=?", (model,)
        ).fetchone()
        return row["n"]
    row = store.conn.execute("SELECT COUNT(*) AS n FROM embeddings").fetchone()
    return row["n"]
