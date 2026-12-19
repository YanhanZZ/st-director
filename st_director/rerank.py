"""System-1 判别与重排层：为记忆 RAG 和决策路由提供可插拔、可降级的快速打分接口。

## 为什么单独抽一层

混合召回（字面 IDF 二元组 + `bge-m3` 向量）已经把检索召回推到 0.90，但单塔向量有两个天然上限：

1. **句式雷同分不开**：`episodes` 都是「用户说 X 了」，`bge-m3` 给「面试很紧张」和「和老板吵架了」
   的余弦只差 0.027，必须靠硬门槛 0.70 勉强拦住。
2. **生成式小模型不适合做热路径判别**：实测 1.7B 做意图兜底反而是负收益（无校准概率、延迟高、
   还抢本地单卡显存）。

这一层按 System-1（快速判别：打分 / 分类）与 System-2（慢速生成：Actor 写台词）分离的思路设计，
提供两个统一原语：

- `rerank_documents`（`Score` 原语）：对第一阶段混合召回的 Top-N 候选做二阶段精排
- `decide_choice`（`Choice` 原语）：对离散选项输出带校准置信度的判定（供意图兜底 / 语义复核复用）

## 支持的后端（零第三方依赖，纯标准库 `urllib`）

| `RERANK_BACKEND` | 协议 / 适用服务 |
|---|---|
| `off`（默认） | 关闭，零网络开销 |
| `cohere` / `http` | 标准 `/v1/rerank`（vLLM、TEI、Jina、Cohere、SiliconFlow、Xinference） |
| `ollama` | 本机 Ollama `/api/rerank` 兼容端点 |
| `jev` | System-1 判别式决策 API（`Score` / `Choice` 原语，返回校准概率） |

## 失败降级

和 `embedding.py` 同一个铁律：**重排是增强，不是依赖**。
超时（默认 2.5s）、未配置、网络不通、返回格式异常时一律返回空结果，
检索无缝退回第一阶段混合召回，绝不阻断主对话。
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .upstream import urlopen_smart

BACKENDS = ("off", "cohere", "http", "ollama", "jev")

DEFAULT_RUBRIC = "判断候选记忆条目是否与用户当前这轮对话直接相关、且有助于角色做出自然回应。"

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple, dict[int, float]] = {}
_CHOICE_CACHE: dict[tuple, "ChoiceResult"] = {}
_CACHE_MAX = 64


@dataclass
class RerankResult:
    """一次重排调用的结果。`scores` 是 `{候选索引: [0, 1] 相关度}`。"""

    scores: dict[int, float] = field(default_factory=dict)
    backend: str = "off"
    model: str = ""
    latency_ms: int = 0
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.scores) and self.error is None


@dataclass
class ChoiceResult:
    """System-1 离散选项判定结果（`Choice` 原语）。"""

    choice: str | None = None
    confidence: float = 0.0
    margin: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    backend: str = "off"
    latency_ms: int = 0
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.choice is not None and self.error is None


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
        _CHOICE_CACHE.clear()


def _normalize_score(raw: float) -> float:
    """将分数规整到 [0, 1]：若像未归一化的 Cross-Encoder logit（<0 或 >1），用 sigmoid 映射。"""
    value = float(raw)
    if math.isnan(value) or math.isinf(value):
        return 0.0
    if 0.0 <= value <= 1.0:
        return value
    # 限制指数范围避免 OverflowError
    clamped = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-clamped))


def _resolve_backend(config, *, enabled: bool | None = None) -> str:
    if config is None:
        return "off"
    is_enabled = bool(getattr(config, "rerank_enabled", False)) if enabled is None else bool(enabled)
    if not is_enabled:
        return "off"
    backend = str(getattr(config, "rerank_backend", "") or "cohere").strip().lower()
    return backend if backend in BACKENDS else "off"


def _resolve_url(config, backend: str, *, primitive: str = "score") -> str:
    base = str(getattr(config, "rerank_base_url", "") or "").strip().rstrip("/")
    if not base:
        upstream = str(getattr(config, "upstream_base_url", "") or "").strip().rstrip("/")
        if backend == "ollama":
            base = upstream[:-3] if upstream.endswith("/v1") else upstream
        else:
            base = upstream
    if not base:
        return ""
    if backend == "jev":
        if base.endswith(("/decide", "/score", "/choice", "/rerank")):
            return base
        return f"{base}/v1/decide" if not base.endswith("/v1") else f"{base}/decide"
    if backend == "ollama":
        return base if base.endswith("/rerank") else f"{base}/api/rerank"
    # cohere / http 标准 /v1/rerank
    if base.endswith("/rerank"):
        return base
    return f"{base}/rerank" if base.endswith("/v1") else f"{base}/v1/rerank"


def _post_json(url: str, payload: dict, *, api_key: str = "", timeout: float = 2.5):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urlopen_smart(request, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_rerank_response(payload, count: int) -> dict[int, float]:
    """容错解析主流 Rerank / Jev Score 响应，统一返回 `{index: [0..1] score}`。"""
    out: dict[int, float] = {}

    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("scores"), list):
            for idx, val in enumerate(payload["scores"][:count]):
                try:
                    out[idx] = _normalize_score(float(val))
                except (TypeError, ValueError):
                    continue
            return out
        items = (
            payload.get("results")
            or payload.get("data")
            or payload.get("items")
            or []
        )
    else:
        return out

    if not isinstance(items, list):
        return out

    for pos, item in enumerate(items):
        if isinstance(item, (int, float)):
            if 0 <= pos < count:
                out[pos] = _normalize_score(float(item))
            continue
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("index", pos)
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if not (0 <= idx < count):
            continue
        raw_score = None
        for key in ("relevance_score", "score", "probability", "confidence"):
            if item.get(key) is not None:
                raw_score = item[key]
                break
        if raw_score is None:
            continue
        try:
            out[idx] = _normalize_score(float(raw_score))
        except (TypeError, ValueError):
            continue
    return out


def rerank_documents(
    config,
    query: str,
    documents: list[str],
    *,
    rubric: str = DEFAULT_RUBRIC,
    enabled: bool | None = None,
) -> RerankResult:
    """对候选文本列表做 System-1 重排打分。任何失败都降级为空结果，不抛异常。"""
    backend = _resolve_backend(config, enabled=enabled)
    model = str(getattr(config, "rerank_model", "") or "").strip()
    if backend == "off" or not documents or not str(query or "").strip():
        return RerankResult(backend=backend, model=model)

    url = _resolve_url(config, backend, primitive="score")
    if not url:
        return RerankResult(backend=backend, model=model, error="未配置 rerank 地址")

    docs = [str(d or "") for d in documents]
    cache_key = (backend, url, model, str(query), tuple(docs))
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return RerankResult(
                scores=dict(cached), backend=backend, model=model, latency_ms=0, cached=True
            )

    if backend == "jev":
        payload: dict = {
            "primitive": "score",
            "query": str(query),
            "items": docs,
            "rubric": rubric,
        }
        if model:
            payload["model"] = model
    else:
        payload = {
            "model": model or "bge-reranker-v2-m3",
            "query": str(query),
            "documents": docs,
            "top_n": len(docs),
        }

    api_key = str(getattr(config, "rerank_api_key", "") or "").strip()
    timeout = float(getattr(config, "rerank_timeout_s", 2.5) or 2.5)
    t0 = time.monotonic()
    try:
        raw = _post_json(url, payload, api_key=api_key, timeout=timeout)
        scores = parse_rerank_response(raw, len(docs))
        elapsed = int((time.monotonic() - t0) * 1000)
        if not scores:
            return RerankResult(
                backend=backend, model=model, latency_ms=elapsed, error="rerank 返回为空"
            )
        with _CACHE_LOCK:
            if len(_CACHE) >= _CACHE_MAX and cache_key not in _CACHE:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[cache_key] = dict(scores)
        return RerankResult(scores=scores, backend=backend, model=model, latency_ms=elapsed)
    except Exception as err:
        elapsed = int((time.monotonic() - t0) * 1000)
        return RerankResult(
            backend=backend,
            model=model,
            latency_ms=elapsed,
            error=f"{type(err).__name__}: {err}",
        )


def rerank_scores(config, query: str, documents: list[str]) -> dict[int, float]:
    """便捷封装：只返回 `{候选索引: 分数}`，失败返回空 dict。"""
    return rerank_documents(config, query, documents).scores


def _state_to_query(state: dict | str, prompt: str = "") -> str:
    """把 Choice 的 state 规整成 Cross-Encoder 可打分的紧凑查询文本。"""
    if isinstance(state, str):
        base = state.strip()
    elif isinstance(state, dict):
        parts: list[str] = []
        for primary in ("text", "reply", "user", "query", "content"):
            val = state.get(primary)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if not parts:
            for key, val in state.items():
                if val is not None and str(val).strip():
                    parts.append(f"{key}: {val}")
        base = "\n".join(parts)
    else:
        base = str(state or "").strip()
    if prompt and base:
        return f"{prompt.strip()}\n{base}"
    return base or prompt.strip()


def _compute_margin(probs: dict[str, float], best_score: float) -> float:
    if len(probs) < 2:
        return best_score
    ordered = sorted(probs.values(), reverse=True)
    return max(0.0, ordered[0] - ordered[1])


def decide_choice(
    config,
    *,
    state: dict | str,
    options: list[str] | tuple[str, ...],
    prompt: str = "",
    option_descriptions: dict[str, str] | None = None,
    enabled: bool | None = None,
) -> ChoiceResult:
    """System-1 离散分类原语（`Choice`）：输出选中的选项、校准置信度与边际差（margin）。

    同时兼容两种 System-1 后端：
    - `RERANK_BACKEND=jev`：直接调用原生 `Choice` 决策端点；
    - `RERANK_BACKEND=cohere|http|ollama`：通过 Cross-Encoder 零样本选项打分实现分类
      （用 `option_descriptions` 描述各选项，对输入逐项打分并计算 top1-top2 margin）。

    超时、未配置或后端异常时安静返回空 `ChoiceResult`，由调用方无损回退规则层。
    """
    backend = _resolve_backend(config, enabled=enabled)
    opts = [str(o) for o in options if str(o)]
    if backend == "off" or not opts:
        return ChoiceResult(backend=backend)

    url = _resolve_url(config, backend, primitive="choice")
    if not url:
        return ChoiceResult(backend=backend, error="未配置 System-1 决策地址")

    model = str(getattr(config, "rerank_model", "") or "").strip()
    desc_map = {str(k): str(v) for k, v in (option_descriptions or {}).items()}
    state_key = (
        json.dumps(state, ensure_ascii=False, sort_keys=True)
        if isinstance(state, dict)
        else str(state)
    )
    cache_key = (
        backend,
        url,
        model,
        state_key,
        tuple(opts),
        str(prompt),
        tuple((o, desc_map.get(o, o)) for o in opts),
    )
    with _CACHE_LOCK:
        cached = _CHOICE_CACHE.get(cache_key)
        if cached is not None:
            return ChoiceResult(
                choice=cached.choice,
                confidence=cached.confidence,
                margin=cached.margin,
                probabilities=dict(cached.probabilities),
                backend=cached.backend,
                latency_ms=0,
                cached=True,
            )

    # 非 Jev 后端（cohere / http / ollama）：复用 Cross-Encoder 做零样本选项打分分类
    if backend != "jev":
        query = _state_to_query(state, prompt=prompt)
        docs = [desc_map.get(o, o) for o in opts]
        rr = rerank_documents(config, query, docs, enabled=True)
        if not rr.ok:
            return ChoiceResult(
                backend=backend,
                latency_ms=rr.latency_ms,
                error=rr.error or "rerank 分类返回为空",
            )
        probs = {opts[idx]: score for idx, score in rr.scores.items() if 0 <= idx < len(opts)}
        if not probs:
            return ChoiceResult(
                backend=backend, latency_ms=rr.latency_ms, error="未匹配到任何有效选项分数"
            )
        best = max(probs, key=lambda k: probs[k])
        conf = probs[best]
        margin = _compute_margin(probs, conf)
        result = ChoiceResult(
            choice=best,
            confidence=conf,
            margin=margin,
            probabilities=probs,
            backend=backend,
            latency_ms=rr.latency_ms,
        )
        with _CACHE_LOCK:
            if len(_CHOICE_CACHE) >= _CACHE_MAX and cache_key not in _CHOICE_CACHE:
                _CHOICE_CACHE.pop(next(iter(_CHOICE_CACHE)))
            _CHOICE_CACHE[cache_key] = result
        return result

    payload: dict = {
        "primitive": "choice",
        "state": state,
        "options": opts,
        "prompt": prompt,
    }
    if desc_map:
        payload["option_descriptions"] = {o: desc_map.get(o, o) for o in opts}
    if model:
        payload["model"] = model

    api_key = str(getattr(config, "rerank_api_key", "") or "").strip()
    timeout = float(getattr(config, "rerank_timeout_s", 2.5) or 2.5)
    t0 = time.monotonic()
    try:
        raw = _post_json(url, payload, api_key=api_key, timeout=timeout)
        elapsed = int((time.monotonic() - t0) * 1000)
        if not isinstance(raw, dict):
            return ChoiceResult(backend=backend, latency_ms=elapsed, error="响应不是 JSON 对象")
        probs = {}
        raw_probs = raw.get("probabilities") or raw.get("scores")
        if isinstance(raw_probs, dict):
            for key, val in raw_probs.items():
                if str(key) in opts:
                    try:
                        probs[str(key)] = _normalize_score(float(val))
                    except (TypeError, ValueError):
                        continue
        choice = raw.get("choice")
        if choice is None and probs:
            choice = max(probs, key=lambda k: probs[k])
        if choice not in opts:
            return ChoiceResult(
                backend=backend, latency_ms=elapsed, error=f"非法选项：{choice!r}"
            )
        raw_conf = raw.get("confidence", probs.get(choice, 0.0))
        confidence = _normalize_score(float(raw_conf)) if raw_conf is not None else 0.0
        margin = _compute_margin(probs, confidence)
        result = ChoiceResult(
            choice=str(choice),
            confidence=confidence,
            margin=margin,
            probabilities=probs,
            backend=backend,
            latency_ms=elapsed,
        )
        with _CACHE_LOCK:
            if len(_CHOICE_CACHE) >= _CACHE_MAX and cache_key not in _CHOICE_CACHE:
                _CHOICE_CACHE.pop(next(iter(_CHOICE_CACHE)))
            _CHOICE_CACHE[cache_key] = result
        return result
    except Exception as err:
        elapsed = int((time.monotonic() - t0) * 1000)
        return ChoiceResult(
            backend=backend,
            latency_ms=elapsed,
            error=f"{type(err).__name__}: {err}",
        )
