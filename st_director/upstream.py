"""上游请求：把 ST 传来的请求转给真正的模型服务。"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request

from .config import Config
from .tools import sanitize_tools_for_upstream

CHAT_PATH = "/chat/completions"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OLLAMA_THINK_SUPPORT_CACHE: dict[tuple[str, str], bool | None] = {}


def clear_ollama_probe_cache() -> None:
    """清空 Ollama 模型模板探测缓存（供测试使用）。"""
    _OLLAMA_THINK_SUPPORT_CACHE.clear()


def resolve_reasoning_effort(spec: str, model: str | None) -> str:
    """解析 `UPSTREAM_REASONING_EFFORT`：支持单值（如 `none`）或按模型映射（如 `qwen3:1.7b=none,qwen3:4b=`）。

    按模型映射时，显式把某个模型设为空值（`qwen3:4b=`）表示该模型保持透传不注入；
    可用 `*=<val>` 或 `default=<val>` 指定未列出模型的兜底值。
    """
    raw = str(spec or "").strip()
    if not raw:
        return ""
    if "=" not in raw:
        return raw

    mapping: dict[str, str] = {}
    for pair in raw.split(","):
        if "=" not in pair:
            continue
        key, val = pair.split("=", 1)
        k = key.strip()
        if k:
            mapping[k] = val.strip()

    target = str(model or "").strip()
    if target and target in mapping:
        return mapping[target]
    if "*" in mapping:
        return mapping["*"]
    if "default" in mapping:
        return mapping["default"]
    return ""


def _ollama_origin(base_url: str) -> str:
    """若 base_url 指向本机回环或 Ollama 默认端口 11434，返回其 origin，否则返回空串。"""
    raw = str(base_url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    if is_loopback_url(raw) or parsed.port == 11434:
        return f"{parsed.scheme}://{parsed.netloc}"
    return ""


def ollama_supports_disable_thinking(config: Config, model: str | None) -> bool | None:
    """探测本机 Ollama 模型模板是否真正支持关闭思考（带内存缓存）。

    - 返回 `False`：确认模板硬编码 `<think>` 且不含 `$.Think`/`IsThinkSet` 条件（例如 Ollama `qwen3:4b`
      Thinking-2507），此时传 `reasoning_effort="none"` 只会关闭 `<think>` 剥离器导致思考泄进正文。
    - 返回 `True`：模板支持关思考或本身是非思考模型。
    - 返回 `None`：非 Ollama / 探测失败（不阻断原配置）。
    """
    model_name = str(model or "").strip()
    origin = _ollama_origin(getattr(config, "upstream_base_url", ""))
    if not model_name or not origin:
        return None
    cache_key = (origin, model_name)
    if cache_key in _OLLAMA_THINK_SUPPORT_CACHE:
        return _OLLAMA_THINK_SUPPORT_CACHE[cache_key]

    result: bool | None = None
    try:
        req = urllib.request.Request(
            f"{origin}/api/show",
            data=json.dumps({"name": model_name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen_smart(req, timeout=1.5) as resp:
            if getattr(resp, "status", 200) == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                template = str(payload.get("template") or "")
                if "<think>" in template:
                    result = any(tok in template for tok in ("$.Think", ".Think", "IsThinkSet"))
                elif template:
                    result = True
    except Exception:
        result = None

    _OLLAMA_THINK_SUPPORT_CACHE[cache_key] = result
    return result


def is_loopback_url(url: str) -> bool:
    """判断 URL 目标是否指向本机回环地址（localhost / 127.0.0.0/8 / ::1）。"""
    try:
        host = (urllib.parse.urlsplit(str(url or "")).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host:
        return False
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def urlopen_smart(request, *, timeout: float | None = None):
    """本机回环地址自动绕过系统代理直连（防 Clash / macOS 系统代理劫持导致 502），远端仍走系统代理。"""
    url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
    if is_loopback_url(url):
        if timeout is None:
            return _DIRECT_OPENER.open(request)
        return _DIRECT_OPENER.open(request, timeout=timeout)
    if timeout is None:
        return urllib.request.urlopen(request)
    return urllib.request.urlopen(request, timeout=timeout)


def apply_upstream_options(config: Config, body: dict) -> tuple[dict, list[str]]:
    """按配置为对话热路径补充思考控制与最小 `max_tokens` 保底，返回 `(新请求体, 代理注入的字段名列表)`。

    - 不覆盖客户端已显式传入的 `reasoning_effort` / `chat_template_kwargs`。
    - `UPSTREAM_REASONING_EFFORT` 支持单值或按模型映射（如 `qwen3:1.7b=none,qwen3:4b=`）。
    - 当试图向本机 Ollama 注入关闭思考参数，但 `/api/show` 确认该模型模板硬编码 `<think>`
      （如 `qwen3:4b` Thinking-2507）时，自动跳过注入，避免思考内容泄入正文。
    - 返回注入字段列表是为了在上游不支持该字段返回 400/422 时能只剥离代理注入的字段降级重试。
    """
    out = dict(body)
    injected: list[str] = []

    model_name = out.get("model")
    disable_thinking = bool(getattr(config, "upstream_disable_thinking", False))
    raw_effort = str(getattr(config, "upstream_reasoning_effort", "") or "").strip()
    reasoning_effort = resolve_reasoning_effort(raw_effort, model_name)

    wants_disable = disable_thinking or reasoning_effort.lower() == "none"
    if wants_disable and ollama_supports_disable_thinking(config, model_name) is False:
        disable_thinking = False
        if reasoning_effort.lower() == "none":
            reasoning_effort = ""

    if disable_thinking:
        if "chat_template_kwargs" not in out:
            out["chat_template_kwargs"] = {"enable_thinking": False}
            injected.append("chat_template_kwargs")
    elif reasoning_effort:
        if "reasoning_effort" not in out:
            out["reasoning_effort"] = reasoning_effort
            injected.append("reasoning_effort")

    min_max_tokens = int(getattr(config, "upstream_min_max_tokens", 0) or 0)
    if min_max_tokens > 0:
        token_key = "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        cur = out.get(token_key)
        try:
            cur_val = int(cur) if cur is not None else 0
        except (TypeError, ValueError):
            cur_val = 0
        if cur_val <= 0 or cur_val < min_max_tokens:
            out[token_key] = min_max_tokens

    return out, injected


def resolve_model(config: Config, requested: str | None) -> str | None:
    """ST 里选的模型名 -> 上游真实模型名。

    优先级：MODEL_MAP 命中 -> UPSTREAM_MODEL -> 原样透传。
    """
    if requested and requested in config.model_map:
        return config.model_map[requested]
    if config.upstream_model:
        return config.upstream_model
    return requested


def chat_completions_url(config: Config) -> str:
    base = config.upstream_base_url
    # 容忍用户把 base 写成完整路径
    return base if base.endswith(CHAT_PATH) else base + CHAT_PATH


def open_upstream(config: Config, body: dict, *, timeout: float | None = None):
    """发起上游请求，返回 (response, status)。

    urllib 对非 2xx 会抛 HTTPError，但 HTTPError 本身就是可读的响应对象，
    这里统一成 (resp, status) 交给调用方决定怎么透传。
    连接失败（DNS / 超时 / 被拒）会以 URLError 往上抛。
    """
    clean_body = sanitize_tools_for_upstream(body)
    data = json.dumps(clean_body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if body.get("stream") else "application/json",
        # 不要压缩：代理需要把原始字节原样转给客户端
        "Accept-Encoding": "identity",
    }
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    request = urllib.request.Request(
        chat_completions_url(config), data=data, headers=headers, method="POST"
    )
    try:
        resp = urlopen_smart(
            request, timeout=config.upstream_timeout_s if timeout is None else timeout
        )
        return resp, resp.status
    except urllib.error.HTTPError as err:
        return err, err.code


def open_structured_upstream(
    config: Config,
    body: dict,
    *,
    reasoning_effort: str = "",
    json_mode: bool = True,
    json_schema: dict | None = None,
    disable_thinking: bool = False,
    timeout: float | None = None,
    opener=None,
):
    """带独立降级链的结构化上游请求（用于记忆抽取 / 离线整理 / 意图兜底等）。

    不同上游对「关思考」和「结构化输出」的字段支持互不相同：
    - Ollama / vLLM / OpenAI 新版：认 `response_format={"type": "json_schema", "json_schema": ...}`
      （采样层语法约束解码，100% 强制字段名、类型与枚举值）
    - 较老的 OpenAI 兼容网关：仅认 `response_format={"type": "json_object"}`
    - vLLM 0.11 (Qwen3)：不认 `reasoning_effort="none"`（返回 400），
      但认 `chat_template_kwargs={"enable_thinking": False}` + `response_format`

    只在 400 / 422（请求字段不被上游接受）时按字段逐步独立降级，避免一次把
    reasoning_effort 和 response_format 全部丢掉导致 Qwen3 重新开启思考烧光 token：
      1. 若 disable_thinking=True，首轮直接发 chat_template_kwargs={"enable_thinking": False}；
         否则若 reasoning_effort 非空，首轮发 reasoning_effort。
      2. 若 400/422 且含 reasoning_effort：只去掉 reasoning_effort（保留 response_format）；
         若原值是 "none" 且未试过 chat_template_kwargs，则自动切换为
         chat_template_kwargs={"enable_thinking": False} 重试。
      3. 若 400/422 且含 chat_template_kwargs：只去掉 chat_template_kwargs（保留 response_format）。
      4. 若 400/422 且含 response_format：若为 json_schema 先平滑降级为 json_object，再不行才去掉 response_format。
      5. 401/403/429/5xx 等非参数错误不降级重试，直接返回。
    """
    call = opener or open_upstream
    payload = dict(body)
    tried_thinking_kwarg = False

    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        tried_thinking_kwarg = True
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    if json_mode:
        if isinstance(json_schema, dict) and json_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}
        else:
            payload["response_format"] = {"type": "json_object"}

    while True:
        if timeout is None:
            resp, status = call(config, payload)
        else:
            resp, status = call(config, payload, timeout=timeout)

        if status not in (400, 422):
            return resp, status

        if not any(k in payload for k in ("reasoning_effort", "chat_template_kwargs", "response_format")):
            return resp, status

        err_text = ""
        try:
            raw_err = resp.read()
            if isinstance(raw_err, (bytes, bytearray)):
                err_text = raw_err.decode("utf-8", "replace").lower()
            elif isinstance(raw_err, str):
                err_text = raw_err.lower()
        except Exception:
            err_text = ""

        next_payload = dict(payload)
        rf = next_payload.get("response_format")
        is_schema = isinstance(rf, dict) and rf.get("type") == "json_schema"
        schema_rejected = is_schema and any(
            tok in err_text for tok in ("json_schema", "response_format", "schema")
        )
        if schema_rejected:
            # 上游明确拒收 json_schema 时先平滑降级为 json_object，保留关思考参数
            next_payload["response_format"] = {"type": "json_object"}
        elif "reasoning_effort" in next_payload:
            dropped = next_payload.pop("reasoning_effort", None)
            if dropped == "none" and not tried_thinking_kwarg:
                next_payload["chat_template_kwargs"] = {"enable_thinking": False}
                tried_thinking_kwarg = True
        elif "chat_template_kwargs" in next_payload:
            next_payload.pop("chat_template_kwargs", None)
        elif "response_format" in next_payload:
            if is_schema:
                next_payload["response_format"] = {"type": "json_object"}
            else:
                next_payload.pop("response_format", None)
        else:
            return resp, status

        try:
            resp.close()
        except Exception:
            pass
        payload = next_payload
