"""上游请求：把 ST 传来的请求转给真正的模型服务。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import Config
from .tools import sanitize_tools_for_upstream

CHAT_PATH = "/chat/completions"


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
        resp = urllib.request.urlopen(
            request, timeout=config.upstream_timeout_s if timeout is None else timeout
        )
        return resp, resp.status
    except urllib.error.HTTPError as err:
        return err, err.code
