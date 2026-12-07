"""把上游错误和异常响应翻译成可操作的提示。

产品上的关键差别：SillyTavern 只会显示「API 错误」。这里把状态码、错误体和响应特征
映射成人话，代理把它写回给 ST（原始错误仍完整留在日志里），`st-director explain`
和 `st-director doctor` 也复用同一套判断。
"""

from __future__ import annotations

# 必须同时出现「model」和下面之一，避免把泛化的 404 误判成模型不存在
MODEL_MISSING_HINTS = ("not found", "does not exist", "unknown", "no such", "try pulling")


def classify_upstream_error(status: int | None, body: str = "") -> str:
    """把「上游返回了什么」翻译成「你该做什么」。"""
    text = (body or "").lower()

    if status is None:
        return (
            "连不上上游。确认服务在跑：Ollama 默认 http://127.0.0.1:11434/v1；"
            "云端服务检查 UPSTREAM_BASE_URL 和网络。"
        )
    if status in (401, 403):
        return "上游拒绝了这个 key。检查 .env 里的 UPSTREAM_API_KEY；Ollama 不需要 key，可以留空。"
    if status == 404:
        if "model" in text and any(word in text for word in MODEL_MISSING_HINTS):
            return "上游没有这个模型。检查 MODEL_MAP / UPSTREAM_MODEL，或先 `ollama pull <模型名>`。"
        return "上游地址不对。UPSTREAM_BASE_URL 应该填到 /v1 为止，不要带 /chat/completions。"
    if status == 400:
        if "multimodal" in text or "image" in text:
            return "这个模型不支持图片输入。换视觉模型，或在 ST 里关掉图片。"
        if "stream_options" in text:
            return "上游不认 stream_options。可以在 director.before_request 里删掉这个字段。"
        if "max_completion_tokens" in text or "max_tokens" in text:
            return (
                "上游不接受 max_tokens（可能是 o1/o3 类推理模型）。"
                "在 director.before_request 里改名成 max_completion_tokens。"
            )
        if "tool" in text:
            return "上游不支持 function calling。在 ST 里关掉工具调用，或换模型。"
        if "context" in text or "too long" in text:
            return "上游上下文长度不够。减少注入的世界书 / 记忆，或换长上下文模型。"
    if status == 413:
        return "请求体太大。调大 MAX_BODY_BYTES，或减少注入内容。"
    if status == 429:
        return "上游限流了。等一会儿再试，或降低并发。"
    if status >= 500:
        return f"上游自己出错了（{status}）。原始错误见 logs/ 里这条记录的 error.body。"
    return f"上游返回 {status}。原始错误见 logs/ 里这条记录的 error.body。"


def _prompt_chars(record: dict) -> int:
    total = 0
    for message in (record.get("request") or {}).get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif content is not None:
            total += len(str(content))
    return total


def explain_record(record: dict) -> list[str]:
    """解释一条轨迹记录里值得注意的地方。返回空列表表示看起来正常。"""
    notes: list[str] = []
    error = record.get("error") or {}
    stage = error.get("stage")
    status = (record.get("upstream") or {}).get("status")

    if stage == "upstream_connect":
        notes.append(classify_upstream_error(None))
    elif stage == "upstream_response":
        notes.append(classify_upstream_error(status, error.get("body") or ""))
    elif stage == "stream":
        notes.append("流式传输中途断了（客户端断开，或上游中断）。")
    elif stage == "parse":
        notes.append("上游返回的不是 JSON，可能被中间层改写了。")

    response = record.get("response") or {}
    content = response.get("content") or ""
    reasoning = response.get("reasoning_content") or ""
    if not stage:
        if not content and reasoning:
            notes.append(
                f"这一轮正文是空的：模型把 max_tokens 花在了思考上（{len(reasoning)} 字符）。"
                "把 ST 的最大输出调到 512 以上，或把 Reasoning Effort 设为 None。"
            )
        elif response.get("finish_reason") == "length" and content:
            notes.append(f"回复被 max_tokens 截断了（正文 {len(content)} 字符）。调大 ST 的最大输出。")

    prompt_tokens = (response.get("usage") or {}).get("prompt_tokens")
    chars = _prompt_chars(record)
    if prompt_tokens and chars > 20_000 and prompt_tokens < 3000:
        notes.append(
            f"上下文被截断：发了约 {chars} 字符，上游只算了 {prompt_tokens} token。"
            "Ollama 用 OLLAMA_CONTEXT_LENGTH 调大。"
        )

    if (record.get("client") or {}).get("source") == "preflight":
        notes.append("这是预检脚本留下的记录，不是真实对话。")

    safety = (record.get("signals") or {}).get("safety")
    if safety:
        notes.append(
            f"这一轮触发了安全边界（{safety.get('category')} / {safety.get('action')}），没有调用上游。"
        )

    return notes
