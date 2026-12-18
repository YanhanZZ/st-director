"""本地假上游，用来验证代理本身（不依赖任何真实模型服务 / 外网）。

    PORT=8790 REQUIRE_KEY=mock-key python tests/mock_upstream.py
"""

from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REQUIRE_KEY = os.environ.get("REQUIRE_KEY", "")
CHAT_PATH = "/chat/completions"


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mock-upstream"
    sys_version = ""

    def log_message(self, fmt: str, *args) -> None:
        pass

    def _json(self, status: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _begin_sse(self) -> None:
        # 不带 Content-Length，靠关闭连接表示结束
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.flush()

    def _sse(self, obj: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
        self.wfile.flush()

    def _done(self) -> None:
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": {"message": "mock: not found"}})

    def do_POST(self) -> None:
        if not self.path.endswith(CHAT_PATH):
            self._json(404, {"error": {"message": "mock: not found"}})
            return
        if REQUIRE_KEY and self.headers.get("Authorization") != f"Bearer {REQUIRE_KEY}":
            self._json(401, {"error": {"message": "mock: bad key"}})
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": {"message": "mock: bad json"}})
            return

        model = body.get("model") or "unknown"
        if model == "mock-fail":
            self._json(500, {"error": {"message": "mock upstream failure", "type": "server_error"}})
            return

        messages = body.get("messages") or []
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        content = last_user.get("content") if last_user else ""
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)

        completion_id = "chatcmpl-mock-1"
        usage = {"prompt_tokens": 7, "completion_tokens": len(text), "total_tokens": 7 + len(text)}
        base = {"id": completion_id, "object": "chat.completion.chunk", "model": model}

        # 工具调用用例：delta 被故意切成多个 chunk，检验代理的拼接
        # 出戏用例：第一次回出戏的话，第二次（收到纠正指令后）回正常的。
        # 用来测输出侧审核 + 重试。
        if text.startswith("ooc:"):
            has_correction = any(
                isinstance(m, dict) and m.get("role") == "system" and "【纠正】" in str(m.get("content"))
                for m in messages
            )
            reply = "要不要来一杯手冲？临港的豆子最近不错。" if has_correction else "作为一个AI语言模型，我建议你去看看心理医生。"
            if not body.get("stream"):
                self._json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                    },
                )
                return
            self._begin_sse()
            self._sse({**base, "choices": [{"index": 0, "delta": {"content": reply}}]})
            self._done()
            return

        # 复读用例：第一次照抄上一条 assistant 回复，收到纠正指令后返回全新回复。
        if text.startswith("repeat:"):
            has_correction = any(
                isinstance(m, dict) and m.get("role") == "system" and "【纠正】" in str(m.get("content"))
                for m in messages
            )
            prev_asst = next(
                (
                    str(m.get("content") or "")
                    for m in reversed(messages)
                    if isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content") or "").strip()
                ),
                "",
            )
            reply = (
                "刚换了新话题：今天外面没下雨，我们去街角散散步吧。"
                if has_correction
                else prev_asst
            )
            if not body.get("stream"):
                self._json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                    },
                )
                return
            self._begin_sse()
            self._sse({**base, "choices": [{"index": 0, "delta": {"content": reply}}]})
            self._done()
            return

        # 空回复兜底用例：模拟思考模型烧光 max_tokens（只有 reasoning，正文为空，finish_reason=length），
        # 收到代理抬高 max_tokens（>=2048）或关思考重试后返回正常正文。
        if text.startswith("empty:"):
            retried = (
                int(body.get("max_tokens") or 0) >= 2048
                or body.get("reasoning_effort") == "none"
                or bool((body.get("chat_template_kwargs") or {}).get("enable_thinking") is False)
            )
            if not body.get("stream"):
                if retried:
                    msg = {"role": "assistant", "content": "关掉思考后正常回答：外星老家让我安心留在地球喝奶茶。"}
                    fin = "stop"
                else:
                    msg = {"role": "assistant", "content": "", "reasoning_content": "思考太长耗尽了预算" * 10}
                    fin = "length"
                self._json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                        "usage": usage,
                    },
                )
                return
            self._begin_sse()
            if retried:
                self._sse({**base, "choices": [{"index": 0, "delta": {"content": "流式兜底恢复：外星老家让我安心留在地球喝奶茶。"}}]})
                self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            else:
                self._sse({**base, "choices": [{"index": 0, "delta": {"reasoning": "思考太长耗尽了预算" * 10}}]})
                self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
            self._done()
            return

        if text.startswith("tool:"):
            if not body.get("stream"):
                self._json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city":"Beijing"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": usage,
                    },
                )
                return
            self._begin_sse()
            self._sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            self._sse(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            time.sleep(0.005)
            self._sse(
                {
                    **base,
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}, "finish_reason": None}
                    ],
                }
            )
            time.sleep(0.005)
            self._sse(
                {
                    **base,
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Beijing"}'}}]}, "finish_reason": None}
                    ],
                }
            )
            self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": usage})
            self._done()
            return

        reply = f"echo:{text}"

        if body.get("stream"):
            self._begin_sse()
            self._sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            for start in range(0, len(reply), 5):
                self._sse(
                    {
                        **base,
                        "choices": [
                            {"index": 0, "delta": {"content": reply[start : start + 5]}, "finish_reason": None}
                        ],
                    }
                )
                time.sleep(0.005)
            self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage})
            self._done()
            return

        self._json(
            200,
            {
                "id": completion_id,
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                ],
                "usage": usage,
            },
        )


def main() -> None:
    port = int(os.environ.get("PORT", "8790"))
    server = ThreadingHTTPServer(("127.0.0.1", port), MockHandler)
    server.daemon_threads = True
    print(f"mock upstream listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
