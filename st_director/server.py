"""HTTP 服务：路由、CORS、SSE 透传与拼装。零依赖，只用标准库。

    GET  /health
    GET  /v1/models
    POST /v1/chat/completions   (支持 stream / 非 stream，tool_calls 透传)
"""

from __future__ import annotations

import json
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from . import diagnose, director, safety
from .config import Config
from .logger import new_turn_id, write_turn
from .memory import feedback as feedback_log
from .memory.extract import content_to_text
from .memory.store import MemoryStore
from .memory.worker import run_worker
from .upstream import apply_upstream_options, open_upstream, resolve_model

SCHEMA = "st-director.trajectory.v1"
STARTED_AT = time.time()

# ST 是浏览器直连，必须带 CORS；ST 会带 Authorization 等头，所以直接放行所有请求头
CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Expose-Headers": "*",
    "Access-Control-Max-Age": "86400",
}
_SSE_HEADERS = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
    "Transfer-Encoding": "chunked",
}


def iso(ts: float) -> str:
    """和 JS 的 toISOString() 对齐：毫秒 + Z。"""
    return (
        datetime.fromtimestamp(ts, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"…[+{len(text) - limit} chars]"


def pick_params(body: dict) -> dict:
    """除 messages / model / stream 外的所有参数原样留档，方便以后回放。"""
    return {k: v for k, v in body.items() if k not in ("messages", "model", "stream")}


def extract_response(parsed: dict) -> dict:
    choices = parsed.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message") or {}
    reasoning = message.get("reasoning_content")
    reasoning_key = "reasoning_content" if isinstance(reasoning, str) and reasoning else None
    if reasoning_key is None:
        candidate = message.get("reasoning")
        if isinstance(candidate, str) and candidate:
            reasoning, reasoning_key = candidate, "reasoning"
    return {
        "id": parsed.get("id"),
        "model": parsed.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "content": message.get("content"),
        "reasoning_content": reasoning,
        "reasoning_source_key": reasoning_key,
        "tool_calls": message.get("tool_calls"),
        "usage": parsed.get("usage"),
    }


class SseAssembler:
    """边转发边解析 SSE，把 delta 拼成完整响应用于日志。

    原始字节流原样写回客户端，不改变流的行为。按行切分后再解码，
    所以多字节字符被拆到两个 chunk 里也不会出错。
    """

    def __init__(self) -> None:
        self._buf = b""
        self.content = ""
        self.reasoning = ""
        self.reasoning_key = None
        self.tool_calls: dict[int, dict] = {}
        self.finish_reason = None
        self.usage = None
        self.model = None
        self.id = None
        self.chunks = 0

    def push(self, data: bytes) -> None:
        self._buf += data
        while b"\n" in self._buf:
            line, _, self._buf = self._buf.partition(b"\n")
            self._consume(line.rstrip(b"\r"))

    def _consume(self, raw: bytes) -> None:
        if not raw.startswith(b"data:"):
            return
        payload = raw[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        self.chunks += 1
        if obj.get("id"):
            self.id = obj["id"]
        if obj.get("model"):
            self.model = obj["model"]
        if obj.get("usage"):
            self.usage = obj["usage"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or choice.get("message") or {}
        if isinstance(delta.get("content"), str):
            self.content += delta["content"]
        # OpenAI 官方用 reasoning_content，Ollama 用 reasoning，两种都收
        for key in ("reasoning_content", "reasoning"):
            value = delta.get(key)
            if isinstance(value, str) and value:
                self.reasoning += value
                if self.reasoning_key is None:
                    self.reasoning_key = key
        for call in delta.get("tool_calls") or []:
            index = call.get("index", 0)
            current = self.tool_calls.setdefault(
                index,
                {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if call.get("id"):
                current["id"] = call["id"]
            if call.get("type"):
                current["type"] = call["type"]
            function = call.get("function") or {}
            name = function.get("name")
            if name:
                # 个别供应商会在每个 chunk 重复发 name，这里去重
                if current["function"]["name"] == "":
                    current["function"]["name"] = name
                elif not current["function"]["name"].endswith(name):
                    current["function"]["name"] += name
            if function.get("arguments"):
                current["function"]["arguments"] += function["arguments"]

    def result(self) -> dict:
        tool_calls = [{"index": i, **self.tool_calls[i]} for i in sorted(self.tool_calls)]
        return {
            "id": self.id,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "content": self.content or None,
            "reasoning_content": self.reasoning or None,
            "reasoning_source_key": self.reasoning_key,
            "tool_calls": tool_calls or None,
            "usage": self.usage,
            "sse_chunks": self.chunks,
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "st-director"
    sys_version = ""

    config: Config  # 由 create_server 注入
    inflight = 0  # 正在处理的对话请求数，后台 worker 靠它判断是否空闲（必须操作 Handler 类属性，不能写 BoundHandler）
    last_chat_finished_at = 0.0  # 最近一次前台对话结束的单调时钟时间戳，用于错峰冷却窗口
    inflight_lock = threading.Lock()

    def log_message(self, fmt: str, *args) -> None:
        """关掉标准库默认的 stderr 访问日志，改由 _access 输出一行摘要。"""

    # ---------- 基础工具 ----------

    def _path(self) -> str:
        """同时接受 /v1/xxx 和 /xxx —— ST 不同版本 / 不同填法都会出现。"""
        path = urlsplit(self.path).path
        if len(path) > 1:
            path = path.rstrip("/")
        if path.startswith("/v1/"):
            path = path[3:]
        return path or "/"

    def _send_headers(self, status: int, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for key, value in CORS.items():
            self.send_header(key, value)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _send_json(self, status: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_headers(
            status,
            {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(payload))},
        )
        self.wfile.write(payload)

    def _oai_error(self, status: int, message: str, type_: str = "proxy_error", code: str | None = None) -> None:
        self._send_json(status, {"error": {"message": message, "type": type_, "code": code, "param": None}})

    def _parse_int_id(self, raw, label: str) -> int | None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            self._oai_error(400, f"{label} 必须是数字", "invalid_request_error")
            return None

    @staticmethod
    def _safety_context(notes: list | None) -> tuple[dict | None, str]:
        input_decision = None
        level = "standard"
        for note in notes or []:
            if isinstance(note, dict) and "safety" in note:
                input_decision = note["safety"]
            if isinstance(note, dict) and "safety_level" in note:
                level = note["safety_level"]
        return input_decision, level

    def _check_auth(self) -> bool:
        if not self.config.proxy_api_key:
            return True
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.startswith("Bearer ") else ""
        if token != self.config.proxy_api_key:
            self._oai_error(
                401,
                "Invalid API key provided to st-director proxy",
                "invalid_request_error",
                "invalid_api_key",
            )
            return False
        return True

    def _read_json_body(self) -> dict | None:
        """读请求体并解析 JSON。出错时已经回过响应，返回 None。"""
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            # 浏览器 fetch 不会这样发；真遇到就明确拒绝，而不是错位地读流
            self._oai_error(411, "Chunked request bodies are not supported", "invalid_request_error")
            self.close_connection = True
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > self.config.max_body_bytes:
            self._oai_error(413, "Request body too large", "invalid_request_error")
            self.close_connection = True
            return None
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._oai_error(400, "Invalid JSON body", "invalid_request_error")
            return None

    def _access(self, record: dict) -> None:
        request = record["request"]
        print(
            f"[{record['turn_id'][:8]}] {request['model']} -> {request['upstream_model']} "
            f"stream={request['stream']} status={record['upstream']['status']} "
            f"{record['duration_ms']}ms"
            + (f" error={record['error']['stage']}" if record["error"] else ""),
            file=sys.stderr,
            flush=True,
        )

    def _finalize(self, record: dict, ts_start: float) -> None:
        # 输出侧审核要走 director_enabled 之外——安全层是独立的，
        # 导演层是可选的（DIRECTOR_ENABLED 默认关）。审核不能跟着导演一起关掉。
        if self.config.director_enabled or self.config.output_review_enabled:
            try:
                signals = director.after_response(
                    request=record["request"],
                    response=record["response"],
                    notes=record["director"]["notes"],
                )
                if signals:
                    record["signals"] = {**(record.get("signals") or {}), **signals}
            except Exception as err:  # 钩子出错不能影响主链路
                record["director"]["notes"].append({"hook": "afterResponse", "error": str(err)})
        ts_end = time.time()
        record["ts_end"] = iso(ts_end)
        record["duration_ms"] = int((ts_end - ts_start) * 1000)
        write_turn(self.config, record)
        self._access(record)

    # ---------- 路由 ----------

    def do_OPTIONS(self) -> None:
        self._send_headers(204, {"Content-Length": "0"})

    def do_GET(self) -> None:
        path = self._path()
        if path in ("/", "/health"):
            self._send_json(200, self._health())
            return
        if not self._check_auth():
            return
        if path.startswith("/memory/"):
            self._handle_memory_get(path, parse_qs(urlsplit(self.path).query))
            return
        if path.startswith("/proactive/"):
            self._handle_proactive_get(path, parse_qs(urlsplit(self.path).query))
            return
        if path == "/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model_id,
                            "object": "model",
                            "created": 1_700_000_000,
                            "owned_by": "st-director",
                        }
                        for model_id in self.config.model_ids
                    ],
                },
            )
            return
        self._oai_error(404, f"Unknown route: GET {self.path}", "invalid_request_error", "not_found")

    def do_POST(self) -> None:
        # 先把请求体读完再鉴权 / 路由，否则这条连接没法复用
        body = self._read_json_body()
        if body is None:
            return
        if not self._check_auth():
            return
        path = self._path()
        if path == "/chat/completions":
            self._handle_chat(body)
            return
        if path.startswith("/memory/") or path == "/feedback":
            self._handle_memory_post(path, body)
            return
        if path.startswith("/proactive/"):
            self._handle_proactive_post(path, body)
            return
        self._oai_error(404, f"Unknown route: POST {self.path}", "invalid_request_error", "not_found")

    # ---------- 记忆面板 / 反馈接口 ----------

    def _header_scope(self) -> str:
        raw = (
            self.headers.get("X-St-Director-Character")
            or self.headers.get("X-St-Director-Scope")
            or ""
        )
        return unquote(raw).strip()

    def _handle_memory_get(self, path: str, query: dict) -> None:
        def first(key: str, default: str = "") -> str:
            values = query.get(key)
            return values[0] if values else default

        try:
            limit = int(first("limit", "100"))
        except ValueError:
            limit = 100
        scope = first("scope", "") or self._header_scope()
        with MemoryStore(self.config.memory_db) as store:
            if path == "/memory/facts":
                include_retracted = first("include_retracted", "1") != "0"
                strict_scope = bool(scope and scope != "*" and getattr(self.config, "memory_scope_strict", False))
                self._send_json(
                    200,
                    {
                        "facts": store.list_facts(
                            first("kind"), limit, include_retracted, scope=scope, strict_scope=strict_scope
                        )
                    },
                )
            elif path == "/memory/episodes":
                include_archived = first("include_archived", "0") == "1"
                self._send_json(
                    200,
                    {
                        "episodes": store.list_episodes(
                            limit, scope=scope, include_archived=include_archived
                        )
                    },
                )
            elif path == "/memory/open-loops":
                self._send_json(
                    200,
                    {"open_loops": store.list_open_loops(first("status", "open"), limit, scope=scope)},
                )
            elif path == "/memory/conflicts":
                self._send_json(200, {"conflicts": store.list_conflicts(True, limit)})
            elif path == "/memory/stats":
                stats = store.stats()
                if scope and scope != "*":
                    stats["relationship"] = store.get_relationship(scope=scope)
                    stats["scope"] = scope
                self._send_json(200, stats)
            elif path == "/memory/health":
                from .memory.consolidate import analyze_health

                stale_days = self.config.memory_consolidate_stale_days
                self._send_json(
                    200,
                    {
                        "scope": scope or "*",
                        "health": analyze_health(store, stale_days=stale_days, scope=scope),
                    },
                )
            elif path == "/memory/feedback-stats":
                self._send_json(200, feedback_log.summarize_feedback(self.config.log_dir, store=store))
            elif path == "/memory/intents":
                from .intent import recent_intents

                try:
                    intent_limit = max(1, int(first("limit", "20") or 20))
                except ValueError:
                    intent_limit = 20
                self._send_json(
                    200, {"intents": recent_intents(self.config.log_dir, limit=intent_limit)}
                )
            elif path == "/memory/flagged":
                # 被输出侧审核标记过的回复。不查记忆库，读的是轨迹日志。
                from .reviewlog import flagged_turns

                try:
                    flag_limit = max(1, int(first("limit", "50") or 50))
                except ValueError:
                    flag_limit = 50
                self._send_json(
                    200, {"flagged": flagged_turns(self.config.log_dir, limit=flag_limit)}
                )
            elif path == "/memory/diagnostics":
                # 最近若干轮的实时诊断摘要（模型/耗时/截断/记忆注入/上下文压缩/审核重试）
                from .reviewlog import recent_diagnostics

                try:
                    diag_limit = max(1, min(30, int(first("limit", "5") or 5)))
                except ValueError:
                    diag_limit = 5
                self._send_json(
                    200, {"turns": recent_diagnostics(self.config.log_dir, limit=diag_limit)}
                )
            elif path == "/memory/timeline":
                strict_scope = bool(scope and scope != "*" and getattr(self.config, "memory_scope_strict", False))
                as_of = first("as_of", "").strip()
                if as_of:
                    self._send_json(
                        200,
                        {
                            "as_of": as_of,
                            "scope": scope or "*",
                            "facts": store.facts_as_of(
                                as_of, scope=scope, strict_scope=strict_scope, limit=limit
                            ),
                        },
                    )
                else:
                    self._send_json(
                        200,
                        {
                            "scope": scope or "*",
                            "history": store.list_fact_history(
                                subject=first("subject", ""),
                                predicate=first("predicate", ""),
                                kind=first("kind", ""),
                                scope=scope,
                                strict_scope=strict_scope,
                                limit=limit,
                            ),
                        },
                    )
            elif path == "/memory/card":
                target_scope = scope if (scope and scope != "*") else "default"
                self._send_json(
                    200,
                    {
                        "scope": target_scope,
                        "card": store.get_compiled_card(target_scope),
                        "cards": store.list_compiled_cards(),
                    },
                )
            else:
                self._oai_error(404, f"Unknown route: GET {self.path}", "invalid_request_error", "not_found")

    def _handle_memory_post(self, path: str, body: dict) -> None:
        if path == "/feedback":
            self._handle_feedback(body)
            return

        if path == "/memory/facts":
            # 扩展注册了一个「记住这件事」的工具，它 POST 到这里。
            # 之前只有 GET，所以模型调那个工具只会拿到 404（活体契约测试抓到的）。
            with MemoryStore(self.config.memory_db) as store:
                self._handle_memory_add(store, body)
            return

        if path == "/memory/consolidate":
            from .memory.consolidate import make_consolidate_llm, run_consolidate

            payload = body if isinstance(body, dict) else {}
            mode = str(payload.get("mode") or "rule").strip().lower()
            if mode not in ("rule", "react", "hybrid"):
                self._oai_error(400, f"非法 mode: {mode!r}（仅支持 rule / react / hybrid）", "invalid_request_error")
                return
            # 接口默认 dry_run=True、mode="rule"，防止误触直接改库或消耗外部模型配额
            dry_run = bool(payload.get("dry_run", True))
            scope = str(payload.get("scope") or self._header_scope() or "")
            max_steps = max(
                1, min(20, int(payload.get("max_steps") or self.config.memory_consolidate_max_steps))
            )
            max_actions = max(
                1, min(30, int(payload.get("max_actions") or self.config.memory_consolidate_max_actions))
            )
            stale_days = max(
                1, int(payload.get("stale_days") or self.config.memory_consolidate_stale_days)
            )
            auto_drop_overdue = bool(payload.get("auto_drop_overdue", False))
            model = str(payload.get("model") or "")
            llm = None if mode == "rule" else make_consolidate_llm(self.config, model=model)
            with MemoryStore(self.config.memory_db) as store:
                report = run_consolidate(
                    store,
                    llm=llm,
                    mode=mode,
                    dry_run=dry_run,
                    scope=scope,
                    max_steps=max_steps,
                    max_actions=max_actions,
                    stale_days=stale_days,
                    auto_drop_overdue=auto_drop_overdue,
                )
            self._send_json(200, report.as_dict())
            return

        if path == "/memory/sleeptime":
            from .memory.sleeptime import run_sleeptime_cycle

            payload = body if isinstance(body, dict) else {}
            scope = str(payload.get("scope") or self._header_scope() or "")
            use_llm = payload.get("use_llm")
            use_llm_flag = None if use_llm is None else bool(use_llm)
            force = bool(payload.get("force", True))
            run_cons = bool(payload.get("run_consolidate", True))
            with MemoryStore(self.config.memory_db) as store:
                result = run_sleeptime_cycle(
                    self.config,
                    store,
                    scope=scope,
                    use_llm=use_llm_flag,
                    run_consolidate_rule=run_cons,
                    force=force,
                )
            self._send_json(200, result)
            return

        parts = [p for p in path.split("/") if p]  # ['memory', 'facts', '12', 'retract']
        with MemoryStore(self.config.memory_db) as store:
            if len(parts) == 4 and parts[1] == "facts" and parts[3] in ("retract", "edit", "restore"):
                fact_id = self._parse_int_id(parts[2], "fact id")
                if fact_id is None:
                    return
                if parts[3] == "retract":
                    ok = store.retract_fact(fact_id, str(body.get("note") or ""))
                elif parts[3] == "restore":
                    ok = store.restore_fact(fact_id, str(body.get("note") or ""))
                else:
                    ok = store.edit_fact(fact_id, body if isinstance(body, dict) else {})
                self._send_json(200, {"ok": ok, "id": fact_id})
                return
            if len(parts) == 4 and parts[1] == "episodes" and parts[3] in ("archive", "restore"):
                episode_id = self._parse_int_id(parts[2], "episode id")
                if episode_id is None:
                    return
                if parts[3] == "archive":
                    ok = store.archive_episode(episode_id, str(body.get("note") or ""))
                else:
                    ok = store.restore_episode(episode_id, str(body.get("note") or ""))
                self._send_json(200, {"ok": ok, "id": episode_id})
                return
            if len(parts) == 4 and parts[1] == "conflicts" and parts[3] in ("resolve", "reopen"):
                conflict_id = self._parse_int_id(parts[2], "conflict id")
                if conflict_id is None:
                    return
                if parts[3] == "reopen":
                    ok = store.reopen_conflict(conflict_id)
                    self._send_json(200, {"ok": ok, "id": conflict_id})
                    return
                decision = str(body.get("decision") or "")
                result = store.adjudicate(conflict_id, decision, str(body.get("note") or ""))
                if not result.get("ok"):
                    self._oai_error(400, str(result.get("error") or "裁决失败"), "invalid_request_error")
                    return
                self._send_json(200, result)
                return
            if len(parts) == 4 and parts[1] == "open-loops" and parts[3] == "close":
                loop_id = self._parse_int_id(parts[2], "loop id")
                if loop_id is None:
                    return
                ok = store.close_open_loop(
                    loop_id, str(body.get("status") or "done"), str(body.get("note") or "")
                )
                self._send_json(200, {"ok": ok, "id": loop_id})
                return
        self._oai_error(404, f"Unknown route: POST {self.path}", "invalid_request_error", "not_found")

    # ---------- 主动行为 / 定时触达 ----------

    def _handle_proactive_get(self, path: str, query: dict) -> None:
        def first(key: str, default: str = "") -> str:
            values = query.get(key)
            return values[0] if values else default

        from . import proactive

        scope = first("scope") or self._header_scope()
        strict_scope = bool(getattr(self.config, "memory_scope_strict", False))
        with MemoryStore(self.config.memory_db) as store:
            if path == "/proactive/pending":
                self._send_json(
                    200,
                    {
                        "messages": store.list_proactive(
                            first("status", "pending"), 20, scope=scope, strict_scope=strict_scope
                        )
                    },
                )
            elif path == "/proactive/state":
                now = datetime.now(timezone.utc)
                allowed, why = proactive.gate(self.config, store, now)
                candidates = proactive.find_candidates(self.config, store, now=now, scope=scope)
                self._send_json(
                    200,
                    {
                        "enabled": self.config.proactive_enabled,
                        "can_send": allowed,
                        "reason": why,
                        "candidates": [c.__dict__ for c in candidates],
                        "pending": len(store.list_proactive("pending", 50, scope=scope, strict_scope=strict_scope)),
                        "sent": len(store.list_proactive("sent", 50, scope=scope, strict_scope=strict_scope)),
                    },
                )
            else:
                self._oai_error(404, f"Unknown route: GET {self.path}", "invalid_request_error", "not_found")

    def _handle_proactive_post(self, path: str, body: dict) -> None:
        from . import proactive

        try:
            with MemoryStore(self.config.memory_db) as store:
                if path == "/proactive/plan":
                    scope = str(body.get("scope") or self._header_scope() or "")
                    result = proactive.plan(
                        self.config, store, force=bool(body.get("force")), scope=scope
                    )
                    self._send_json(200, result)
                    return
                if path == "/proactive/ack":
                    message_id = self._parse_int_id(body.get("id"), "id")
                    if message_id is None:
                        return
                    action = str(body.get("action") or "sent")
                    ok = store.set_proactive_status(message_id, action, str(body.get("note") or ""))
                    self._send_json(200, {"ok": ok, "id": message_id, "action": action})
                    return
                if path == "/proactive/reminders":
                    intent = str(body.get("intent") or "").strip()
                    due = str(body.get("due") or "").strip()
                    if not intent or not due:
                        self._oai_error(400, "需要 intent 和 due（YYYY-MM-DD）", "invalid_request_error")
                        return
                    scope = str(body.get("scope") or self._header_scope() or "default")
                    added = store.add_open_loops(
                        "manual",
                        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                        [{"subject": "用户", "intent": intent, "due": due}],
                        scope=scope,
                    )
                    self._send_json(200, {"added": added, "intent": intent, "due": due, "scope": scope})
                    return
                if path == "/proactive/draft":
                    message_id = self._parse_int_id(body.get("id"), "id")
                    if message_id is None:
                        return
                    message = store.get_proactive(message_id)
                    if not message:
                        self._oai_error(404, f"没有 #{message_id} 这条主动消息", "invalid_request_error")
                        return
                    draft = proactive.draft_message(self.config, message)
                    store.set_proactive_draft(message_id, draft)
                    self._send_json(200, {"id": message_id, "draft": draft})
                    return
        except Exception as err:  # 主动行为出错不能影响对话
            self._oai_error(500, f"proactive 出错：{type(err).__name__}: {err}")
            return
        self._oai_error(404, f"Unknown route: POST {self.path}", "invalid_request_error", "not_found")

    def _handle_memory_add(self, store, body: dict) -> None:
        """手动记一条事实（扩展的「记住这件事」工具 / 面板）。

        只给 statement 时，谓词和取值用固定占位（备注 / 整句），这样去重和冲突判定仍然成立。
        护栏只挑一条：**不许写「用户是 AI」这类身份猜测**——那正是「角色自称 chatbot」
        自强化循环的起点（见 docs/memory.md）。其余护栏需要原文，这里没有。
        """
        from .memory.extract import _is_ai_identity
        from .memory.store import ALLOWED_KINDS, normalize, now_iso

        kind = str(body.get("kind") or "user_preference").strip()
        if kind not in ALLOWED_KINDS:
            self._oai_error(400, f"kind 只能是 {ALLOWED_KINDS}", "invalid_request_error")
            return
        statement = normalize(body.get("statement"))
        if not statement:
            self._oai_error(400, "statement 不能为空", "invalid_request_error")
            return
        if len(statement) > 300:
            self._oai_error(400, "statement 太长（上限 300 字）", "invalid_request_error")
            return

        subject = normalize(body.get("subject")) or "用户"
        predicate = normalize(body.get("predicate")) or "备注"
        obj = normalize(body.get("object")) or statement
        if _is_ai_identity(subject, predicate, obj):
            self._oai_error(400, "这是对助手的身份猜测，不是用户的事实，拒绝写入", "invalid_request_error")
            return

        try:
            confidence = float(body.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.7
        scope = str(body.get("scope") or self._header_scope() or "default")
        result = store.add_facts(
            "tool:remember",
            now_iso(),
            [
                {
                    "kind": kind,
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "statement": statement,
                    "confidence": min(1.0, max(0.0, confidence)),
                }
            ],
            scope=scope,
            strict_scope=bool(getattr(self.config, "memory_scope_strict", False)),
        )
        self._send_json(
            200,
            {
                "ok": True,
                "added": result.added,
                "duplicates": result.duplicates,
                "conflicts": result.conflicts,
                "statement": statement,
            },
        )

    def _handle_feedback(self, body: dict) -> None:
        action = str(body.get("action") or "").strip()
        if not action:
            self._oai_error(400, "feedback 需要 action 字段", "invalid_request_error")
            return
        assistant_text = str(body.get("assistant_text") or "")
        record = feedback_log.find_turn(self.config.log_dir, assistant_text) if assistant_text else None
        entry = {
            "action": action,
            "turn_id": record.get("turn_id") if record else None,
            "matched": record is not None,
            "assistant_sha1": feedback_log.content_sha1(assistant_text) if assistant_text else None,
            "swipe_index": body.get("swipe_index"),
            "swipe_count": body.get("swipe_count"),
            "note": body.get("note"),
            "source": str(body.get("source") or "st-extension"),
        }
        path = feedback_log.append_feedback(self.config, entry)
        self._send_json(200, {"ok": True, "turn_id": entry["turn_id"], "matched": entry["matched"], "file": path.name})

    def _health(self) -> dict:
        return {
            "status": "ok",
            "uptime_s": int(time.time() - STARTED_AT),
            **self.config.summary(),
        }

    # ---------- chat/completions ----------

    def _handle_chat(self, incoming: dict) -> None:
        with Handler.inflight_lock:
            Handler.inflight += 1
        try:
            self._handle_chat_inner(incoming)
        finally:
            with Handler.inflight_lock:
                Handler.inflight = max(0, Handler.inflight - 1)
                Handler.last_chat_finished_at = time.monotonic()

    def _handle_chat_inner(self, incoming: dict) -> None:
        config = self.config
        ts_start = time.time()
        turn_id = new_turn_id()

        body = incoming
        notes: list = []
        scope = director.resolve_scope(body, config, self._header_scope())
        # before_request 里做三件事：意图识别、工具路由、记忆注入。
        # 三者各自独立开关——意图识别和工具路由不该依赖记忆注入开不开
        # （记忆注入默认就是关的，挂在它下面等于这两个功能默认也是关的）。
        if (
            config.director_enabled
            or config.memory_inject
            or config.intent_enabled
            or config.tool_routing_enabled
            or getattr(config, "time_inject", False)
            or getattr(config, "cache_stabilize_prefix", False)
            or getattr(config, "context_max_history_chars", 0) > 0
        ):
            try:
                result = director.before_request(
                    body=body, turn_id=turn_id, config=config, scope=scope
                )
                if result.get("body") is not None:
                    body = result["body"]
                notes = list(result.get("notes") or [])
            except Exception as err:  # 钩子出错不能影响主链路
                notes.append({"hook": "beforeRequest", "error": str(err)})

        requested_model = body.get("model")
        upstream_model = resolve_model(config, requested_model)
        forward_body, injected_upstream_keys = apply_upstream_options(
            config, {**body, "model": upstream_model}
        )
        stream = bool(forward_body.get("stream"))

        # 安全边界：先判定，再决定是注入指令还是直接返回固定话术
        decision = safety.evaluate(config, forward_body.get("messages") or [])
        if decision.action != "fixed":
            forward_body["messages"] = safety.apply_to_messages(
                forward_body.get("messages") or [],
                decision,
                position=config.inject_position,
            )
        # 输入侧的判定结果留给输出侧审核：要知道「用户在表达轻生」才能检查
        # 模型的回复有没有接住（安全闭环）。
        notes.append({"safety": decision.as_signal()})
        notes.append({"safety_level": decision.level})

        request_record = {
            "model": requested_model,
            "upstream_model": upstream_model,
            "stream": stream,
            "params": pick_params(forward_body),
        }
        if config.log_prompts:
            request_record["messages"] = forward_body.get("messages")
        else:
            request_record["summary"] = director.summarize_request(forward_body)

        record_signals: dict | None = None
        for note in notes:
            if isinstance(note, dict) and "intent" in note:
                record_signals = record_signals or {}
                for key in ("intent", "intent_source", "intent_confidence", "intent_reason"):
                    if key in note:
                        record_signals[key] = note[key]
        if decision.action != "none":
            record_signals = record_signals or {}
            record_signals["safety"] = decision.as_signal()

        record = {
            "schema": SCHEMA,
            "turn_id": turn_id,
            "ts_start": iso(ts_start),
            "ts_end": None,
            "duration_ms": None,
            "conv_fingerprint": director.fingerprint(body),
            "client": {
                "ip": self.client_address[0] if self.client_address else None,
                "ua": self.headers.get("User-Agent"),
                # 调用方可以带 X-St-Director-Source 标注自己（预检脚本、未来的 ST 扩展）
                "source": self.headers.get("X-St-Director-Source"),
                **({"scope": scope} if scope != "default" else {}),
            },
            "request": request_record,
            "director": {"enabled": config.director_enabled, "notes": notes},
            "upstream": {"base_url": config.upstream_base_url, "status": None},
            "response": None,
            "signals": record_signals,
            "error": None,
        }

        # 明确危机：不调用上游，直接返回固定话术；日志默认脱敏，且不写记忆库
        if decision.action == "fixed":
            text = safety.crisis_response(config)
            if config.log_prompts and config.safety_redact:
                record["request"]["messages"] = safety.redact_messages(
                    forward_body.get("messages") or []
                )
            completion_id = f"safety-{turn_id[:8]}"
            record["response"] = {
                "id": completion_id,
                "model": upstream_model,
                "finish_reason": "stop",
                "content": text,
                "reasoning_content": None,
                "reasoning_source_key": None,
                "tool_calls": None,
                "usage": None,
            }
            self._finalize(record, ts_start)
            self._send_synthetic(text, upstream_model, stream, completion_id)
            return

        try:
            resp, status, forward_body = self._open_chat_upstream(
                config, forward_body, injected_upstream_keys
            )
        except Exception as err:  # URLError / 超时 / 连接被拒
            record["error"] = {"stage": "upstream_connect", "message": str(err) or repr(err)}
            self._finalize(record, ts_start)
            advice = diagnose.classify_upstream_error(None)
            self._oai_error(
                502, f"{advice}（原始错误：{record['error']['message']}）", "upstream_error"
            )
            return

        record["upstream"]["status"] = status

        # 上游报错：原样把状态码和 body 透传给 ST，并记进日志
        if not 200 <= status < 300:
            raw = self._read_all(resp)
            record["error"] = {
                "stage": "upstream_response",
                "message": f"upstream returned {status}",
                "body": truncate(raw.decode("utf-8", "replace"), 4000),
            }
            self._finalize(record, ts_start)
            self._send_upstream_error(status, raw)
            return

        if stream:
            self._stream_to_client(resp, record, ts_start, forward_body=forward_body)
            return

        raw = b""
        try:
            raw = self._read_all(resp)
        except Exception as err:
            record["error"] = {"stage": "upstream_body", "message": str(err) or repr(err)}

        parsed = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                record["error"] = {
                    "stage": "parse",
                    "message": "upstream returned non-JSON body",
                    "body": truncate(raw.decode("utf-8", "replace"), 4000),
                }
        record["response"] = extract_response(parsed) if isinstance(parsed, dict) else None

        # 空回复自动兜底重试：上游返回空正文且无 tool_calls（例如 Qwen3 思考耗尽 max_tokens）时，
        # 自动关思考并抬高 max_tokens 重试一次，避免用户白等几十秒只收到空白消息。
        if (
            getattr(config, "output_empty_retry_enabled", True)
            and isinstance(record.get("response"), dict)
            and not (record["response"].get("content") or "").strip()
            and not record["response"].get("tool_calls")
        ):
            raw, record = self._maybe_retry_empty(record, forward_body, raw)

        # 输出侧审核 + 可选重试。必须在把响应发给客户端**之前**做完：
        # 流式路径只能在首段缓冲窗口内重试（见 _stream_to_client）。
        if config.output_review_enabled:
            prev_assistant = self._recent_assistant_texts(forward_body.get("messages"))
            review_result = self._review_output(record, previous_assistant=prev_assistant)
            if review_result.get("blocked"):
                raw, record = self._maybe_retry(
                    record, forward_body, raw, ts_start, previous_assistant=prev_assistant
                )

        self._finalize(record, ts_start)
        self._send_bytes(status, raw, resp.headers.get("Content-Type"))

    @staticmethod
    def _open_chat_upstream(
        config: Config, body: dict, injected_keys: list[str] | None = None
    ):
        """发起对话上游请求；若代理注入的思考控制字段被上游 400/422 拒绝，自动降级重试。"""
        payload = dict(body)
        remaining = list(injected_keys or [])
        tried_template_kwarg = "chat_template_kwargs" in payload

        while True:
            resp, status = open_upstream(config, payload)
            if status not in (400, 422) or not remaining:
                return resp, status, payload

            next_payload = dict(payload)
            if "reasoning_effort" in remaining and "reasoning_effort" in next_payload:
                dropped = next_payload.pop("reasoning_effort", None)
                remaining.remove("reasoning_effort")
                if dropped == "none" and not tried_template_kwarg:
                    next_payload["chat_template_kwargs"] = {"enable_thinking": False}
                    remaining.append("chat_template_kwargs")
                    tried_template_kwarg = True
            elif "chat_template_kwargs" in remaining and "chat_template_kwargs" in next_payload:
                next_payload.pop("chat_template_kwargs", None)
                remaining.remove("chat_template_kwargs")
            else:
                return resp, status, payload

            try:
                resp.close()
            except Exception:
                pass
            payload = next_payload

    @staticmethod
    def _build_empty_retry_body(forward_body: dict, config: Config) -> tuple[dict, list[str]]:
        """构造空回复兜底重试请求：优先翻倍抬高 max_tokens 给思考+正文留足预算。

        不默认强塞 `reasoning_effort="none"`：实测本机 Ollama qwen3:4b 设 `none` 会关闭
        `<think>` 分离解析，反而让大段内心推理直接泄进正文；仅当预算已达 4096 上限仍烧光
        或显式配置了 `UPSTREAM_DISABLE_THINKING` 时才关闭思考。
        """
        retry_body = dict(forward_body)
        injected: list[str] = []

        token_key = "max_completion_tokens" if "max_completion_tokens" in retry_body else "max_tokens"
        cur = retry_body.get(token_key)
        try:
            cur_val = int(cur) if cur is not None else 0
        except (TypeError, ValueError):
            cur_val = 0
        target = min(4096, max(cur_val * 2, 2048))
        raised_budget = cur_val < target
        if raised_budget:
            retry_body[token_key] = target

        if getattr(config, "upstream_disable_thinking", False):
            retry_body.pop("reasoning_effort", None)
            retry_body["chat_template_kwargs"] = {"enable_thinking": False}
            injected.append("chat_template_kwargs")
        elif not raised_budget:
            retry_body.pop("chat_template_kwargs", None)
            retry_body["reasoning_effort"] = "none"
            injected.append("reasoning_effort")
        return retry_body, injected

    def _maybe_retry_empty(self, record: dict, forward_body: dict, raw: bytes):
        """非流式空回复兜底重试（典型场景：Qwen3 思考烧光 max_tokens 导致正文为空）。"""
        config = self.config
        first_resp = record.get("response") or {}
        meta = {
            "first_finish_reason": first_resp.get("finish_reason"),
            "first_reasoning_chars": len(first_resp.get("reasoning_content") or ""),
        }
        retry_body, injected = self._build_empty_retry_body(forward_body, config)
        try:
            resp2, status2, _ = self._open_chat_upstream(config, retry_body, injected)
        except Exception as err:
            record["director"]["notes"].append(
                {"hook": "emptyReplyFallback", "retry": False, "reason": f"空回复重试失败：{err}", **meta}
            )
            return raw, record

        try:
            raw2 = self._read_all(resp2)
        finally:
            try:
                resp2.close()
            except Exception:
                pass

        if not 200 <= status2 < 300:
            record["director"]["notes"].append(
                {"hook": "emptyReplyFallback", "retry": False, "reason": f"空回复重试上游返回 {status2}", **meta}
            )
            return raw, record

        try:
            parsed2 = json.loads(raw2.decode("utf-8")) if raw2 else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed2 = None

        response2 = extract_response(parsed2) if isinstance(parsed2, dict) else None
        if not response2 or not (response2.get("content") or "").strip():
            if not isinstance(record.get("signals"), dict):
                record["signals"] = {}
            record["signals"]["empty_reply_retried"] = True
            record["signals"]["empty_reply_retry_fixed"] = False
            record["director"]["notes"].append(
                {"hook": "emptyReplyFallback", "retry": True, "fixed": False, **meta}
            )
            return raw, record

        if not isinstance(record.get("signals"), dict):
            record["signals"] = {}
        record["signals"]["empty_reply_retried"] = True
        record["signals"]["empty_reply_retry_fixed"] = True
        record["response"] = response2
        record["retry_count"] = record.get("retry_count", 0) + 1
        record["director"]["notes"].append(
            {"hook": "emptyReplyFallback", "retry": True, "fixed": True, **meta}
        )
        return raw2, record

    @staticmethod
    def _recent_assistant_texts(messages: list | None, limit: int = 3) -> list[str]:
        """提取最后一条 user 之前最近 `limit` 条非空助手回复（按从近到远排序），用于相邻及隔轮（A-B-A）复读检测。"""
        if not isinstance(messages, list) or not messages or limit <= 0:
            return []
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user_idx = idx
                break
        search_end = last_user_idx if last_user_idx >= 0 else len(messages)
        found: list[str] = []
        for idx in range(search_end - 1, -1, -1):
            msg = messages[idx]
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            text = content_to_text(msg.get("content")).strip()
            if text:
                found.append(text)
                if len(found) >= limit:
                    break
        return found

    @staticmethod
    def _last_assistant_text(messages: list | None) -> str:
        """从对话上下文里提取上一条助手回复文本（用于多轮自复读检测）。

        只看最后一条 `user` 消息之前的最近一条非空 `assistant` 消息，
        避免把 ST 续写（Continue / prefill）末尾的 `assistant` 当作上一轮回复。
        """
        recent = Handler._recent_assistant_texts(messages, limit=1)
        return recent[0] if recent else ""

    @staticmethod
    def _build_retry_body(
        forward_body: dict,
        first_content: str,
        kinds: list[str],
        *,
        position: str = "tail_system",
    ) -> dict:
        """构造输出审核未通过时的重试请求体。

        - 含 `repetition` 时给出明确的防复读纠正指令，并把重试请求的 `presence_penalty`
          至少抬高到 0.8 以跳出复读吸引子；若仅因 `repetition` 触发，不把刚复读出的坏回复
          再拼进 assistant 历史，避免在上下文里把复读模板再强化一遍。
        - 其他问题（ooc / content / safety_gap）沿用「原消息 + 坏回复 + 纠正指令」结构。
        """
        kinds_text = "、".join(kinds)
        has_repetition = "repetition" in kinds
        if has_repetition:
            correction_text = (
                f"【纠正】你刚才的回复与上一轮高度重复（{kinds_text}），没有回应对方最新这句话。"
                "请直接针对对方最新内容，用角色身份重新自然回复一次，换一种全新的表达与动作描写，"
                "绝不要照抄或复述上一轮的句子。不要提及 AI、系统、提示词、记忆或任何内部机制，"
                "也不要替对方说话。保持你一贯的语气和分寸。"
            )
        else:
            correction_text = (
                f"【纠正】你刚才的回复有问题（{kinds_text}），请用角色身份重新回答一次。"
                "不要提及 AI、系统、提示词、记忆或任何内部机制，"
                "也不要替对方说话。保持你一贯的语气和分寸。"
            )

        base_messages = list(forward_body.get("messages") or [])
        if has_repetition and kinds == ["repetition"]:
            messages = director.inject_system_messages(
                base_messages, [correction_text], position=position
            )
        else:
            messages = [
                *base_messages,
                {"role": "assistant", "content": first_content},
                {"role": "system", "content": correction_text},
            ]

        retry_body = {**forward_body, "messages": messages}
        if has_repetition:
            try:
                cur_pp = float(retry_body.get("presence_penalty") or 0.0)
            except (TypeError, ValueError):
                cur_pp = 0.0
            if cur_pp < 0.8:
                retry_body["presence_penalty"] = 0.8
        return retry_body

    def _review_output(
        self, record: dict, *, previous_assistant: str | list[str] | None = None
    ) -> dict:
        """输出侧审核。只检测，不改台词。

        两条路径都要过这一关：流式和非流式。非流式还能重试（见 _maybe_retry），
        流式在开启 STREAM_REVIEW_BUFFER_CHARS 时可在首段窗口内重试。

        返回审核结果；出错时返回空结果，审核失败不能阻断对话。
        """
        config = self.config
        response = record.get("response") or {}
        content = response.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            return {}

        if previous_assistant is None:
            previous_assistant = self._recent_assistant_texts((record.get("request") or {}).get("messages"))

        try:
            from .review import DEFAULT_REPETITION_THRESHOLD, review as review_output

            input_decision, level = self._safety_context(record["director"]["notes"])
            rep_threshold = float(
                getattr(config, "output_repetition_threshold", DEFAULT_REPETITION_THRESHOLD)
            )
            result = review_output(
                content,
                level=level,
                input_decision=input_decision,
                previous_assistant=previous_assistant or None,
                repetition_threshold=rep_threshold,
            )
        except Exception as err:  # 审核出错不阻断
            record["director"]["notes"].append({"hook": "outputReview", "error": str(err)})
            return {}

        # 注意：record["signals"] 可能是 None（没有触发安全事件时就是 None），
        # setdefault 对「key 存在但值是 None」不生效，所以要显式判。
        if not isinstance(record.get("signals"), dict):
            record["signals"] = {}
        record["signals"].update(result.as_signal())
        if not result.findings:
            record["signals"]["review_clean"] = True
            record["director"]["notes"].append({"hook": "outputReview", "blocked": False, "kinds": []})
            return result.as_dict()
        record["signals"]["review_detail"] = [f.as_dict() for f in result.findings][:5]
        if not result.blocked:
            record["director"]["notes"].append(
                {"hook": "outputReview", "blocked": False, "kinds": result.kinds}
            )
        return result.as_dict()

    def _maybe_retry(
        self,
        record: dict,
        forward_body: dict,
        raw: bytes,
        ts_start: float,
        *,
        previous_assistant: str | list[str] | None = None,
    ):
        """输出侧审核不通过时，重新请求一次上游。

        只在**非流式**下有意义：流式的字节已经发给客户端了，收不回来。
        流式若要重试需配置 `STREAM_REVIEW_BUFFER_CHARS > 0`。

        重试的做法是追加一条纠正指令，而不是改写原回复——**导演不写台词**。
        纠正指令告诉模型「你刚才那句出戏/复读了，请用角色身份重新回答」，具体怎么改是
        上游模型和角色卡的事。

        返回 (最终给客户端的 raw, 更新后的 record)。
        """
        config = self.config
        response = record.get("response") or {}
        content = response.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            return raw, record

        from .review import DEFAULT_REPETITION_THRESHOLD, review as review_output

        if previous_assistant is None:
            previous_assistant = self._recent_assistant_texts(forward_body.get("messages"))
        rep_threshold = float(
            getattr(config, "output_repetition_threshold", DEFAULT_REPETITION_THRESHOLD)
        )

        input_decision, level = self._safety_context(record["director"]["notes"])
        result = review_output(
            content,
            level=level,
            input_decision=input_decision,
            previous_assistant=previous_assistant or None,
            repetition_threshold=rep_threshold,
        )
        record["director"]["notes"].append(
            {"hook": "outputReview", "blocked": True, "kinds": result.kinds}
        )

        if not config.output_retry_enabled:
            record["director"]["notes"].append(
                {"hook": "outputReview", "retry": False, "reason": "重试未开启"}
            )
            return raw, record

        if record["request"].get("stream"):
            # 流式下字节已经发出去了，收不回来
            record["director"]["notes"].append(
                {"hook": "outputReview", "retry": False, "reason": "流式响应已发出，无法重试"}
            )
            return raw, record

        if record.get("retry_count", 0) >= config.output_retry_max:
            return raw, record

        retry_body = self._build_retry_body(
            forward_body,
            content,
            result.kinds,
            position=getattr(config, "inject_position", "tail_system"),
        )

        try:
            resp2, status2 = open_upstream(config, retry_body)
        except Exception as err:
            record["director"]["notes"].append(
                {"hook": "outputReview", "retry": False, "reason": f"重试请求失败：{err}"}
            )
            return raw, record

        try:
            raw2 = self._read_all(resp2)
        finally:
            try:
                resp2.close()
            except Exception:
                pass

        if not 200 <= status2 < 300:
            record["director"]["notes"].append(
                {"hook": "outputReview", "retry": False, "reason": f"重试上游返回 {status2}"}
            )
            return raw, record

        try:
            parsed2 = json.loads(raw2.decode("utf-8")) if raw2 else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed2 = None

        response2 = extract_response(parsed2) if isinstance(parsed2, dict) else None
        if not response2 or not (response2.get("content") or "").strip():
            record["director"]["notes"].append(
                {"hook": "outputReview", "retry": False, "reason": "重试返回空内容"}
            )
            return raw, record

        # 重试的结果也要审一遍——模型可能第二次还是错的
        try:
            second = review_output(
                response2["content"],
                level=level,
                input_decision=input_decision,
                previous_assistant=previous_assistant or None,
                repetition_threshold=rep_threshold,
            )
        except Exception:
            second = None
        if second is not None:
            # review_kinds / review_blocked 反映**最终**状态（重试后的那条回复），
            # review_detail 保留第一次的发现——那是「发生过什么」的记录。
            # 两者混在一起会让人误以为重试后还出着戏。
            first_detail = record["signals"].get("review_detail") or []
            record["signals"].update(second.as_signal())
            record["signals"]["review_retried"] = True
            record["signals"]["review_retry_fixed"] = not second.blocked
            record["signals"]["review_first_detail"] = first_detail[:5]
            if second.blocked:
                record["director"]["notes"].append(
                    {"hook": "outputReview", "retry": True, "still_blocked": True}
                )

        record["response"] = response2
        record["retry_count"] = record.get("retry_count", 0) + 1
        record["director"]["notes"].append(
            {"hook": "outputReview", "retry": True, "kinds": result.kinds}
        )
        return raw2, record

    def _send_synthetic(self, text: str, model: str | None, stream: bool, completion_id: str) -> None:
        """不调用上游，直接把固定话术按 OpenAI 兼容格式返回（流式 / 非流式都支持）。"""
        if not stream:
            self._send_json(200, safety.synthetic_completion(text, model, completion_id))
            return

        self._send_headers(200, _SSE_HEADERS)
        self.wfile.flush()
        try:
            for chunk in safety.synthetic_stream(text, model, completion_id):
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _send_upstream_error(self, status: int, raw: bytes) -> None:
        """把上游错误翻译成可操作的提示再返回给 ST。

        ST 只会把 error.message 显示出来，所以把可操作提示放在那里，
        原始错误挪到 upstream_message（ST 忽略这个字段，日志里也有完整副本）。
        """
        text = raw.decode("utf-8", "replace")
        advice = diagnose.classify_upstream_error(status, text)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
            original = obj["error"].get("message")
            obj["error"]["message"] = advice
            obj["error"]["upstream_message"] = original
        else:
            obj = {
                "error": {
                    "message": advice,
                    "type": "upstream_error",
                    "code": status,
                    "param": None,
                    "upstream_message": text[:500],
                }
            }
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_headers(
            status,
            {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(payload))},
        )
        self.wfile.write(payload)

    @staticmethod
    def _read_all(resp) -> bytes:
        try:
            return resp.read()
        finally:
            try:
                resp.close()
            except Exception:
                pass

    def _send_bytes(self, status: int, raw: bytes, content_type: str | None) -> None:
        self._send_headers(
            status,
            {
                "Content-Type": content_type or "application/json; charset=utf-8",
                "Content-Length": str(len(raw)),
            },
        )
        self.wfile.write(raw)

    STREAM_SAFETY_CARE_SUFFIX = (
        "\n\n……如果你现在真的很难受，请别一个人扛着。"
        "可以联系身边信任的人，或拨打全国心理援助热线 12356（紧急情况请拨打 120）。"
    )

    @staticmethod
    def _split_sse_done(chunk: bytes) -> tuple[bytes, bytes]:
        """将 SSE 块按 `data: [DONE]` 切开，方便在流末尾补发安全关怀 chunk 再放行 [DONE]。"""
        marker = b"data: [DONE]"
        idx = chunk.find(marker)
        if idx < 0:
            return chunk, b""
        return chunk[:idx], chunk[idx:]

    def _stream_to_client(
        self, resp, record: dict, ts_start: float, *, forward_body: dict | None = None
    ) -> None:
        """把上游 SSE 原样转给客户端，同时旁路拼装一份完整响应写日志。

        支持两项可选流式保护（默认零延迟透传）：
        1. `STREAM_REVIEW_BUFFER_CHARS > 0`：先缓冲首段若干字符做硬出戏 / 内容越界检测，
           命中且开启 `OUTPUT_RETRY_ENABLED` 时可在发往客户端前无缝重试。
        2. `STREAM_SAFETY_APPEND=true`：输入侧触发危机/轻生关怀但流式回复未接住（safety_gap）时，
           在 `data: [DONE]` 之前补发一条温和的关怀提示 chunk。
        """
        config = self.config
        self._send_headers(200, _SSE_HEADERS)
        self.wfile.flush()

        def write_chunk(data: bytes) -> None:
            if not data:
                return
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            self.wfile.flush()

        input_decision, level = self._safety_context(record["director"]["notes"])

        hold_done = bool(
            config.output_review_enabled
            and getattr(config, "stream_safety_append", False)
            and isinstance(input_decision, dict)
            and input_decision.get("triggered")
        )
        buffer_chars = (
            max(0, int(getattr(config, "stream_review_buffer_chars", 0)))
            if config.output_review_enabled
            else 0
        )
        empty_retry_enabled = (
            bool(getattr(config, "output_empty_retry_enabled", True)) and forward_body is not None
        )
        prev_assistant = self._recent_assistant_texts(
            (forward_body or {}).get("messages") if isinstance(forward_body, dict) else None
        )
        if not prev_assistant:
            prev_assistant = self._recent_assistant_texts((record.get("request") or {}).get("messages"))

        assembler = SseAssembler()
        buffering = buffer_chars > 0
        buffered_chunks: list[bytes] = []
        held_done = b""
        retried_stream = False
        retried_empty = False
        first_empty_meta: dict = {}
        first_prefix_detail: list[dict] = []
        client_disconnected = False

        def emit_chunk(data: bytes) -> None:
            nonlocal held_done
            should_hold_done = hold_done or (
                empty_retry_enabled
                and not retried_empty
                and not assembler.content.strip()
                and not assembler.tool_calls
            )
            if should_hold_done:
                before, done_part = self._split_sse_done(data)
                if before:
                    write_chunk(before)
                if done_part:
                    held_done += done_part
            else:
                write_chunk(data)

        def maybe_retry_empty() -> bool:
            """流式响应结束时正文仍为空且无 tool_calls（如思考耗尽 max_tokens），关思考重拉新流。"""
            nonlocal resp, assembler, buffering, buffered_chunks, held_done, retried_empty, first_empty_meta
            if not (empty_retry_enabled and not retried_empty and forward_body is not None):
                return False
            if assembler.content.strip() or assembler.tool_calls:
                return False

            first_res = assembler.result()
            first_empty_meta = {
                "first_finish_reason": first_res.get("finish_reason"),
                "first_reasoning_chars": len(first_res.get("reasoning_content") or ""),
            }
            retry_body, injected = self._build_empty_retry_body(forward_body, config)
            try:
                resp2, status2, _ = self._open_chat_upstream(config, retry_body, injected)
            except Exception as err:
                record["director"]["notes"].append(
                    {
                        "hook": "emptyReplyFallback",
                        "retry": False,
                        "stream": True,
                        "reason": f"流式空回复重试失败：{err}",
                        **first_empty_meta,
                    }
                )
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            if not 200 <= status2 < 300:
                try:
                    resp2.close()
                except Exception:
                    pass
                record["director"]["notes"].append(
                    {
                        "hook": "emptyReplyFallback",
                        "retry": False,
                        "stream": True,
                        "reason": f"流式空回复重试上游返回 {status2}",
                        **first_empty_meta,
                    }
                )
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            try:
                resp.close()
            except Exception:
                pass
            resp = resp2
            assembler = SseAssembler()
            buffered_chunks.clear()
            held_done = b""
            buffering = buffer_chars > 0
            retried_empty = True
            return True

        def maybe_retry_buffered() -> bool:
            """在首段缓冲窗口内检查硬出戏/越界/高复读；命中且允许重试时切换至新上游流。"""
            nonlocal resp, assembler, buffering, buffered_chunks, retried_stream, first_prefix_detail
            if not buffering:
                return False
            buffering = False
            if not buffered_chunks:
                return False
            if not (config.output_retry_enabled and forward_body is not None and not retried_stream):
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            text = assembler.content
            if not text.strip():
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            try:
                from .review import DEFAULT_REPETITION_THRESHOLD, review as review_output

                rep_threshold = float(
                    getattr(config, "output_repetition_threshold", DEFAULT_REPETITION_THRESHOLD)
                )
                # 首段只看硬出戏、内容越界与首段高度复读；safety_gap 要等整段说完才能判定
                prefix_result = review_output(
                    text,
                    level=level,
                    input_decision=None,
                    previous_assistant=prev_assistant or None,
                    repetition_threshold=rep_threshold,
                    prefix_mode=True,
                )
            except Exception:
                prefix_result = None

            if prefix_result is None or not prefix_result.blocked:
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            retry_body = self._build_retry_body(
                forward_body,
                text,
                prefix_result.kinds,
                position=getattr(config, "inject_position", "tail_system"),
            )
            try:
                resp2, status2 = open_upstream(config, retry_body)
            except Exception as err:
                record["director"]["notes"].append(
                    {"hook": "outputReview", "retry": False, "stream_buffered": True, "reason": f"流式重试失败：{err}"}
                )
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            if not 200 <= status2 < 300:
                try:
                    resp2.close()
                except Exception:
                    pass
                record["director"]["notes"].append(
                    {"hook": "outputReview", "retry": False, "stream_buffered": True, "reason": f"流式重试上游返回 {status2}"}
                )
                for pending in buffered_chunks:
                    emit_chunk(pending)
                buffered_chunks.clear()
                return False

            try:
                resp.close()
            except Exception:
                pass
            resp = resp2
            first_prefix_detail = [f.as_dict() for f in prefix_result.findings][:5]
            assembler = SseAssembler()
            buffered_chunks.clear()
            retried_stream = True
            return True

        try:
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    if maybe_retry_empty():
                        continue
                    if buffering and maybe_retry_buffered():
                        continue
                    break
                assembler.push(chunk)
                if buffering:
                    buffered_chunks.append(chunk)
                    if len(assembler.content) >= buffer_chars:
                        if maybe_retry_buffered():
                            continue
                else:
                    emit_chunk(chunk)
        except (BrokenPipeError, ConnectionResetError) as err:
            record["error"] = {"stage": "stream", "message": "client disconnected", "detail": str(err)}
            self.close_connection = True
            client_disconnected = True
        except Exception as err:
            record["error"] = {"stage": "stream", "message": str(err) or repr(err)}
        finally:
            try:
                resp.close()
            except Exception:
                pass

        record["response"] = assembler.result()
        if retried_empty:
            fixed = bool((record["response"].get("content") or "").strip())
            if not isinstance(record.get("signals"), dict):
                record["signals"] = {}
            record["signals"]["empty_reply_retried"] = True
            record["signals"]["empty_reply_retry_fixed"] = fixed
            record["retry_count"] = record.get("retry_count", 0) + 1
            record["director"]["notes"].append(
                {
                    "hook": "emptyReplyFallback",
                    "retry": True,
                    "stream": True,
                    "fixed": fixed,
                    **first_empty_meta,
                }
            )
        review_result: dict = {}
        if config.output_review_enabled:
            review_result = self._review_output(record, previous_assistant=prev_assistant)
            if retried_stream:
                if not isinstance(record.get("signals"), dict):
                    record["signals"] = {}
                record["signals"]["review_retried"] = True
                record["signals"]["review_retry_fixed"] = not review_result.get("blocked")
                record["signals"]["review_first_detail"] = first_prefix_detail
                record["director"]["notes"].append(
                    {"hook": "outputReview", "retry": True, "stream_buffered": True}
                )
            elif review_result.get("blocked"):
                record["director"]["notes"].append(
                    {
                        "hook": "outputReview",
                        "retry": False,
                        "reason": "流式响应已发出，无法重试",
                    }
                )

        if not client_disconnected:
            try:
                if hold_done and "safety_gap" in (review_result.get("kinds") or []):
                    care_chunk = (
                        b"data: "
                        + json.dumps(
                            {
                                "id": record["response"].get("id") or f"safety-{record['turn_id'][:8]}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": record["response"].get("model") or record["request"].get("upstream_model"),
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": self.STREAM_SAFETY_CARE_SUFFIX},
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        ).encode("utf-8")
                        + b"\n\n"
                    )
                    write_chunk(care_chunk)
                    existing_content = record["response"].get("content") or ""
                    record["response"]["content"] = existing_content + self.STREAM_SAFETY_CARE_SUFFIX
                    if not isinstance(record.get("signals"), dict):
                        record["signals"] = {}
                    record["signals"]["review_safety_appended"] = True
                if held_done:
                    write_chunk(held_done)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        self._finalize(record, ts_start)


def create_server(config: Config) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"config": config})
    server = ThreadingHTTPServer((config.host, config.port), handler)
    server.daemon_threads = True
    return server


def _inflight() -> int:
    with Handler.inflight_lock:
        return Handler.inflight


def _background_can_run(config: Config, *, now: float | None = None) -> bool:
    """前后台错峰让路判定：无前台对话进行中，且距离上一轮对话结束已满静默冷却窗口才允许后台调模型。"""
    idle_s = max(0.0, float(getattr(config, "background_idle_seconds", 0.0) or 0.0))
    cur = time.monotonic() if now is None else now
    with Handler.inflight_lock:
        if Handler.inflight > 0:
            return False
        finished_at = Handler.last_chat_finished_at
    if idle_s > 0.0 and finished_at > 0.0 and (cur - finished_at) < idle_s:
        return False
    return True


def run(config: Config) -> int:
    server = create_server(config)

    stop = threading.Event()
    worker: threading.Thread | None = None
    proactive_worker: threading.Thread | None = None
    if config.proactive_enabled:
        from .proactive import run_worker as run_proactive_worker

        proactive_worker = threading.Thread(
            target=run_proactive_worker,
            kwargs={
                "config": config,
                "should_run": lambda: _background_can_run(config),
                "stop": stop,
                "on_report": lambda text: print(text, file=sys.stderr, flush=True),
            },
            name="proactive-worker",
            daemon=True,
        )
        proactive_worker.start()
    if config.memory_auto and config.log_enabled:
        worker = threading.Thread(
            target=run_worker,
            kwargs={
                "config": config,
                "should_run": lambda: _background_can_run(config),
                "stop": stop,
                "on_report": lambda text: print(text, file=sys.stderr, flush=True),
            },
            name="memory-worker",
            daemon=True,
        )
        worker.start()

    def _stop(signum, frame) -> None:
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _stop)

    print(f"st-director listening on http://{config.host}:{config.port}")
    print(f"  upstream      : {config.upstream_base_url} (key {'set' if config.upstream_api_key else 'MISSING'})")
    print(f"  model ids     : {', '.join(config.model_ids)}")
    print(f"  model map     : {json.dumps(config.model_map, ensure_ascii=False)}")
    print(f"  director      : {'enabled' if config.director_enabled else 'disabled'}")
    if proactive_worker is not None:
        print(
            f"  proactive     : on（每 {config.proactive_poll_seconds:.0f}s 查一次到点的事，"
            f"冷却 {config.proactive_cooldown_hours:.0f}h，静默 {config.proactive_quiet_hours}）"
        )
    if worker is not None:
        print(
            f"  memory worker : on（空闲时每 {config.memory_poll_seconds:.0f}s 抽 {config.memory_batch} 轮，"
            f"最多试 {config.memory_max_attempts} 次）"
        )
    else:
        print("  memory worker : off（手动跑 `st-director memory extract`）")
    print(f"  trajectory log: {config.log_dir if config.log_enabled else 'disabled'}")
    if not config.upstream_api_key and "api.openai.com" in config.upstream_base_url:
        print("  [!] 上游是 api.openai.com 但没有设置 UPSTREAM_API_KEY，请求会 401")
    sys.stdout.flush()

    try:
        server.serve_forever()
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=5)
        server.server_close()
    return 0
