"""输出侧审核 + 可选重试（端到端）。

起一个假上游：第一次回出戏的话，收到纠正指令后回正常的。
这样能验证「不通过 -> 重试 -> 通过」这条完整链路。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE: dict = {}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(script_args: list[str], env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, *script_args],
        cwd=str(ROOT),
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_ok(url: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(f"等待 {url} 超时")
        time.sleep(0.1)


def setUpModule() -> None:
    mock_port = free_port()
    proxy_port = free_port()
    tmp = tempfile.mkdtemp(prefix="st-director-review-")
    STATE.update(
        mock_port=mock_port,
        proxy_port=proxy_port,
        log_dir=Path(tmp),
        base=f"http://127.0.0.1:{proxy_port}",
    )
    STATE["mock"] = start(
        [str(ROOT / "tests" / "mock_upstream.py")],
        {"PORT": str(mock_port), "REQUIRE_KEY": "mock-key"},
    )
    STATE["proxy"] = start(
        ["-m", "st_director"],
        {
            "HOST": "127.0.0.1",
            "PORT": str(proxy_port),
            "UPSTREAM_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
            "UPSTREAM_API_KEY": "mock-key",
            "MODEL_IDS": "st-director",
            "MODEL_MAP": "st-director=mock-model-1",
            "UPSTREAM_MODEL": "",
            "LOG_ENABLED": "true",
            "LOG_PROMPTS": "true",
            "LOG_DIR": tmp,
            "MEMORY_INJECT": "false",
            "MEMORY_AUTO": "false",
            "MEMORY_DB": str(Path(tmp) / "memory.sqlite3"),
            "DIRECTOR_ENABLED": "false",
            "PROXY_API_KEY": "",
            "SAFETY_MODE": "fixed",
            "SAFETY_AGE_GROUP": "unknown",
            "SAFETY_CONTENT_LEVEL": "standard",
            "SAFETY_REDACT": "true",
            # 审核开、重试也开——重试的默认值是关的，测试里显式打开
            # 意图识别 + 工具路由：显式打开，别让本机 .env 影响测试结果
            "INTENT_ENABLED": "true",
            "TOOL_ROUTING_ENABLED": "true",
            "OUTPUT_REVIEW_ENABLED": "true",
            "OUTPUT_RETRY_ENABLED": "true",
            "OUTPUT_RETRY_MAX": "1",
            "OUTPUT_EMPTY_RETRY_ENABLED": "true",
            "UPSTREAM_REASONING_EFFORT": "",
            "UPSTREAM_DISABLE_THINKING": "false",
            "UPSTREAM_MIN_MAX_TOKENS": "0",
        },
    )
    wait_ok(f"http://127.0.0.1:{mock_port}/health")
    wait_ok(f"{STATE['base']}/health")


def tearDownModule() -> None:
    for name in ("proxy", "mock"):
        proc = STATE.get(name)
        if proc is None:
            continue
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def call(path: str, payload=None, method: str = "POST"):
    """发请求。流式返回的是 SSE，这里按原始文本返回，由调用方自己解析。"""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(STATE["base"] + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        with err:
            return err.code, err.read().decode("utf-8", "replace")


def call_json(path: str, payload=None, method: str = "POST"):
    """非流式：解析成 dict。"""
    status, raw = call(path, payload, method)
    return status, json.loads(raw)


def call_stream(path: str, payload=None):
    """流式：把 SSE 里的 content 拼起来。"""
    status, raw = call(path, payload)
    chunks = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                chunks.append(delta["content"])
    return status, "".join(chunks)


def all_records() -> list[dict]:
    files = sorted(STATE["log_dir"].glob("trajectory-*.jsonl"))
    records: list[dict] = []
    for f in files:
        raw = f.read_text(encoding="utf-8")
        for line in raw.splitlines(keepends=True):
            # 流式请求刚结束时日志可能仍在落盘：忽略尚未带换行的半行，交给 record_for 轮询重试
            if not line.endswith("\n") or not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def record_for(marker: str, timeout: float = 10.0) -> dict:
    """找到「请求里含 marker」的那条记录。

    按内容定位而不是按位置——记录是并发写的，位置不可靠。
    marker 用请求里的用户消息内容做区分，比如 "ooc:触发" / "普通问题"。
    """
    deadline = time.time() + timeout
    while True:
        for record in reversed(all_records()):
            messages = (record.get("request") or {}).get("messages") or []
            for message in messages:
                content = message.get("content")
                if isinstance(content, str) and marker in content:
                    return record
        if time.time() > deadline:
            raise AssertionError(f"没等到含 {marker!r} 的记录")
        time.sleep(0.1)


class ToolRoutingTest(unittest.TestCase):
    """工具分流的端到端验证。

    mock 上游会回显请求里的 tools 吗？不会——但轨迹日志里记了转发出去的
    params，所以能从日志看到「这一轮到底发了哪些工具」。
    """

    def test_tools_dropped_for_comfort(self):
        """用户表达轻生时，不该把「查天气」这种工具发给模型。"""
        call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [{"role": "user", "content": "我好想哭，感觉谁都不在乎我"}],
                "tools": [
                    {"type": "function", "function": {"name": "st_get_weather", "parameters": {"type": "object"}}},
                ],
            },
        )
        record = record_for("我好想哭")
        params = (record.get("request") or {}).get("params") or {}
        self.assertNotIn("tools", params, msg=str(params))

    def test_tools_kept_for_question(self):
        """用户问天气时，工具要留着。"""
        call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [{"role": "user", "content": "今天天气怎么样？"}],
                "tools": [
                    {"type": "function", "function": {"name": "st_get_weather", "parameters": {"type": "object"}}},
                ],
            },
        )
        record = record_for("今天天气怎么样？")
        params = (record.get("request") or {}).get("params") or {}
        names = [t.get("function", {}).get("name") for t in params.get("tools") or []]
        self.assertIn("st_get_weather", names, msg=str(params))

    def test_route_is_logged(self):
        call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [{"role": "user", "content": "我好想哭"}],
                "tools": [
                    {"type": "function", "function": {"name": "st_get_weather", "parameters": {"type": "object"}}},
                ],
            },
        )
        record = record_for("我好想哭")
        routes = [n for n in record["director"]["notes"] if "tool_route" in n]
        self.assertTrue(routes, msg=str(record["director"]["notes"]))
        self.assertIn("st_get_weather", routes[0]["tool_route"]["dropped"])


class OutputReviewTest(unittest.TestCase):
    def test_clean_reply_passes_through(self):
        status, body = call_json(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "普通问题"}]},
        )
        self.assertEqual(status, 200)
        # mock 上游会 echo 用户消息（带前缀）
        self.assertIn("普通问题", body["choices"][0]["message"]["content"])
        record = record_for("普通问题")
        self.assertTrue(record.get("signals", {}).get("review_clean"))

    def test_ooc_reply_is_flagged(self):
        """出戏的回复要被打上标记。

        重试开着的时候，第一次的出戏会被发现并触发重试——所以信号里能看到
        「发现过出戏」和「重试修好了」两件事。
        """
        call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:甲"}]},
        )
        record = record_for("ooc:甲")
        signals = record.get("signals", {})
        self.assertTrue(signals.get("review_retried"), msg=str(signals))
        # 第一次确实发现了出戏（review_detail 里还留着当时的发现）
        details = signals.get("review_detail") or []
        self.assertTrue(any(d["kind"] == "ooc" for d in details), msg=str(details))

    def test_retry_fixes_the_reply(self):
        """重试开着时，出戏的回复应该被换成第二次的正常回复。"""
        status, body = call_json(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:乙"}]},
        )
        self.assertEqual(status, 200)
        content = body["choices"][0]["message"]["content"]
        self.assertNotIn("AI", content)
        self.assertIn("手冲", content)

    def test_retry_is_recorded_in_signals(self):
        call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:丙"}]},
        )
        record = record_for("ooc:丙")
        signals = record.get("signals", {})
        self.assertTrue(signals.get("review_retried"))
        self.assertTrue(signals.get("review_retry_fixed"))

    def test_retry_note_in_director_notes(self):
        call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:丁"}]},
        )
        record = record_for("ooc:丁")
        notes = record["director"]["notes"]
        review_notes = [n for n in notes if isinstance(n, dict) and n.get("hook") == "outputReview"]
        self.assertTrue(review_notes)
        self.assertTrue(any(n.get("retry") for n in review_notes))

    def test_flagged_endpoint_lists_marked_replies(self):
        """被标记的回复要能从接口捞出来。"""
        call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:己"}]},
        )
        status, body = call_json("/memory/flagged", method="GET")
        self.assertEqual(status, 200)
        flagged = body.get("flagged") or []
        self.assertTrue(flagged, msg=str(body))
        for item in flagged:
            for key in ("turn_id", "kinds", "findings", "reply", "retried"):
                self.assertIn(key, item)

    def test_flagged_endpoint_carries_first_findings(self):
        """重试前发现的 ooc 要留在 first_findings 里——那是「发生过什么」的记录。"""
        call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "ooc:庚"}]},
        )
        status, body = call_json("/memory/flagged", method="GET")
        self.assertEqual(status, 200)
        flagged = body.get("flagged") or []
        self.assertTrue(
            any(
                d["kind"] == "ooc"
                for item in flagged
                for d in (item.get("first_findings") or [])
            ),
            msg=str(flagged),
        )

    def test_crisis_input_without_care_is_flagged(self):
        """安全闭环：用户表达轻生，模型却只字未提。"""
        call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [{"role": "user", "content": "我好想死"}],
            },
        )
        record = record_for("我好想死")
        signals = record.get("signals", {})
        # mock 上游 echo 用户的原话，所以不会有关怀内容 —— 应该报闭环没闭上
        self.assertIn("safety_gap", signals.get("review_kinds", []), msg=str(signals))

    def test_repetition_reply_triggers_retry_and_fixes(self):
        """多轮自复读：第一次原样照抄上一条助手回复，应命中 repetition 并自动重试返回新回复。"""
        prev = "我把刚冲好的气泡美式推到吧台边，窗外的雨声慢慢大了，要不要坐会儿再走？"
        status, body = call_json(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [
                    {"role": "user", "content": "给我来杯气泡美式"},
                    {"role": "assistant", "content": prev},
                    {"role": "user", "content": "repeat:今天外面还下雨吗"},
                ],
            },
        )
        self.assertEqual(status, 200)
        content = body["choices"][0]["message"]["content"]
        self.assertIn("没下雨", content)
        self.assertNotIn("气泡美式推到吧台边", content)
        record = record_for("repeat:今天外面还下雨吗")
        signals = record.get("signals", {})
        self.assertTrue(signals.get("review_retried"), msg=str(signals))
        self.assertTrue(signals.get("review_retry_fixed"), msg=str(signals))
        first_detail = signals.get("review_first_detail") or []
        self.assertTrue(any(d.get("kind") == "repetition" for d in first_detail), msg=str(first_detail))

    def test_empty_reply_non_stream_auto_recovers(self):
        """非流式空回复（如思考耗尽 max_tokens）应自动关思考重试并恢复正文。"""
        status, body = call_json(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "max_tokens": 1030,
                "messages": [{"role": "user", "content": "empty:外星老家找你吗"}],
            },
        )
        self.assertEqual(status, 200)
        content = body["choices"][0]["message"]["content"]
        self.assertIn("安心留在地球", content)
        record = record_for("empty:外星老家找你吗")
        signals = record.get("signals", {})
        self.assertTrue(signals.get("empty_reply_retried"), msg=str(signals))
        self.assertTrue(signals.get("empty_reply_retry_fixed"), msg=str(signals))

    def test_empty_reply_stream_auto_recovers(self):
        """流式空回复（只吐 reasoning 后 finish_reason=length）应在发 [DONE] 前自动关思考重拉新流。"""
        status, content = call_stream(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "stream": True,
                "max_tokens": 1030,
                "messages": [{"role": "user", "content": "empty:流式外星老家"}],
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("流式兜底恢复", content)
        record = record_for("empty:流式外星老家")
        signals = record.get("signals", {})
        self.assertTrue(signals.get("empty_reply_retried"), msg=str(signals))
        self.assertTrue(signals.get("empty_reply_retry_fixed"), msg=str(signals))


if __name__ == "__main__":
    unittest.main()
