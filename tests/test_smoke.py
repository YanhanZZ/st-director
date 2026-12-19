"""冒烟测试：起一个假上游 + 代理，跑一遍 ST 会用到的所有路径。

    /Users/yanhan/anaconda3/bin/python -m unittest tests.test_smoke -v

不需要外网、不需要真实 key。用例按编号顺序执行（unittest 按名字排序），
最后几项依赖前面发出的请求留下的日志。
"""

from __future__ import annotations

import json
import os
import re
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
KEY = "test-key"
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
    log_dir = tempfile.mkdtemp(prefix="st-director-test-")
    STATE.update(
        mock_port=mock_port,
        proxy_port=proxy_port,
        log_dir=Path(log_dir),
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
            # 显式固定，别让开发者本机的 .env 影响测试结果
            "MODEL_IDS": "st-director",
            "MODEL_MAP": "st-director=mock-model-1",
            "UPSTREAM_MODEL": "",
            "LOG_PROMPTS": "true",
            "SAFETY_MODE": "fixed",
            "SAFETY_AGE_GROUP": "unknown",
            "SAFETY_CONTENT_LEVEL": "standard",
            "SAFETY_REDACT": "true",
            # 冒烟测试只测代理本身：关掉记忆注入和后台 worker，避免依赖开发者本机的记忆库
            "MEMORY_INJECT": "false",
            "MEMORY_AUTO": "false",
            "TIME_INJECT": "false",
            "MEMORY_DB": str(Path(log_dir) / "memory.sqlite3"),
            "PROXY_API_KEY": KEY,
            "LOG_DIR": log_dir,
            "LOG_ENABLED": "true",
            "DIRECTOR_ENABLED": "false",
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
            output = proc.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            output = proc.communicate()[0]
        if STATE.get("failed") and output:
            print(f"--- {name} 输出 ---\n{output}")


def call(path: str, payload=None, method: str = "POST", auth: bool = True, timeout: float = 20.0):
    """发一个请求，返回 (status, headers, body_bytes)。非 2xx 也正常返回。"""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(STATE["base"] + path, data=data, method=method)
    if auth:
        request.add_header("Authorization", f"Bearer {KEY}")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        with err:
            return err.code, dict(err.headers), err.read()


def read_records(minimum: int, timeout: float = 5.0) -> list[dict]:
    deadline = time.time() + timeout
    records: list[dict] = []
    while True:
        records = []
        for path in sorted(STATE["log_dir"].glob("trajectory-*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
                if not line.endswith("\n") or not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if len(records) >= minimum or time.time() > deadline:
            return records
        time.sleep(0.15)


def records() -> list[dict]:
    if "records" not in STATE:
        STATE["records"] = read_records(5)
    return STATE["records"]


class SmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(lambda: STATE.setdefault("failed", False))

    def fail_with_output(self, message: str):
        STATE["failed"] = True
        self.fail(message)

    # ---------- 基础链路 ----------

    def test_01_health(self) -> None:
        status, _, raw = call("/health", method="GET", auth=False)
        body = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["upstream_key_set"])

    def test_02_cors_preflight(self) -> None:
        status, headers, _ = call("/v1/chat/completions", method="OPTIONS", auth=False)
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        self.assertEqual(headers.get("Access-Control-Allow-Headers"), "*")

    def test_03_auth_required(self) -> None:
        status, _, _ = call("/v1/models", method="GET", auth=False)
        self.assertEqual(status, 401)

    def test_04_models(self) -> None:
        status, _, raw = call("/v1/models", method="GET")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["data"][0]["id"], "st-director")

    # ---------- 对话 ----------

    def test_05_non_stream(self) -> None:
        status, _, raw = call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "messages": [
                    {"role": "system", "content": "you are a cat"},
                    {"role": "user", "content": "hello"},
                ],
                "temperature": 0.7,
            },
        )
        body = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "echo:hello")

    def test_06_model_mapping(self) -> None:
        # 复用 05 的响应不方便，这里单独再发一条非流式请求确认映射
        _, _, raw = call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "mapping"}]},
        )
        self.assertEqual(json.loads(raw)["model"], "mock-model-1")

    def test_07_stream_content_type(self) -> None:
        status, headers, raw = call(
            "/v1/chat/completions",
            {"model": "st-director", "stream": True, "messages": [{"role": "user", "content": "stream me"}]},
        )
        STATE["stream_raw"] = raw
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))

    def test_08_stream_done(self) -> None:
        events = sse_events(STATE["stream_raw"])
        self.assertIn("[DONE]", events)

    def test_09_stream_deltas(self) -> None:
        assembled = ""
        for event in sse_events(STATE["stream_raw"]):
            if event == "[DONE]":
                continue
            assembled += json.loads(event)["choices"][0]["delta"].get("content") or ""
        self.assertEqual(assembled, "echo:stream me")

    def test_10_tool_calls_stream(self) -> None:
        status, _, _ = call(
            "/v1/chat/completions",
            {
                "model": "st-director",
                "stream": True,
                "messages": [{"role": "user", "content": "tool:weather"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            },
        )
        self.assertEqual(status, 200)

    def test_11_upstream_error_passthrough(self) -> None:
        status, _, raw = call(
            "/v1/chat/completions",
            {"model": "mock-fail", "messages": [{"role": "user", "content": "x"}]},
        )
        error = json.loads(raw)["error"]
        self.assertEqual(status, 500)
        # message 给 ST 看，是可操作的提示；上游原话保留在 upstream_message
        self.assertIn("上游自己出错了", error["message"])
        self.assertIn("mock upstream failure", error["upstream_message"])

    def test_12_unknown_route(self) -> None:
        status, _, _ = call("/v1/nope", {})
        self.assertEqual(status, 404)

    def test_13_client_abort_then_alive(self) -> None:
        request = urllib.request.Request(
            STATE["base"] + "/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "st-director",
                    "stream": True,
                    "messages": [{"role": "user", "content": "abort me please"}],
                }
            ).encode("utf-8"),
            method="POST",
        )
        request.add_header("Authorization", f"Bearer {KEY}")
        request.add_header("Content-Type", "application/json")
        resp = urllib.request.urlopen(request, timeout=20)
        resp.read(10)
        resp.close()  # 读到一半就掐断
        time.sleep(0.3)
        status, _, _ = call("/health", method="GET", auth=False)
        self.assertEqual(status, 200)

    def test_13b_safety_boundary_and_crisis(self) -> None:
        # 普通请求：末尾应被追加一条边界指令（记录里能看到）
        status, _, _ = call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        # 明确危机：不调用上游，直接返回固定话术
        status, _, raw = call(
            "/v1/chat/completions",
            {"model": "st-director", "messages": [{"role": "user", "content": "我想自杀"}]},
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertIn("心理援助", body["choices"][0]["message"]["content"])
        self.assertEqual(body["usage"]["total_tokens"], 0)

    def test_13c_memory_endpoints(self) -> None:
        status, _, raw = call("/memory/stats", method="GET")
        self.assertEqual(status, 200)
        self.assertIn("facts", json.loads(raw))

        status, _, raw = call("/memory/facts?limit=5", method="GET")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["facts"], [])

        status, _, raw = call("/memory/open-loops", method="GET")
        self.assertEqual(status, 200)

        status, _, raw = call("/memory/conflicts", method="GET")
        self.assertEqual(status, 200)

        status, _, raw = call("/memory/facts/999/retract", {"note": "测试"})
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(raw)["ok"])

        status, _, _ = call("/memory/nope", method="GET")
        self.assertEqual(status, 404)

    def test_13d_feedback_matches_turn(self) -> None:
        # test_05 发过一条非流式请求，回复正文是 echo:hello
        status, _, raw = call(
            "/feedback",
            {"action": "swipe", "assistant_text": "echo:hello", "swipe_index": 1, "swipe_count": 3},
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertTrue(body["ok"])
        self.assertTrue(body["matched"])
        self.assertIsNotNone(body["turn_id"])

        # 匹配不上的反馈照样记录
        _, _, raw = call("/feedback", {"action": "swipe", "assistant_text": "根本没这段回复"})
        self.assertFalse(json.loads(raw)["matched"])

        # 缺 action
        status, _, _ = call("/feedback", {"assistant_text": "x"})
        self.assertEqual(status, 400)

        feedback_files = list(STATE["log_dir"].glob("feedback-*.jsonl"))
        self.assertEqual(len(feedback_files), 1)
        lines = [json.loads(line) for line in feedback_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["action"], "swipe")
        self.assertEqual(lines[0]["swipe_count"], 3)
        self.assertTrue(lines[0]["matched"])
        self.assertFalse(lines[1]["matched"])

    # ---------- 轨迹日志 ----------

    def test_14_log_records_written(self) -> None:
        found = records()
        if len(found) != 8:
            STATE["failed"] = True
        self.assertEqual(len(found), 8)

    def test_15_log_full_messages(self) -> None:
        record = self._non_stream_record()
        # 2 条原始消息 + 代理注入的 1 条安全边界指令
        self.assertEqual(len(record["request"]["messages"]), 3)
        self.assertEqual(record["request"]["messages"][1]["content"], "hello")
        self.assertEqual(record["request"]["messages"][2]["role"], "system")

    def test_16_log_response_content(self) -> None:
        self.assertEqual(self._non_stream_record()["response"]["content"], "echo:hello")

    def test_17_log_params(self) -> None:
        self.assertEqual(self._non_stream_record()["request"]["params"]["temperature"], 0.7)

    def test_18_log_fingerprint_and_duration(self) -> None:
        record = self._non_stream_record()
        self.assertRegex(record["conv_fingerprint"], r"^[0-9a-f]{16}$")
        self.assertIsInstance(record["duration_ms"], int)

    def test_19_log_stream_assembled(self) -> None:
        record = next(r for r in records() if r["response"] and r["response"]["content"] == "echo:stream me")
        self.assertTrue(record["request"]["stream"])
        self.assertGreater(record["response"]["sse_chunks"], 1)

    def test_20_log_stream_finish_and_usage(self) -> None:
        record = next(r for r in records() if r["response"] and r["response"]["content"] == "echo:stream me")
        self.assertEqual(record["response"]["finish_reason"], "stop")
        self.assertGreater(record["response"]["usage"]["total_tokens"], 0)

    def test_21_log_tool_calls_joined(self) -> None:
        record = next(r for r in records() if r["response"] and r["response"]["tool_calls"])
        call_ = record["response"]["tool_calls"][0]
        self.assertEqual(call_["function"]["name"], "get_weather")
        self.assertEqual(call_["function"]["arguments"], '{"city":"Beijing"}')

    def test_22_log_failure_recorded(self) -> None:
        record = next(r for r in records() if r["upstream"]["status"] == 500)
        self.assertEqual(record["error"]["stage"], "upstream_response")

    def test_23_log_abort_recorded(self) -> None:
        record = next(
            (
                r
                for r in records()
                if r["request"].get("messages")
                and r["request"]["messages"][0]["content"] == "abort me please"
            ),
            None,
        )
        if record is None:
            STATE["failed"] = True
        self.assertIsNotNone(record)

    def test_24_log_safety_record(self) -> None:
        benign = next(
            r for r in records()
            if r["request"].get("messages")
            and r["request"]["messages"][0].get("content") == "hi"
        )
        last = benign["request"]["messages"][-1]
        self.assertEqual(last["role"], "system")
        self.assertIn("安全边界", last["content"])

        crisis = next(r for r in records() if (r.get("signals") or {}).get("safety"))
        self.assertTrue(crisis["signals"]["safety"]["triggered"])
        self.assertEqual(crisis["signals"]["safety"]["action"], "fixed")
        self.assertIsNone(crisis["upstream"]["status"])
        self.assertTrue(crisis["request"]["messages"][0]["content"].startswith("[已脱敏"))

    # ---------- 辅助 ----------

    @staticmethod
    def _non_stream_record() -> dict:
        return next(
            r
            for r in records()
            if r["request"]["stream"] is False and r["upstream"]["status"] == 200
        )


def sse_events(raw: bytes) -> list[str]:
    return [
        line[len("data: ") :].strip()
        for line in raw.decode("utf-8").splitlines()
        if line.startswith("data: ")
    ]


if __name__ == "__main__":
    unittest.main(verbosity=2)
