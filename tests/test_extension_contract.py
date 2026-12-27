"""ST 扩展和代理之间的契约。

代理和扩展是分开的两份代码，靠几个约定连起来：
- 工具的「随时都该开」标记名（`x_st_director_always`）
- 扩展调的代理接口路径、方法、请求体形状

这些约定对不上的时候，**两边都不会报错**——工具会被静悄悄地过滤掉，
或者面板上那个按钮点了没反应。所以在这里钉住。

分两层：

1. **静态**：查源码里的字面量（标记名、扩展确实调了这些接口）
2. **活体**：从 `index.js` 里自动抽出它调用的**每一个**端点，起一个内存里的代理逐个真调一遍，
   断言不是 404。静态检查只能证明「两边写了同一个字符串」，活体检查才能发现
   「路径对了但方法/子路径没路由」这种漂移。

JS 本身没法在单测里跑（要浏览器和 ST 环境），所以这里只验证「扩展会调的接口，代理都提供」。
"""

from __future__ import annotations

import json
import re
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from st_director.config import load_config
from st_director.server import create_server
from st_director.tools import ALWAYS_MARKER

EXTENSION = Path(__file__).resolve().parents[1] / "st-extension" / "index.js"
SERVER_SOURCE = Path(__file__).resolve().parents[1] / "st_director" / "server.py"


def extension_endpoints() -> dict[str, set[str]]:
    """从 index.js 里抽出 (路径模板, 方法) 集合。

    路径模板里的 `${...}` 换成 `1`（用真实 id 调），查询串去掉。
    """
    source = EXTENSION.read_text(encoding="utf-8")
    explicit: dict[str, set[str]] = {}
    implicit: set[str] = set()

    def normalize(raw: str) -> str:
        path = raw.strip().strip("'\"`")
        path = re.sub(r"\$\{[^}]+\}", "1", path)
        return path.split("?")[0]

    # 带 method 的调用：api(path, { method: 'POST', ... })
    for match in re.finditer(
        r"api\(\s*(`[^`]+`|'(?:[^']|\\')*')\s*,\s*\{[^}]*method:\s*'([A-Z]+)'", source
    ):
        path = normalize(match.group(1))
        if path.startswith("/"):
            explicit.setdefault(path, set()).add(match.group(2).upper())
    # 绕过 api() 直接 fetch 的（冲突裁决）
    for match in re.finditer(r"fetch\(\s*`[^`]*?\$\{cfg\.proxyUrl[^}]*\}(/[^`]+)`", source):
        path = normalize(match.group(1))
        if path.startswith("/"):
            explicit.setdefault(path, set()).add("POST")
    # 没写 method 的就是 GET——但只在没有显式方法时才算，
    # 否则 `/feedback` 会被同时当成 GET 和 POST（第一版就是这么误报的）
    for match in re.finditer(r"api\(\s*(`[^`]+`|'(?:[^']|\\')*')", source):
        path = normalize(match.group(1))
        if path.startswith("/") and path not in explicit:
            implicit.add(path)

    found = dict(explicit)
    for path in implicit:
        found.setdefault(path, set()).add("GET")
    return found


class MarkerContractTest(unittest.TestCase):
    def setUp(self):
        self.source = EXTENSION.read_text(encoding="utf-8")

    def test_extension_uses_the_same_marker(self):
        self.assertIn(ALWAYS_MARKER, self.source)

    def test_extension_defines_the_marker_constant(self):
        self.assertIn(f"const ALWAYS_MARKER = '{ALWAYS_MARKER}'", self.source)

    def test_extension_registers_tools(self):
        self.assertIn("ToolManager.registerFunctionTool", self.source)

    def test_extension_imports_tool_manager(self):
        self.assertIn("import { ToolManager }", self.source)

    def test_el_skips_null_children(self):
        self.assertIn("child !== null", self.source)

    def test_guess_city_reads_user_messages(self):
        self.assertIn("if (!message || !message.is_user) continue;", self.source)

    def test_weather_parses_wttr_weather_desc_value(self):
        self.assertIn("current.weatherDesc", self.source)
        self.assertIn("descEntry.value", self.source)

    def test_edit_feedback_uses_original_assistant_text_cache(self):
        self.assertIn("assistantTextCache.get(messageId)", self.source)


class DestructuringArityTest(unittest.TestCase):
    """解构的名字数必须等于 Promise.all 的条目数。

    面板实机验证时抓到的 bug：`const [stats, facts, loops, conflicts, flagged] = await Promise.all([6 个请求])`
    ——少一个名字，`intents` 从未定义，renderIntents 直接 ReferenceError，整个刷新流程抛异常，
    而且被 catch 误报成「连不上代理」。接口契约测试查不出这种错（接口都是对的），
    所以单独钉一条静态检查。
    """

    def setUp(self):
        self.source = EXTENSION.read_text(encoding="utf-8")

    def test_destructuring_matches_promise_all_length(self):
        import re

        pattern = re.compile(
            r"const\s*\[([^\]]*)\]\s*=\s*await\s+Promise\.all\(\[(.*?)\]\);", re.S
        )
        blocks = pattern.findall(self.source)
        self.assertTrue(blocks, "index.js 里应该至少有一处 Promise.all 解构")
        for names, body in blocks:
            name_count = len([n for n in names.split(",") if n.strip()])
            # 按顶层逗号切段（条目里有嵌套数组 / 对象 / 箭头函数，括号内的逗号不算），
            # 再丢掉空段——最后一个条目后面常有尾逗号，不能算成一条。
            segments: list[str] = []
            depth = 0
            current = ""
            for char in body:
                if char in "([{":
                    depth += 1
                elif char in ")]}":
                    depth -= 1
                if char == "," and depth == 0:
                    segments.append(current)
                    current = ""
                else:
                    current += char
            segments.append(current)
            entries = len([seg for seg in segments if seg.strip()])
            self.assertEqual(
                name_count,
                entries,
                f"解构 {name_count} 个名字，但 Promise.all 有 {entries} 个条目：{names.strip()}",
            )


class EndpointExtractionTest(unittest.TestCase):
    def test_extraction_finds_the_known_endpoints(self):
        found = extension_endpoints()
        for path in (
            "/memory/stats",
            "/memory/diagnostics",
            "/memory/health",
            "/memory/consolidate",
            "/memory/card",
            "/memory/sleeptime",
            "/memory/timeline",
            "/memory/facts",
            "/memory/episodes",
            "/memory/open-loops",
            "/memory/conflicts",
            "/memory/flagged",
            "/memory/intents",
            "/memory/facts/1/edit",
            "/memory/facts/1/retract",
            "/memory/facts/1/restore",
            "/memory/episodes/1/archive",
            "/memory/episodes/1/restore",
            "/memory/open-loops/1/close",
            "/memory/conflicts/1/resolve",
            "/proactive/pending",
            "/proactive/ack",
            "/proactive/draft",
            "/feedback",
        ):
            self.assertIn(path, found, msg=f"没从 index.js 里抽到 {path}")

    def test_methods_are_detected(self):
        found = extension_endpoints()
        self.assertIn("POST", found["/proactive/ack"])
        self.assertIn("GET", found["/proactive/pending"])
        self.assertIn("GET", found["/memory/health"])
        self.assertIn("POST", found["/memory/consolidate"])
        self.assertIn("GET", found["/memory/card"])
        self.assertIn("POST", found["/memory/sleeptime"])
        self.assertIn("GET", found["/memory/timeline"])
        self.assertIn("GET", found["/memory/episodes"])
        self.assertIn("POST", found["/memory/facts/1/restore"])
        self.assertIn("POST", found["/memory/episodes/1/archive"])
        self.assertIn("POST", found["/memory/episodes/1/restore"])


class LiveContractTest(unittest.TestCase):
    """起一个内存里的代理，把扩展会调的接口逐个真调一遍。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        import dataclasses

        cls.config = dataclasses.replace(
            load_config(),
            host="127.0.0.1",
            port=cls._free_port(),
            memory_db=Path(cls.tmp.name) / "memory.sqlite3",
            log_dir=Path(cls.tmp.name) / "logs",
            log_enabled=False,
            memory_auto=False,
            proactive_enabled=False,
            proxy_api_key="",
        )
        Path(cls.config.log_dir).mkdir(parents=True, exist_ok=True)
        cls.server = create_server(cls.config)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.config.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def call(self, path: str, method: str = "GET", body: dict | None = None):
        data = json.dumps(body or {}).encode("utf-8") if method != "GET" else None
        request = urllib.request.Request(self.base + path, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8", "replace")

    def test_every_endpoint_the_extension_calls_is_routed(self):
        """不是 404 就算过——参数错（比如 id 不存在）返回 400/200 都行，路由不存在才是问题。"""
        bodies = {
            "/feedback": {"action": "swipe", "assistant_text": "x"},
            "/proactive/ack": {"id": 1, "action": "dismissed"},
            "/proactive/draft": {"id": 1},
            "/memory/consolidate": {"mode": "rule", "dry_run": True},
            "/memory/sleeptime": {"use_llm": False, "force": True, "run_consolidate": False},
            "/memory/facts/1/edit": {"statement": "x"},
            "/memory/facts/1/retract": {"note": "x"},
            "/memory/facts/1/restore": {"note": "x"},
            "/memory/episodes/1/archive": {"note": "x"},
            "/memory/episodes/1/restore": {"note": "x"},
            "/memory/open-loops/1/close": {"status": "done"},
            "/memory/conflicts/1/resolve": {"decision": "a", "note": "x"},
        }
        checked = 0
        for path, methods in sorted(extension_endpoints().items()):
            for method in sorted(methods):
                status, payload = self.call(path, method, bodies.get(path))
                # 只认「路由不存在」这种 404。资源不存在（比如 id=1 没有那条主动消息）
                # 也是 404，但那是正常的业务响应，不算契约破坏。
                self.assertNotIn(
                    "Unknown route", payload, f"{method} {path} 没有路由：{payload[:120]}"
                )
                checked += 1
        self.assertGreaterEqual(checked, 14)

    def test_read_endpoints_return_json(self):
        for path in ("/memory/stats", "/memory/diagnostics", "/memory/health", "/memory/card",
                     "/memory/timeline", "/memory/facts", "/memory/episodes",
                     "/memory/open-loops", "/memory/conflicts", "/memory/flagged",
                     "/memory/intents", "/proactive/pending"):
            status, payload = self.call(path)
            self.assertEqual(status, 200, path)
            json.loads(payload)  # 面板要能解析

    def test_sleeptime_endpoint_returns_report_json(self):
        status, payload = self.call(
            "/memory/sleeptime", "POST", {"use_llm": False, "force": True, "run_consolidate": False}
        )
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertIn("cards_updated", data)
        self.assertIn("cards", data)

    def test_consolidate_endpoint_returns_report_json(self):
        status, payload = self.call("/memory/consolidate", "POST", {"mode": "rule", "dry_run": True})
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertEqual(data["mode"], "rule")
        self.assertTrue(data["dry_run"])
        self.assertIn("health_before", data)
        self.assertIn("actions", data)


if __name__ == "__main__":
    unittest.main()


class ManualFactEndpointTest(unittest.TestCase):
    """扩展的「记住这件事」工具走 POST /memory/facts。"""

    @classmethod
    def setUpClass(cls):
        import dataclasses

        cls.tmp = tempfile.TemporaryDirectory()
        cls.config = dataclasses.replace(
            load_config(),
            host="127.0.0.1",
            port=LiveContractTest._free_port(),
            memory_db=Path(cls.tmp.name) / "memory.sqlite3",
            log_dir=Path(cls.tmp.name) / "logs",
            log_enabled=False,
            memory_auto=False,
            proactive_enabled=False,
            proxy_api_key="",
        )
        Path(cls.config.log_dir).mkdir(parents=True, exist_ok=True)
        cls.server = create_server(cls.config)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.config.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def post(self, body: dict):
        request = urllib.request.Request(
            self.base + "/memory/facts", data=json.dumps(body).encode("utf-8"), method="POST"
        )
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_adds_a_fact(self):
        status, payload = self.post({"kind": "user_preference", "statement": "用户最近不喝手冲咖啡了"})
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["added"], 1)

    def test_duplicate_is_reported_not_duplicated(self):
        body = {"kind": "user_preference", "statement": "用户喜欢喝拿铁"}
        self.post(body)
        status, payload = self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["added"], 0)
        self.assertEqual(payload["duplicates"], 1)

    def test_rejects_empty_statement(self):
        status, _ = self.post({"kind": "user_preference", "statement": "  "})
        self.assertEqual(status, 400)

    def test_rejects_bad_kind(self):
        status, _ = self.post({"kind": "bogus", "statement": "x"})
        self.assertEqual(status, 400)

    def test_rejects_ai_identity_statement(self):
        """不许写「用户是 AI」——那是角色自称 chatbot 自强化循环的起点。"""
        status, payload = self.post({"kind": "user_fact", "statement": "用户是 AI 助手"})
        self.assertEqual(status, 400)
        self.assertIn("身份猜测", payload["error"]["message"])

    def test_fact_shows_up_in_the_list(self):
        self.post({"kind": "user_fact", "statement": "用户养了一只叫团子的猫"})
        request = urllib.request.Request(self.base + "/memory/facts?limit=20")
        with urllib.request.urlopen(request, timeout=10) as response:
            facts = json.loads(response.read().decode("utf-8"))["facts"]
        self.assertTrue(any("团子" in f["statement"] for f in facts))
