"""ST 扩展和代理之间的契约。

代理和扩展是分开的两份代码，靠几个约定连起来：
- 工具的「随时都该开」标记名（x_st_director_always）
- 扩展调的代理接口路径

这些约定对不上的时候，**两边都不会报错**——工具会被静悄悄地过滤掉，
或者该保留的被丢掉。所以在这里钉住。

JS 那边没法在单测里跑（要浏览器和 ST 环境），这里只查源码里的字面量。
"""

import unittest
from pathlib import Path

EXTENSION = Path(__file__).resolve().parents[1] / "st-extension" / "index.js"

from st_director.tools import ALWAYS_MARKER


class MarkerContractTest(unittest.TestCase):
    def setUp(self):
        self.source = EXTENSION.read_text(encoding="utf-8")

    def test_extension_uses_the_same_marker(self):
        """扩展里的标记名要和代理一致。

        只查字面量出现——引号是单引号还是双引号不重要，
        重要的是两边说的同一个词。
        """
        self.assertIn(ALWAYS_MARKER, self.source)

    def test_extension_defines_the_marker_constant(self):
        self.assertIn(f"const ALWAYS_MARKER = '{ALWAYS_MARKER}'", self.source)

    def test_extension_registers_tools(self):
        self.assertIn("ToolManager.registerFunctionTool", self.source)

    def test_extension_imports_tool_manager(self):
        self.assertIn("import { ToolManager }", self.source)

    def test_extension_calls_the_proxy_endpoints_it_needs(self):
        """扩展调到的接口，代理都得有。"""
        for path in ("/memory/facts", "/memory/flagged", "/memory/intents", "/feedback"):
            self.assertIn(path, self.source, msg=path)


class ProxyEndpointTest(unittest.TestCase):
    """扩展用到的接口，代理都得提供。"""

    def setUp(self):
        self.source = (
            Path(__file__).resolve().parents[1] / "st_director" / "server.py"
        ).read_text(encoding="utf-8")

    def test_endpoints_exist(self):
        for path in ('"/memory/facts"', '"/memory/flagged"', '"/memory/intents"'):
            self.assertIn(path, self.source, msg=path)


if __name__ == "__main__":
    unittest.main()
