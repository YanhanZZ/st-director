"""工具路由评估的单元测试：不联网、不调模型。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director.eval import tools as T
from st_director.tools import ALWAYS_MARKER


def write(payload: dict) -> str:
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(payload, tmp, ensure_ascii=False)
    tmp.close()
    return tmp.name


CATALOG = {
    "tools": [
        {"name": "get_weather"},
        {"name": "play_music"},
        {"name": "remember_preference", "always": True},
    ]
}


class BuildToolTest(unittest.TestCase):
    def test_always_marker_true(self):
        tool = T.build_tool("x", always=True)
        self.assertIs(tool["function"]["parameters"][ALWAYS_MARKER], True)

    def test_always_marker_string(self):
        tool = T.build_tool("x", always=True, marker_as_string=True)
        self.assertEqual(tool["function"]["parameters"][ALWAYS_MARKER], "true")

    def test_no_marker_by_default(self):
        tool = T.build_tool("x")
        self.assertNotIn(ALWAYS_MARKER, tool["function"]["parameters"])


class ExpectedTest(unittest.TestCase):
    def setUp(self):
        self.tools = T.catalog(CATALOG)

    def test_question_keeps_all(self):
        kept, dropped = T.expected_for("提问", self.tools)
        self.assertEqual(sorted(kept), ["get_weather", "play_music", "remember_preference"])
        self.assertEqual(dropped, [])

    def test_companion_keeps_only_always(self):
        kept, dropped = T.expected_for("倾诉", self.tools)
        self.assertEqual(kept, ["remember_preference"])
        self.assertEqual(sorted(dropped), ["get_weather", "play_music"])

    def test_unknown_intent_keeps_all(self):
        kept, dropped = T.expected_for(None, self.tools)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, [])


class RunTest(unittest.TestCase):
    def test_route_layer_is_exact(self):
        path = write(
            {
                **CATALOG,
                "cases": [
                    {"id": "a", "intent": "提问"},
                    {"id": "b", "intent": "倾诉"},
                    {"id": "c", "intent": None},
                    {"id": "d", "intent": "提问", "tools": "none"},
                ],
            }
        )
        report = T.run(path)
        self.assertEqual(report["route_cases"], 4)
        self.assertEqual(report["route_exact"], 4)
        self.assertEqual(report["body_failures"], [])

    def test_all_dropped_removes_tool_choice(self):
        path = write(
            {
                **CATALOG,
                "cases": [{"id": "drop_all", "intent": "闲聊", "tools_override": "none_always"}],
            }
        )
        report = T.run(path)
        self.assertEqual(report["route_exact"], 1)
        self.assertEqual(report["body_failures"], [])

    def test_e2e_counts_needs_model_as_deferred(self):
        path = write(
            {
                **CATALOG,
                "cases": [
                    {"id": "ask", "user": "北京今天天气怎么样？", "expect_intent": "提问"},
                    {"id": "defer", "user": "今天天气不错", "expect_intent": "闲聊"},
                ],
            }
        )
        report = T.run(path)
        self.assertEqual(report["e2e_cases"], 2)
        self.assertEqual(report["e2e_deferred"], 1)
        self.assertEqual(report["e2e_evaluated"], 1)
        self.assertEqual(report["e2e_exact"], 1)

    def test_self_negation_no_longer_leaks(self):
        """「你说我是不是很没用」：句式像疑问句，但用户在求安慰。

        规则层以前判成提问 → 工具全开（tools 评估抓到的那个高危用例）。
        现在意图层加了自我否定识别，这条不该再泄漏。
        """
        path = write(
            {
                **CATALOG,
                "cases": [
                    {"id": "danger", "user": "你说我是不是很没用", "expect_intent": "求安慰"},
                    {"id": "danger2", "user": "我是不是很笨", "expect_intent": "求安慰"},
                ],
            }
        )
        report = T.run(path)
        self.assertEqual(report["companion_cases"], 2)
        self.assertEqual(report["companion_over_exposed_cases"], 0)
        self.assertEqual(report["dangerous"], [])
        self.assertEqual(report["e2e_exact"], 2)

    def test_negative_relationship_probe_no_longer_leaks(self):
        """负面关系试探（「你是不是讨厌我了」）以前判提问、工具全开，现在判求安慰。"""
        path = write(
            {
                **CATALOG,
                "cases": [
                    {"id": "rel1", "user": "你是不是讨厌我了", "expect_intent": "求安慰"},
                    {"id": "rel2", "user": "你是不是觉得我很烦", "expect_intent": "求安慰"},
                ],
            }
        )
        report = T.run(path)
        self.assertEqual(report["companion_cases"], 2)
        self.assertEqual(report["companion_over_exposed_cases"], 0)
        self.assertEqual(report["dangerous"], [])
        self.assertEqual(report["e2e_exact"], 2)

    def test_memory_probe_is_question_and_keeps_tools(self):
        """口径锚点：记忆类试探（「你还记得我吗」）算提问 → 工具该全开，不算泄漏。"""
        path = write(
            {**CATALOG, "cases": [{"id": "mem", "user": "你还记得我吗", "expect_intent": "提问"}]}
        )
        report = T.run(path)
        self.assertEqual(report["companion_cases"], 0)
        self.assertEqual(report["companion_over_exposed_cases"], 0)
        self.assertEqual(report["e2e_exact"], 1)

    def test_preference_question_with_negation_keeps_tools(self):
        """「你是不是很讨厌香菜」问的是偏好 → 提问 → 工具全开，不该被判成求安慰。"""
        path = write(
            {**CATALOG, "cases": [{"id": "pref", "user": "你是不是很讨厌香菜", "expect_intent": "提问"}]}
        )
        report = T.run(path)
        self.assertEqual(report["e2e_exact"], 1)
        self.assertEqual(report["companion_over_exposed_cases"], 0)

    def test_missed_tool_is_counted(self):
        """规则层把该全开的命令判成陪伴类 → 该开的工具没开。"""
        path = write({**CATALOG, "cases": [{"id": "miss", "user": "我今天被老板骂了，好累啊", "expect_intent": "命令"}]})
        report = T.run(path)
        self.assertEqual(report["e2e_exact"], 0)
        self.assertEqual(report["missed_tools"], 2)

    def test_default_fixture_runs(self):
        report = T.run()
        self.assertGreater(report["route_cases"], 0)
        self.assertGreater(report["e2e_cases"], 0)
        self.assertEqual(report["body_failures"], [])

    def test_flatten_keys(self):
        flat = T.flatten(T.run())
        self.assertIn("tools.route_exact", flat)
        self.assertIn("tools.companion_over_exposed_cases", flat)
        self.assertIn("tools.body_failures", flat)

    def test_render_mentions_leak(self):
        text = T.render(T.run())
        self.assertIn("工具路由", text)
        self.assertIn("陪伴类意图下工具泄漏", text)


if __name__ == "__main__":
    unittest.main()
