"""工具路由。

分工（见 st_director/tools.py）：工具的注册和执行在 ST 那边（ToolManager），
代理只做**分流**（按意图决定这轮发哪些工具）和**审计**（记进轨迹日志）。
"""

import json
import unittest

from st_director.director import after_response, before_request
from st_director.tools import ALWAYS_MARKER, apply_route, route_tools, sanitize_tools_for_upstream


def weather_tool(always: bool = False) -> dict:
    params = {"type": "object", "properties": {"city": {"type": "string"}}}
    if always:
        params[ALWAYS_MARKER] = True
    return {"type": "function", "function": {"name": "st_get_weather", "parameters": params}}


def remember_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "st_remember",
            "parameters": {"type": "object", "x_st_director_always": True},
        },
    }


class RouteTest(unittest.TestCase):
    def test_question_keeps_all_tools(self):
        route = route_tools([weather_tool(), remember_tool()], "提问")
        self.assertEqual(len(route.kept), 2)
        self.assertEqual(route.dropped, [])
        self.assertFalse(route.filtered)

    def test_command_keeps_all_tools(self):
        route = route_tools([weather_tool(), remember_tool()], "命令")
        self.assertEqual(len(route.kept), 2)

    def test_comfort_drops_non_always_tools(self):
        """陪伴类意图下，不该给模型「查天气」这种工具。"""
        route = route_tools([weather_tool(), remember_tool()], "求安慰")
        self.assertEqual([t["function"]["name"] for t in route.kept], ["st_remember"])
        self.assertEqual(route.dropped, ["st_get_weather"])
        self.assertTrue(route.filtered)

    def test_sharing_drops_non_always_tools(self):
        route = route_tools([weather_tool(), remember_tool()], "倾诉")
        self.assertEqual(route.dropped, ["st_get_weather"])

    def test_chitchat_drops_non_always_tools(self):
        route = route_tools([weather_tool(), remember_tool()], "闲聊")
        self.assertEqual(route.dropped, ["st_get_weather"])

    def test_unknown_intent_keeps_all_tools(self):
        """意图没算出来时全开——少给工具会让功能不可用，多给只是浪费 token。"""
        route = route_tools([weather_tool(), remember_tool()], None)
        self.assertEqual(len(route.kept), 2)
        self.assertFalse(route.filtered)

    def test_no_tools_at_all(self):
        route = route_tools(None, "提问")
        self.assertEqual(route.kept, [])
        self.assertFalse(route.filtered)

    def test_always_marker_as_string(self):
        """JSON 里写 \"true\" 也认。"""
        tool = {
            "type": "function",
            "function": {"name": "x", "parameters": {ALWAYS_MARKER: "true"}},
        }
        route = route_tools([tool], "倾诉")
        self.assertEqual(len(route.kept), 1)


class ApplyRouteTest(unittest.TestCase):
    def test_untouched_when_nothing_dropped(self):
        body = {"tools": [weather_tool()], "messages": []}
        result = apply_route(body, route_tools(body["tools"], "提问"))
        self.assertEqual(result, body)

    def test_keeps_survivors(self):
        body = {"tools": [weather_tool(), remember_tool()], "messages": []}
        result = apply_route(body, route_tools(body["tools"], "倾诉"))
        self.assertEqual([t["function"]["name"] for t in result["tools"]], ["st_remember"])

    def test_removes_tools_and_tool_choice_when_all_dropped(self):
        """全被过滤时要连 tool_choice 一起删——上游会因为「有 tool_choice 没 tools」报错。"""
        body = {"tools": [weather_tool()], "tool_choice": "auto", "messages": []}
        result = apply_route(body, route_tools(body["tools"], "倾诉"))
        self.assertNotIn("tools", result)
        self.assertNotIn("tool_choice", result)
        self.assertEqual(result["messages"], [])

    def test_does_not_mutate_the_original(self):
        body = {"tools": [weather_tool()], "messages": []}
        apply_route(body, route_tools(body["tools"], "倾诉"))
        self.assertIn("tools", body)

    def test_strips_internal_always_marker_without_mutating_input(self):
        """转发给上游前必须剥离 x_st_director_always，防止严格 JSON Schema 上游报 400。"""
        original = remember_tool()
        body = {"tools": [weather_tool(), original], "messages": []}
        sanitized = sanitize_tools_for_upstream(body)
        forwarded = next(t for t in sanitized["tools"] if t["function"]["name"] == "st_remember")
        self.assertNotIn(ALWAYS_MARKER, forwarded["function"]["parameters"])
        # 不能原地修改调用方的 dict
        self.assertTrue(original["function"]["parameters"].get(ALWAYS_MARKER))

    def test_clears_tool_choice_when_target_tool_is_dropped(self):
        body = {
            "tools": [weather_tool(), remember_tool()],
            "tool_choice": {"type": "function", "function": {"name": "st_get_weather"}},
            "messages": [],
        }
        result = apply_route(body, route_tools(body["tools"], "倾诉"))
        self.assertEqual([t["function"]["name"] for t in result["tools"]], ["st_remember"])
        self.assertNotIn("tool_choice", result)

    def test_keeps_tool_choice_when_target_tool_survives(self):
        body = {
            "tools": [weather_tool(), remember_tool()],
            "tool_choice": {"type": "function", "function": {"name": "st_remember"}},
            "messages": [],
        }
        result = apply_route(body, route_tools(body["tools"], "倾诉"))
        self.assertEqual(result["tool_choice"]["function"]["name"], "st_remember")


class HookTest(unittest.TestCase):
    """接入 before_request。"""

    class Cfg:
        intent_enabled = True
        tool_routing_enabled = True
        memory_inject = False
        model_ids = ["x"]

    def test_tools_dropped_for_comfort(self):
        body = {
            "messages": [{"role": "user", "content": "我好想哭，感觉谁都不在乎我"}],
            "tools": [weather_tool(), remember_tool()],
        }
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        names = [t["function"]["name"] for t in result["body"].get("tools", [])]
        self.assertEqual(names, ["st_remember"])

    def test_tools_kept_for_question(self):
        body = {
            "messages": [{"role": "user", "content": "今天天气怎么样？"}],
            "tools": [weather_tool(), remember_tool()],
        }
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        self.assertEqual(len(result["body"]["tools"]), 2)

    def test_route_is_recorded_in_notes(self):
        body = {
            "messages": [{"role": "user", "content": "我好想哭"}],
            "tools": [weather_tool()],
        }
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        routes = [n for n in result["notes"] if "tool_route" in n]
        self.assertTrue(routes)
        self.assertEqual(routes[0]["tool_route"]["dropped"], ["st_get_weather"])

    def test_disabled_routing_leaves_tools_alone(self):
        class Off:
            tool_routing_enabled = False
            intent_enabled = True
            memory_inject = False
            model_ids = ["x"]

        body = {
            "messages": [{"role": "user", "content": "我好想哭"}],
            "tools": [weather_tool()],
        }
        result = before_request(body=body, turn_id="t1", config=Off())
        self.assertEqual(len(result["body"]["tools"]), 1)

    def test_error_does_not_break_the_hook(self):
        class Broken:
            @property
            def tool_routing_enabled(self):
                raise RuntimeError("炸了")

            intent_enabled = False
            memory_inject = False

        body = {"messages": [{"role": "user", "content": "你好"}], "tools": [weather_tool()]}
        result = before_request(body=body, turn_id="t1", config=Broken())
        self.assertEqual(len(result["body"]["tools"]), 1)
        self.assertTrue(result["notes"])


class IndependenceTest(unittest.TestCase):
    """意图识别和工具路由不该依赖记忆注入开不开。

    早先 before_request 的调用条件是 `director_enabled or memory_inject`，
    意图识别和工具路由被关在里面——记忆注入一关，这两个功能就跟着失效，
    而且没有任何报错，只是静悄悄地不工作。
    """

    def test_intent_works_without_memory_inject(self):
        class Cfg:
            intent_enabled = True
            tool_routing_enabled = True
            memory_inject = False
            director_enabled = False
            model_ids = ["x"]

        body = {"messages": [{"role": "user", "content": "我今天被老板骂了，好累啊"}]}
        result = before_request(body=body, turn_id="t1", config=Cfg())
        intents = [n for n in result["notes"] if "intent" in n]
        self.assertTrue(intents)
        self.assertEqual(intents[0]["intent"], "倾诉")

    def test_routing_works_without_memory_inject(self):
        class Cfg:
            intent_enabled = True
            tool_routing_enabled = True
            memory_inject = False
            director_enabled = False
            model_ids = ["x"]

        body = {
            "messages": [{"role": "user", "content": "我好想哭"}],
            "tools": [weather_tool()],
        }
        result = before_request(body=body, turn_id="t1", config=Cfg())
        self.assertNotIn("tools", result["body"])


class AuditTest(unittest.TestCase):
    """工具调用的审计信号。"""

    def test_tool_call_is_recorded(self):
        signals = after_response(
            request={},
            response={
                "content": "",
                "tool_calls": [
                    {"index": 0, "id": "c1", "type": "function",
                     "function": {"name": "st_get_weather", "arguments": "{}"}},
                ],
            },
            notes=[],
        )
        self.assertTrue(signals.get("tool_called"))
        self.assertEqual(signals["tool_names"], ["st_get_weather"])
        self.assertEqual(signals["tool_count"], 1)

    def test_no_tool_call_gives_no_tool_signal(self):
        signals = after_response(request={}, response={"content": "你好"}, notes=[])
        self.assertNotIn("tool_called", signals)

    def test_signal_is_flat(self):
        signals = after_response(
            request={},
            response={
                "content": "",
                "tool_calls": [{"index": 0, "function": {"name": "x", "arguments": "{}"}}],
            },
            notes=[],
        )
        json.dumps(signals, ensure_ascii=False)

    def test_tool_call_is_still_recorded_when_output_already_reviewed(self):
        """server 已经审过回复时，after_response 不再重审，但仍必须记录 tool_called 审计信号。"""
        signals = after_response(
            request={},
            response={
                "content": "作为AI我查一下",
                "tool_calls": [
                    {"index": 0, "id": "c1", "type": "function",
                     "function": {"name": "st_get_weather", "arguments": "{}"}},
                ],
            },
            notes=[{"hook": "outputReview", "blocked": True, "kinds": ["ooc"]}],
        )
        self.assertTrue(signals.get("tool_called"))
        self.assertEqual(signals.get("tool_names"), ["st_get_weather"])
        # 不重复产出一套 review_* 信号覆盖 server 的审核结果
        self.assertNotIn("review_blocked", signals)


if __name__ == "__main__":
    unittest.main()
