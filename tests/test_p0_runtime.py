"""P0 运行时修复测试：
1. loopback 地址自动绕过系统代理
2. 对话热路径思考控制、最小 max_tokens 保底与空回复自动兜底重试（流式 / 非流式）
3. 近期事件（episodes）第二人称问句护栏与严格多角色 scope 隔离
"""

from __future__ import annotations

import dataclasses
import io
import json
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from st_director.config import load_config
from st_director.memory.extract import extract_turn
from st_director.memory.guards import apply_episode_guards, apply_guards
from st_director.memory.retrieve import select
from st_director.memory.store import MemoryStore
from st_director.server import Handler
from st_director.upstream import (
    _DIRECT_OPENER,
    apply_upstream_options,
    is_loopback_url,
    urlopen_smart,
)


class LoopbackProxyBypassTest(unittest.TestCase):
    def test_is_loopback_url_classification(self):
        for url in (
            "http://127.0.0.1:11434/v1/chat/completions",
            "http://localhost:11434/api/embed",
            "http://[::1]:8787/health",
            "http://127.0.0.2:8000/v1/rerank",
            "http://LOCALHOST:11434/v1",
        ):
            self.assertTrue(is_loopback_url(url), msg=url)

        for url in (
            "https://api.openai.com/v1/chat/completions",
            "https://192.168.1.10:11434/v1",
            "http://10.0.0.5:8000/v1",
            "",
        ):
            self.assertFalse(is_loopback_url(url), msg=url)

    def test_urlopen_smart_routes_loopback_to_direct_opener(self):
        req_local = urllib.request.Request("http://127.0.0.1:11434/v1/models")
        req_remote = urllib.request.Request("https://api.openai.com/v1/models")

        with (
            mock.patch.object(_DIRECT_OPENER, "open", return_value="DIRECT") as direct_mock,
            mock.patch.object(urllib.request, "urlopen", return_value="PROXY") as std_mock,
        ):
            self.assertEqual(urlopen_smart(req_local, timeout=5.0), "DIRECT")
            direct_mock.assert_called_once_with(req_local, timeout=5.0)
            std_mock.assert_not_called()

            self.assertEqual(urlopen_smart(req_remote, timeout=5.0), "PROXY")
            std_mock.assert_called_once_with(req_remote, timeout=5.0)


class UpstreamThinkingOptionsTest(unittest.TestCase):
    def test_apply_upstream_options_injects_reasoning_effort_and_min_max_tokens(self):
        cfg = dataclasses.replace(
            load_config(),
            upstream_reasoning_effort="none",
            upstream_disable_thinking=False,
            upstream_min_max_tokens=2048,
        )
        body = {"model": "qwen3:4b", "max_tokens": 1030, "messages": []}
        out, injected = apply_upstream_options(cfg, body)
        self.assertEqual(out["reasoning_effort"], "none")
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(injected, ["reasoning_effort"])

        # 客户端显式传值与更高 max_tokens 不应被覆盖
        body2 = {"model": "qwen3:4b", "reasoning_effort": "low", "max_tokens": 4096, "messages": []}
        out2, injected2 = apply_upstream_options(cfg, body2)
        self.assertEqual(out2["reasoning_effort"], "low")
        self.assertEqual(out2["max_tokens"], 4096)
        self.assertEqual(injected2, [])

    def test_apply_upstream_options_disable_thinking_for_vllm(self):
        cfg = dataclasses.replace(
            load_config(),
            upstream_disable_thinking=True,
            upstream_min_max_tokens=0,
        )
        out, injected = apply_upstream_options(cfg, {"model": "qwen3:4b", "messages": []})
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(injected, ["chat_template_kwargs"])

    def test_open_chat_upstream_degrades_on_400(self):
        cfg = load_config()
        seen: list[dict] = []

        class DummyResp:
            def close(self):
                pass

        def fake_open(_cfg, payload, **_kw):
            seen.append(dict(payload))
            if "reasoning_effort" in payload or "chat_template_kwargs" in payload:
                return DummyResp(), 400
            return DummyResp(), 200

        with mock.patch("st_director.server.open_upstream", side_effect=fake_open):
            _resp, status, eff = Handler._open_chat_upstream(
                cfg,
                {"model": "m", "reasoning_effort": "none", "messages": []},
                ["reasoning_effort"],
            )
        self.assertEqual(status, 200)
        self.assertNotIn("reasoning_effort", eff)
        self.assertNotIn("chat_template_kwargs", eff)
        self.assertEqual(len(seen), 3)
        self.assertIn("reasoning_effort", seen[0])
        self.assertEqual(seen[1].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertNotIn("chat_template_kwargs", seen[2])


class EmptyReplyFallbackTest(unittest.TestCase):
    @staticmethod
    def _sse_chunks(events: list[dict], *, include_done: bool = True) -> list[bytes]:
        out = [b"data: " + json.dumps(ev, ensure_ascii=False).encode("utf-8") + b"\n\n" for ev in events]
        if include_done:
            out.append(b"data: [DONE]\n\n")
        return out

    @staticmethod
    def _fake_stream(chunks: list[bytes]):
        it = iter(chunks)

        class FakeStream:
            def read1(self, _n: int = 65536) -> bytes:
                return next(it, b"")

            def close(self) -> None:
                pass

        return FakeStream()

    @staticmethod
    def _make_handler(cfg):
        handler = Handler.__new__(Handler)
        handler.config = cfg
        handler.client_address = ("127.0.0.1", 12345)
        handler.headers = {}
        handler.wfile = io.BytesIO()
        handler._send_headers = lambda *a, **kw: None
        handler._access = lambda *a, **kw: None
        return handler

    def _run_stream_empty_case(self, buffer_chars: int):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=False,
                memory_db=Path(tmp) / "m.db",
                output_review_enabled=True,
                output_retry_enabled=True,
                output_empty_retry_enabled=True,
                stream_review_buffer_chars=buffer_chars,
                stream_safety_append=True,
            )
            handler = self._make_handler(cfg)
            # 模拟 Qwen3 思考烧光 max_tokens：只有 reasoning，正文为空，finish_reason=length
            empty_stream = self._fake_stream(
                self._sse_chunks(
                    [
                        {"id": "c1", "model": "qwen3:4b", "choices": [{"index": 0, "delta": {"reasoning": "思考..." * 30}}]},
                        {"id": "c1", "model": "qwen3:4b", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                    ]
                )
            )
            good_stream = self._fake_stream(
                self._sse_chunks(
                    [
                        {"id": "c2", "model": "qwen3:4b", "choices": [{"index": 0, "delta": {"content": "吱～外星老家才舍不得催本鼠回去呢！"}}]},
                        {"id": "c2", "model": "qwen3:4b", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    ]
                )
            )
            forward_body = {
                "model": "qwen3:4b",
                "stream": True,
                "max_tokens": 1030,
                "messages": [{"role": "user", "content": "你外星老家的人不找你吗？"}],
            }
            record = {
                "turn_id": f"t-empty-{buffer_chars}",
                "ts_start": "2026-12-18T10:00:00.000Z",
                "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b", "stream": True, "messages": forward_body["messages"]},
                "director": {"enabled": False, "notes": [{"safety": {"triggered": False}, "safety_level": "standard"}]},
                "upstream": {"base_url": "http://127.0.0.1:11434/v1", "status": 200},
                "response": None,
                "signals": None,
                "error": None,
            }
            captured: list[dict] = []

            def fake_open(_cfg, payload, **_kw):
                captured.append(dict(payload))
                return good_stream, 200

            with mock.patch("st_director.server.open_upstream", side_effect=fake_open):
                handler._stream_to_client(empty_stream, record, time.time(), forward_body=forward_body)

            sent = handler.wfile.getvalue().decode("utf-8", "replace")
            self.assertIn("外星老家才舍不得", sent)
            self.assertEqual(sent.count("data: [DONE]"), 1)
            self.assertTrue(record["signals"]["empty_reply_retried"])
            self.assertTrue(record["signals"]["empty_reply_retry_fixed"])
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].get("reasoning_effort"), "none")
            self.assertGreaterEqual(captured[0].get("max_tokens", 0), 2048)

    def test_stream_empty_reply_retries_with_buffer_zero(self):
        self._run_stream_empty_case(0)

    def test_stream_empty_reply_retries_with_buffer_80(self):
        self._run_stream_empty_case(80)

    def test_stream_tool_calls_without_content_does_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=False,
                memory_db=Path(tmp) / "m.db",
                output_empty_retry_enabled=True,
                stream_review_buffer_chars=0,
            )
            handler = self._make_handler(cfg)
            tool_stream = self._fake_stream(
                self._sse_chunks(
                    [
                        {
                            "id": "c-tool",
                            "model": "m",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                                        ]
                                    },
                                }
                            ],
                        },
                        {"id": "c-tool", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                    ]
                )
            )
            record = {
                "turn_id": "t-tool-no-retry",
                "ts_start": "2026-12-18T10:00:00.000Z",
                "request": {"model": "m", "upstream_model": "m", "stream": True, "messages": []},
                "director": {"enabled": False, "notes": []},
                "upstream": {"base_url": "http://127.0.0.1:11434/v1", "status": 200},
                "response": None,
                "signals": None,
                "error": None,
            }
            with mock.patch("st_director.server.open_upstream", side_effect=AssertionError("tool_calls 不应触发空回复重试")):
                handler._stream_to_client(
                    tool_stream, record, time.time(), forward_body={"model": "m", "stream": True, "messages": []}
                )
            self.assertTrue(record["response"]["tool_calls"])


class EpisodeQuestionGuardAndStrictScopeTest(unittest.TestCase):
    def test_second_person_question_episodes_are_blocked(self):
        cases = [
            ("你今天出去玩了嘛", "用户今天出去玩了"),
            ("你今天有喝奶茶嘛nia", "用户今天有喝奶茶"),
            ("你给阿白吃东西了嘛", "用户给阿白吃东西了"),
            ("你今天是不是很累呀？", "用户今天很累"),
            ("今天天气怎么样啊", "用户今天问天气"),
        ]
        for user_text, bad_summary in cases:
            kept, warnings = apply_episode_guards(
                [{"summary": bad_summary, "actors": ["用户"], "valence": 0.0}],
                user_text,
            )
            self.assertEqual(kept, [], msg=f"应拦截: {user_text!r} -> {bad_summary!r}")
            self.assertTrue(warnings)

    def test_real_user_episodes_are_kept(self):
        cases = [
            ("我今天出去玩了，你呢？", "用户今天出去玩了"),
            ("今天加班好累，想早点睡", "用户今天加班很累"),
            ("我明天要去面试，你能帮我练练吗？", "用户明天要去面试"),
            ("最近一直下雨，烦死了", "用户说最近一直下雨"),
        ]
        for user_text, good_summary in cases:
            kept, _warnings = apply_episode_guards(
                [{"summary": good_summary, "actors": ["用户"], "valence": 0.1}],
                user_text,
            )
            self.assertEqual(len(kept), 1, msg=f"不应误杀: {user_text!r} -> {good_summary!r}")

    def test_colloquial_ma_blocks_interrogative_fact(self):
        facts, _loops, warnings = apply_guards(
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "是否喝奶茶",
                    "object": "今天",
                    "statement": "用户今天喝奶茶",
                    "confidence": 0.8,
                }
            ],
            [],
            "你今天有喝奶茶嘛nia",
        )
        self.assertEqual(facts, [])
        self.assertTrue(warnings)

    def test_extract_turn_applies_episode_guards(self):
        with MemoryStore(":memory:") as store:
            record = {
                "turn_id": "t-ep-q",
                "ts_start": "2026-12-18T08:48:00.000Z",
                "request": {"messages": [{"role": "user", "content": "你今天出去玩了嘛"}]},
                "response": {"content": "本鼠没出门。"},
            }
            fake_json = json.dumps(
                {
                    "facts": [],
                    "episodes": [{"summary": "用户今天出去玩了", "actors": ["用户"], "valence": 0.2}],
                    "open_loops": [],
                },
                ensure_ascii=False,
            )
            res = extract_turn(store, record, llm=lambda _m: fake_json)
            self.assertEqual(res.status, "extracted")
            self.assertEqual(store.list_episodes(), [])
            self.assertTrue(any("第二人称问句" in w for w in res.warnings))

    def test_strict_scope_isolates_user_facts_across_characters(self):
        with MemoryStore(":memory:") as store:
            store.add_facts(
                "t1",
                "2026-12-18T08:00:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "气泡美式",
                        "statement": "用户喜欢喝气泡美式",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:linxia",
                strict_scope=True,
            )
            store.add_facts(
                "t2",
                "2026-12-18T08:05:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "珍珠奶茶",
                        "statement": "用户喜欢喝珍珠奶茶",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:shubao",
                strict_scope=True,
            )

            # 严格模式下：两个角色互相看不到对方的 user_preference
            sel_shubao_strict = select(store, "今天喝什么", scope="persona:shubao", strict_scope=True)
            stmts_strict = [p.text for p in sel_shubao_strict.core + sel_shubao_strict.relevant]
            self.assertIn("用户喜欢喝珍珠奶茶", stmts_strict)
            self.assertNotIn("用户喜欢喝气泡美式", stmts_strict)

            # 非严格模式（默认）仍保持跨角色共享 user_preference
            sel_shubao_shared = select(store, "今天喝什么", scope="persona:shubao", strict_scope=False)
            stmts_shared = [p.text for p in sel_shubao_shared.core + sel_shubao_shared.relevant]
            self.assertTrue(any("珍珠奶茶" in s or "气泡美式" in s for s in stmts_shared))


if __name__ == "__main__":
    unittest.main()
