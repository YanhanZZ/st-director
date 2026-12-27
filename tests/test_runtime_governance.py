"""运行时治理、代理与上下文压缩测试（整合 loopback、思考控制、空回复兜底、前台让路、前情提要、抗套路、多轮复读、诊断与日志）。"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import cli, director, logger, review, server, upstream
from st_director.config import load_config
from st_director.context import (
    SUMMARY_HEADER,
    clear_context_caches,
    compress_history,
    context_session_key,
    stabilize_prefix,
    strip_stage_actions,
)
from st_director.director import detect_cliche_groove, extract_character_name, resolve_scope
from st_director.memory.feedback import analyze_feedback, render_feedback_analysis
from st_director.memory.runner import LogCursor, run_extract
from st_director.memory.store import MemoryStore
from st_director.reviewlog import recent_diagnostics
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
            self.assertNotIn("reasoning_effort", captured[0])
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


def _make_long_chat(turns: int = 10) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "你是鼠宝，喜欢珍珠奶茶的小老鼠。"},
        {"role": "system", "content": "[Start a new Chat]"},
    ]
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": f"第 {i} 轮用户消息：今天聊一下第 {i} 个不同的日常话题和奶茶安排。"})
        msgs.append(
            {
                "role": "assistant",
                "content": f"第 {i} 轮角色回复：吱～本鼠收到了第 {i} 个话题，一边嘬珍珠奶茶一边陪你聊天，还和阿白分享了小零食。" * 2,
            }
        )
    return msgs


class ContextCompressionTest(unittest.TestCase):
    def test_noop_when_disabled_or_under_budget(self):
        msgs = _make_long_chat(4)
        out, meta = compress_history(msgs, max_history_chars=0)
        self.assertIsNone(meta)
        self.assertEqual(out, msgs)

        out2, meta2 = compress_history(msgs, max_history_chars=99999)
        self.assertIsNone(meta2)
        self.assertEqual(out2, msgs)

    def test_compresses_older_turns_and_preserves_prefix_recent_and_suffix(self):
        msgs = _make_long_chat(10)
        msgs.append({"role": "system", "content": "【尾注】保持原有尾部系统消息"})
        out, meta = compress_history(
            msgs, max_history_chars=400, keep_recent_turns=3, summary_max_chars=320
        )
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta["compressed_messages"], 14)  # 前 7 轮 × 2
        self.assertEqual(meta["kept_messages"], 6)  # 后 3 轮 × 2
        self.assertGreater(meta["saved_chars"], 0)
        self.assertLessEqual(meta["summary_chars"], 320)

        # 前 2 条系统提示原样保留
        self.assertEqual(out[0]["content"], msgs[0]["content"])
        self.assertEqual(out[1]["content"], msgs[1]["content"])
        # 第 3 条是前情提要
        self.assertEqual(out[2]["role"], "system")
        self.assertTrue(out[2]["content"].startswith(SUMMARY_HEADER))
        # 最近 3 轮完整保留（第 8、9、10 轮）
        self.assertIn("第 8 轮用户消息", out[3]["content"])
        self.assertIn("第 10 轮角色回复", out[-2]["content"])
        # 尾部 system 原样保留
        self.assertEqual(out[-1]["content"], "【尾注】保持原有尾部系统消息")

    def test_deduplicates_consecutive_repeated_assistant_lines_in_summary(self):
        stuck = "*鼠宝 捧着奶茶杯* 吱～今天和阿白一起在外面玩，奶茶分三份！" * 3
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "话题一"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "话题二"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "话题三"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "最新问题一"},
            {"role": "assistant", "content": "正常最新回复一"},
            {"role": "user", "content": "最新问题二"},
        ]
        out, meta = compress_history(msgs, max_history_chars=100, keep_recent_turns=2, summary_max_chars=500)
        self.assertIsNotNone(meta)
        summary = out[1]["content"]
        # 连续 3 条一模一样的卡死复读在摘要里只应出现 1 次
        self.assertEqual(summary.count("角色："), 1)

    def test_does_not_split_tool_call_and_tool_response(self):
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "早期消息一" * 20},
            {"role": "assistant", "content": "早期回复一" * 20},
            {"role": "user", "content": "查一下杭州天气" * 10},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "st_get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "杭州晴 20C"},
            {"role": "assistant", "content": "杭州今天晴天 20 度。"},
            {"role": "user", "content": "最新消息"},
        ]
        out, meta = compress_history(msgs, max_history_chars=120, keep_recent_turns=1, summary_max_chars=300)
        self.assertIsNotNone(meta)
        # 保留的 recent 不应以孤立的 role=tool 开头
        non_sys = [m for m in out if m.get("role") != "system"]
        self.assertNotEqual(non_sys[0]["role"], "tool")

    def test_before_request_wires_context_compression_and_contextual_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "m.sqlite3"
            with MemoryStore(db_path) as store:
                store.add_facts(
                    "t0",
                    "2026-12-18T00:00:00Z",
                    [
                        {
                            "kind": "user_fact",
                            "subject": "用户",
                            "predicate": "职业",
                            "object": "插画师",
                            "statement": "用户是一名插画师",
                            "confidence": 0.9,
                        }
                    ],
                )
            cfg = dataclasses.replace(
                load_config(),
                memory_db=db_path,
                memory_inject=True,
                memory_scope_by_character=False,
                memory_scope_strict=False,
                memory_contextual_query=True,
                memory_adaptive_rag=True,
                embedding_enabled=False,
                context_max_history_chars=400,
                context_keep_recent_turns=3,
                context_summary_max_chars=300,
            )
            msgs = _make_long_chat(8)
            msgs.append({"role": "user", "content": "那件事后来怎么样了？"})
            res = director.before_request(body={"messages": msgs}, turn_id="t-dir", config=cfg)
            notes = res["notes"]
            cc_notes = [n["context_compress"] for n in notes if isinstance(n, dict) and "context_compress" in n]
            self.assertEqual(len(cc_notes), 1)
            self.assertGreater(cc_notes[0]["saved_chars"], 0)
            mem_notes = [n["memory"] for n in notes if isinstance(n, dict) and "memory" in n]
            self.assertEqual(len(mem_notes), 1)
            self.assertTrue(mem_notes[0].get("contextual_query_used"))


class RecentDiagnosticsTest(unittest.TestCase):
    def test_recent_diagnostics_summarizes_ok_warn_and_error_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "trajectory-2026-12-18.jsonl"
            records = [
                {
                    "turn_id": "t1",
                    "ts_start": "2026-12-18T10:00:00.000Z",
                    "duration_ms": 4200,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {
                        "notes": [
                            {
                                "memory": {
                                    "core": [1, 2],
                                    "relevant": [3],
                                    "episodes": [4],
                                    "open_loops": [],
                                    "chars": 210,
                                    "contextual_query_used": True,
                                    "graph_hits": 1,
                                    "reranked": True,
                                }
                            },
                            {"context_compress": {"compressed_messages": 6, "saved_chars": 980, "summary_chars": 260}},
                        ]
                    },
                    "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "正常回复内容", "reasoning_content": "想了一下"},
                    "signals": {"intent": "倾诉", "intent_source": "rule", "review_clean": True},
                    "error": None,
                },
                {
                    "turn_id": "t2",
                    "ts_start": "2026-12-18T10:01:00.000Z",
                    "duration_ms": 18500,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {"notes": []},
                    "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "重试后的新回复"},
                    "signals": {
                        "intent": "提问",
                        "review_retried": True,
                        "review_retry_fixed": True,
                        "review_first_detail": [{"kind": "repetition", "level": "hard"}],
                        "empty_reply_retried": True,
                        "empty_reply_retry_fixed": True,
                    },
                    "error": None,
                },
                {
                    "turn_id": "t3",
                    "ts_start": "2026-12-18T10:02:00.000Z",
                    "duration_ms": 51000,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {"notes": []},
                    "response": {"model": "qwen3:4b", "finish_reason": "length", "content": "", "reasoning_content": "思考" * 500},
                    "signals": {},
                    "error": None,
                },
            ]
            log_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

            turns = recent_diagnostics(tmp, limit=5)
            self.assertEqual([t["turn_id"] for t in turns], ["t3", "t2", "t1"])

            # t3: 空正文且无 tool_calls -> error
            self.assertEqual(turns[0]["status"], "error")
            self.assertEqual(turns[0]["finish_reason"], "length")
            self.assertEqual(turns[0]["content_chars"], 0)
            self.assertEqual(turns[0]["reasoning_chars"], 1000)

            # t2: 重试恢复 -> warn，带首轮命中的 repetition 标记
            self.assertEqual(turns[1]["status"], "warn")
            self.assertTrue(turns[1]["review_retried"])
            self.assertEqual(turns[1]["review_first_kinds"], ["repetition"])
            self.assertTrue(turns[1]["empty_reply_retried"])

            # t1: 正常，含记忆与压缩摘要
            self.assertEqual(turns[2]["status"], "ok")
            self.assertEqual(turns[2]["memory"]["chars"], 210)
            self.assertTrue(turns[2]["memory"]["contextual_used"])
            self.assertEqual(turns[2]["memory"]["graph_hits"], 1)
            self.assertTrue(turns[2]["memory"]["reranked"])
            self.assertEqual(turns[2]["context_compress"]["saved_chars"], 980)


class ContextActionStripTest(unittest.TestCase):
    def test_strip_stage_actions_keeps_dialogue_and_falls_back_on_pure_action(self):
        rp = (
            "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n"
            "\"吱！圣诞节本鼠准备了一棵迷你珍珠圣诞树！\"\n\n"
            "*它的小尾巴摇成了螺旋桨。*"
        )
        stripped = strip_stage_actions(rp)
        self.assertNotIn("黑糖珍珠从腮帮子里滚出来", stripped)
        self.assertNotIn("螺旋桨", stripped)
        self.assertIn("圣诞节本鼠准备了一棵迷你珍珠圣诞树", stripped)

        with_paren = "（轻轻蹭了蹭你的手背）今晚记得早点休息呀！"
        self.assertEqual(strip_stage_actions(with_paren), "今晚记得早点休息呀！")

        pure_action = "*抱住你轻轻拍背*"
        self.assertEqual(strip_stage_actions(pure_action), pure_action)

    def test_compress_history_strips_assistant_stage_actions_and_dedups_spoken_text(self):
        msgs = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "圣诞节要到了，你有准备圣诞树嘛"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来。*\n\"吱！准备了一棵迷你圣诞树！\"",
            },
            {"role": "user", "content": "真可爱"},
            {
                "role": "assistant",
                "content": "*鼠宝的小尾巴摇成了螺旋桨，豆豆眼亮晶晶。*\n\"吱！准备了一棵迷你圣诞树！\"",
            },
            {"role": "user", "content": "明天去逛超市吗"},
            {"role": "assistant", "content": "好呀，一起去买草莓和热可可！"},
            {"role": "user", "content": "现在几点"},
        ]
        compressed, meta = compress_history(
            msgs, max_history_chars=60, keep_recent_turns=1, summary_max_chars=400
        )
        self.assertIsNotNone(meta)
        self.assertGreaterEqual(meta.get("actions_stripped", 0), 2)
        summary = compressed[1]["content"]
        self.assertIn("【前情提要】", summary)
        self.assertIn("迷你圣诞树", summary)
        self.assertNotIn("黑糖珍珠从腮帮子里滚出来", summary)
        # 两条不同动作但台词完全一致的助手回复被去重为 1 条
        self.assertEqual(summary.count("迷你圣诞树"), 1)


class ScopeAlignmentTest(unittest.TestCase):
    def test_extract_character_name_from_sillytavern_prompt(self):
        msgs = [
            {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."},
            {"role": "system", "content": "# 角色档案：奶茶鼠"},
            {"role": "user", "content": "你好"},
        ]
        self.assertEqual(extract_character_name(msgs), "鼠宝")

        cfg_on = dataclasses.replace(load_config(), memory_scope_by_character=True)
        # 无 header 时自动提取可读角色名「鼠宝」，与扩展请求头 X-St-Director-Character 完全对齐
        self.assertEqual(resolve_scope({"messages": msgs}, cfg_on), "鼠宝")
        # 有显式 header 时 header 优先
        self.assertEqual(resolve_scope({"messages": msgs}, cfg_on, "林夏"), "林夏")

    def test_resolve_scope_falls_back_to_persona_hash_for_custom_prompt(self):
        msgs = [{"role": "system", "content": "你是一个安静的旧书店老板。"}]
        cfg_on = dataclasses.replace(load_config(), memory_scope_by_character=True)
        self.assertEqual(extract_character_name(msgs), "")
        self.assertTrue(resolve_scope({"messages": msgs}, cfg_on).startswith("persona:"))

    def test_rename_scope_migrates_all_tables_safely(self):
        with MemoryStore(":memory:") as store:
            store.add_facts(
                "t1",
                "2026-12-18T10:00:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "黑糖珍珠",
                        "statement": "用户喜欢黑糖珍珠",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:abc123",
                strict_scope=True,
            )
            store.add_episodes(
                "t1",
                "2026-12-18T10:00:00Z",
                [{"summary": "用户今天聊到奶茶", "actors": ["用户"], "valence": 0.3}],
                scope="persona:abc123",
            )
            store.add_open_loops(
                "t1",
                "2026-12-18T10:00:00Z",
                [{"subject": "用户", "intent": "明天买珍珠奶茶", "due": "2026-12-19"}],
                scope="persona:abc123",
            )
            store.save_relationship(
                {
                    "closeness": 0.4,
                    "trust": 0.5,
                    "tension": 0.0,
                    "mood": 0.3,
                    "stage": "熟络",
                    "turns": 3,
                    "last_ts": "2026-12-18T10:00:00Z",
                },
                scope="persona:abc123",
            )

            moved = store.rename_scope("persona:abc123", "鼠宝")
            self.assertEqual(moved["facts"], 1)
            self.assertEqual(moved["episodes"], 1)
            self.assertEqual(moved["open_loops"], 1)
            self.assertEqual(moved["relationship_scopes"], 1)

            self.assertEqual(len(store.list_facts(scope="鼠宝", strict_scope=True)), 1)
            self.assertEqual(len(store.list_facts(scope="persona:abc123", strict_scope=True)), 0)
            self.assertEqual(store.get_relationship(scope="鼠宝")["turns"], 3)


class AntiClicheDirectorTest(unittest.TestCase):
    def test_detect_cliche_groove_catches_repeated_opening_actions(self):
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "圣诞节准备怎么过呀"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵抖成小风扇，黑糖珍珠从腮帮子里滚出来，在空中画出一道彩虹。*\n\n今天去彩虹奶茶店！",
            },
            {"role": "user", "content": "明天又要早起"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n别怕，本鼠陪你赖床！",
            },
            {"role": "user", "content": "晚饭吃什么"},
        ]
        hit = detect_cliche_groove(msgs)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit["triggered"])
        self.assertGreaterEqual(hit["opening_similarity"], 0.45)

    def test_detect_cliche_groove_ignores_varied_replies(self):
        msgs = [
            {"role": "user", "content": "今天天气怎么样"},
            {"role": "assistant", "content": "窗外正下着细雨，我刚把热拿铁端到吧台边，要不要先暖暖手？"},
            {"role": "user", "content": "你最近在看什么书"},
            {"role": "assistant", "content": "书架最上层那本旧航海日记刚翻完一半，写临港老码头的部分挺有意思。"},
            {"role": "user", "content": "明天几点开门"},
        ]
        self.assertIsNone(detect_cliche_groove(msgs))

    def test_before_request_injects_anticliche_hint_and_diagnostics_surfaces_it(self):
        cfg = dataclasses.replace(
            load_config(),
            memory_inject=False,
            director_anticliche_enabled=True,
            intent_enabled=False,
            tool_routing_enabled=False,
            context_max_history_chars=0,
        )
        msgs = [
            {"role": "user", "content": "一"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵抖成小风扇，黑糖珍珠从腮帮子里滚出来，在空中画出一道彩虹。*\n\n回复一。",
            },
            {"role": "user", "content": "二"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n回复二。",
            },
            {"role": "user", "content": "三"},
        ]
        res = director.before_request(body={"messages": msgs}, turn_id="t-ac", config=cfg)
        self.assertTrue(any("【表达微调】" in str(m.get("content")) for m in res["body"]["messages"]))
        ac_notes = [n for n in res["notes"] if isinstance(n, dict) and "anti_cliche" in n]
        self.assertEqual(len(ac_notes), 1)

        with tempfile.TemporaryDirectory() as tmp:
            rec = {
                "turn_id": "t-ac",
                "ts_start": "2026-12-18T11:00:00.000Z",
                "duration_ms": 5000,
                "request": {"model": "qwen3:4b"},
                "director": {"notes": res["notes"]},
                "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "全新的开场回复"},
                "signals": {},
                "error": None,
            }
            (Path(tmp) / "trajectory-2026-12-18.jsonl").write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            diag = recent_diagnostics(tmp, limit=1)
            self.assertTrue(diag[0]["anti_cliche"]["triggered"])


class FeedbackAttributionAndCliModeTest(unittest.TestCase):
    def test_analyze_feedback_classifies_repetition_empty_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prev = "*鼠宝 用小短爪拍了拍茶杯，咕嘟咕嘟地吸了一口，露出狡黠笑容。本鼠今天把奶茶分成了三份！*"
            records = [
                {
                    "turn_id": "t-rep",
                    "ts_start": "2026-12-18T08:48:00.000Z",
                    "duration_ms": 9000,
                    "request": {
                        "model": "qwen3:1.7b",
                        "messages": [
                            {"role": "assistant", "content": prev},
                            {"role": "user", "content": "你今天出去玩了嘛"},
                        ],
                    },
                    "response": {"model": "qwen3:1.7b", "finish_reason": "stop", "content": prev},
                    "signals": {},
                },
                {
                    "turn_id": "t-slow-empty",
                    "ts_start": "2026-12-18T09:10:00.000Z",
                    "duration_ms": 48000,
                    "request": {
                        "model": "qwen3:4b",
                        "messages": [{"role": "user", "content": "外星老家找你吗"}],
                    },
                    "response": {"model": "qwen3:4b", "finish_reason": "length", "content": ""},
                    "signals": {},
                },
            ]
            (tmp_path / "trajectory-2026-12-18.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
            )
            fbs = [
                {"action": "swipe", "turn_id": "t-rep", "matched": True, "swipe_count": 2},
                {"action": "swipe", "turn_id": "t-slow-empty", "matched": True, "swipe_count": 1},
            ]
            (tmp_path / "feedback-2026-12-18.jsonl").write_text(
                "\n".join(json.dumps(f, ensure_ascii=False) for f in fbs) + "\n", encoding="utf-8"
            )

            report = analyze_feedback(tmp_path)
            self.assertEqual(report["analyzed_turns"], 2)
            self.assertEqual(report["by_reason"]["verbatim_repetition"], 1)
            self.assertEqual(report["by_reason"]["empty_or_truncated"], 1)
            self.assertEqual(report["by_reason"]["slow_latency"], 1)
            self.assertEqual(report["by_model"]["qwen3:1.7b"]["turns"], 1)
            self.assertEqual(report["by_model"]["qwen3:4b"]["turns"], 1)

            rendered = render_feedback_analysis(report)
            self.assertIn("严重自复读", rendered)
            self.assertIn("空回复或长度截断", rendered)

    def test_cli_parses_consolidate_mode_and_feedback_analyze(self):
        parser = cli.build_parser()
        args1 = parser.parse_args(["memory", "consolidate", "--mode", "rule", "--dry-run"])
        self.assertEqual(args1.mode, "rule")
        self.assertTrue(args1.dry_run)

        args2 = parser.parse_args(["memory", "feedback", "--analyze"])
        self.assertTrue(args2.analyze)


class AlternatingAntiClicheTest(unittest.TestCase):
    TEMPLATE_A = (
        "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n"
        "\"吱！今天也要元气满满呀～\""
    )
    TEMPLATE_B = (
        "*鼠宝的小尾巴轻轻卷成软乎乎的时钟，黑糖珍珠在时钟里跳着小圆舞。*\n\n"
        "\"吱！现在是写完周报就能开心的甜时刻啦～\""
    )
    TEMPLATE_A2 = (
        "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n"
        "\"吱！你刚刚问时间来着对吧？\""
    )

    def test_detect_cliche_groove_catches_aba_alternating_loop(self):
        msgs = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": self.TEMPLATE_A},
            {"role": "user", "content": "现在几点"},
            {"role": "assistant", "content": self.TEMPLATE_B},
            {"role": "user", "content": "我想知道具体时间"},
            {"role": "assistant", "content": self.TEMPLATE_A2},
            {"role": "user", "content": "再说一遍几点了"},
        ]
        groove = director.detect_cliche_groove(msgs)
        self.assertIsNotNone(groove)
        self.assertTrue(groove["triggered"])
        self.assertEqual(groove["pair_gap"], 2)
        self.assertGreaterEqual(groove["opening_similarity"], 0.9)
        self.assertIn("repeated_phrase", groove)
        self.assertIn("黑糖珍珠", groove["repeated_phrase"])

        hint = director._build_anticliche_hint(groove)
        self.assertIn("【表达微调】", hint)
        self.assertIn("隔轮循环", hint)
        self.assertIn(groove["repeated_phrase"], hint)

    def test_before_request_injects_targeted_aba_hint(self):
        cfg = SimpleNamespace(
            memory_inject=False,
            director_anticliche_enabled=True,
            inject_position="tail_system",
        )
        body = {
            "model": "m",
            "messages": [
                {"role": "system", "content": "角色卡"},
                {"role": "user", "content": "一"},
                {"role": "assistant", "content": self.TEMPLATE_A},
                {"role": "user", "content": "二"},
                {"role": "assistant", "content": self.TEMPLATE_B},
                {"role": "user", "content": "三"},
                {"role": "assistant", "content": self.TEMPLATE_A2},
                {"role": "user", "content": "四"},
            ],
        }
        res = director.before_request(body=body, turn_id="t-aba", config=cfg)
        injected = res["body"]["messages"][-1]["content"]
        self.assertIn("【表达微调】", injected)
        self.assertIn("严禁再使用", injected)
        self.assertTrue(any("anti_cliche" in n for n in res["notes"]))

    def test_varied_four_turns_do_not_trigger(self):
        msgs = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "早上好"},
            {"role": "assistant", "content": "早呀！窗外太阳照进来暖洋洋的，你昨晚睡得香吗？"},
            {"role": "user", "content": "刚吃完面"},
            {"role": "assistant", "content": "哇，什么浇头的面呀？听起来就很有食欲。"},
            {"role": "user", "content": "番茄鸡蛋"},
            {"role": "assistant", "content": "经典搭配永不出错，酸酸甜甜最开胃了。"},
            {"role": "user", "content": "下午去散步"},
        ]
        self.assertIsNone(director.detect_cliche_groove(msgs))


class MultiTurnRepetitionReviewTest(unittest.TestCase):
    def test_review_catches_alternating_repetition_across_recent_window(self):
        reply_a = (
            "*鼠宝的小尾巴轻轻卷成软乎乎的时钟，黑糖珍珠在时钟里跳着小圆舞。*\n\n"
            "\"吱！现在是写完周报就能追着彩虹跑的甜时刻啦～\""
        )
        reply_b = (
            "*鼠宝的小圆耳朵轻轻抖动，圆滚滚地滚到你手边蹭了蹭。*\n\n"
            "\"吱！别急嘛，咱们先把周报收个尾再出门买奶茶！\""
        )
        # 仅比上一条（reply_b）时不会命中，但传入最近两轮 [reply_b, reply_a] 时能抓住隔轮复读
        single = review.review(reply_a, previous_assistant=reply_b)
        self.assertFalse(single.blocked)

        windowed = review.review(reply_a, previous_assistant=[reply_b, reply_a])
        self.assertTrue(windowed.blocked)
        self.assertIn("repetition", windowed.kinds)
        self.assertIn("前第 2 条", windowed.findings[0].detail)

    def test_recent_assistant_texts_respects_limit_and_skips_trailing_prefill(self):
        msgs = [
            {"role": "system", "content": "卡"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
            {"role": "user", "content": "u5"},
            {"role": "assistant", "content": "continue-prefill"},
        ]
        self.assertEqual(server.Handler._recent_assistant_texts(msgs, limit=3), ["a4", "a3", "a2"])
        self.assertEqual(server.Handler._last_assistant_text(msgs), "a4")


class PerModelThinkControlTest(unittest.TestCase):
    def setUp(self):
        upstream.clear_ollama_probe_cache()
        self.addCleanup(upstream.clear_ollama_probe_cache)

    def test_resolve_reasoning_effort_single_and_per_model_map(self):
        self.assertEqual(upstream.resolve_reasoning_effort("none", "qwen3:4b"), "none")
        self.assertEqual(upstream.resolve_reasoning_effort("", "qwen3:4b"), "")

        spec = "qwen3:1.7b=none,qwen3:4b=, *=low"
        self.assertEqual(upstream.resolve_reasoning_effort(spec, "qwen3:1.7b"), "none")
        self.assertEqual(upstream.resolve_reasoning_effort(spec, "qwen3:4b"), "")
        self.assertEqual(upstream.resolve_reasoning_effort(spec, "other-model"), "low")

        spec_no_default = "qwen3:1.7b=none,qwen3:4b="
        self.assertEqual(upstream.resolve_reasoning_effort(spec_no_default, "unknown"), "")

    def test_ollama_template_guard_blocks_hardcoded_think_and_allows_conditional(self):
        hardcoded_tpl = "{{- if and (ne .Role \"assistant\") $last }}<|im_start|>assistant\n<think>\n{{ end }}"
        cond_tpl = "{{- if and $.IsThinkSet (not $.Think) }}<think>\n\n</think>\n\n{{ end }}"

        calls: list[str] = []

        class _FakeResp:
            status = 200

            def __init__(self, template: str):
                self._data = json.dumps({"template": template}).encode("utf-8")

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            name = payload["name"]
            calls.append(name)
            return _FakeResp(hardcoded_tpl if name == "qwen3:4b" else cond_tpl)

        cfg = SimpleNamespace(
            upstream_base_url="http://127.0.0.1:11434/v1",
            upstream_reasoning_effort="none",
            upstream_disable_thinking=False,
            upstream_min_max_tokens=0,
        )
        with mock.patch("st_director.upstream.urlopen_smart", side_effect=fake_urlopen):
            body_4b, inj_4b = upstream.apply_upstream_options(cfg, {"model": "qwen3:4b", "messages": []})
            self.assertNotIn("reasoning_effort", body_4b)
            self.assertEqual(inj_4b, [])

            # 第二次命中缓存，不再重复请求 /api/show
            body_4b_2, _ = upstream.apply_upstream_options(cfg, {"model": "qwen3:4b", "messages": []})
            self.assertNotIn("reasoning_effort", body_4b_2)
            self.assertEqual(calls, ["qwen3:4b"])

            body_17b, inj_17b = upstream.apply_upstream_options(cfg, {"model": "qwen3:1.7b", "messages": []})
            self.assertEqual(body_17b.get("reasoning_effort"), "none")
            self.assertEqual(inj_17b, ["reasoning_effort"])
            self.assertEqual(calls, ["qwen3:4b", "qwen3:1.7b"])


class ForegroundYieldTest(unittest.TestCase):
    def setUp(self):
        with server.Handler.inflight_lock:
            self._orig_inflight = server.Handler.inflight
            self._orig_finished = server.Handler.last_chat_finished_at
            server.Handler.inflight = 0
            server.Handler.last_chat_finished_at = 0.0
        self.addCleanup(self._restore)

    def _restore(self):
        with server.Handler.inflight_lock:
            server.Handler.inflight = self._orig_inflight
            server.Handler.last_chat_finished_at = self._orig_finished

    def test_bound_handler_updates_base_handler_inflight_and_cooldown(self):
        cfg = SimpleNamespace(background_idle_seconds=15.0)
        BoundHandler = type("BoundHandler", (server.Handler,), {"config": cfg})
        inst = BoundHandler.__new__(BoundHandler)

        observed_inside: list[tuple[int, bool]] = []

        def fake_inner(_incoming):
            observed_inside.append((server._inflight(), server._background_can_run(cfg)))

        inst._handle_chat_inner = fake_inner
        inst._handle_chat({"model": "m", "messages": []})

        self.assertEqual(observed_inside, [(1, False)])
        self.assertEqual(server._inflight(), 0)
        self.assertGreater(server.Handler.last_chat_finished_at, 0.0)
        # 刚结束仍在 15s 静默期内，后台 worker 必须继续让路
        self.assertFalse(server._background_can_run(cfg, now=server.Handler.last_chat_finished_at + 5.0))
        # 超过静默期后放行
        self.assertTrue(server._background_can_run(cfg, now=server.Handler.last_chat_finished_at + 16.0))

    def test_run_extract_yields_mid_batch_without_losing_cursor_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            db = root / "memory.sqlite3"

            def make_rec(tid: str, text: str) -> dict:
                return {
                    "turn_id": tid,
                    "ts_start": "2026-12-19T10:00:00Z",
                    "upstream": {"status": 200},
                    "client": {},
                    "request": {"messages": [{"role": "user", "content": text}]},
                    "response": {"content": "好的呀"},
                }

            log_file = log_dir / "trajectory-2026-12-19.jsonl"
            log_file.write_text(
                json.dumps(make_rec("turn-1", "我养了一只柯基"), ensure_ascii=False)
                + "\n"
                + json.dumps(make_rec("turn-2", "明天要去北京出差"), ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

            cfg = SimpleNamespace(log_dir=log_dir, memory_db=db, memory_extract_assistant=False)
            cursor = LogCursor()
            busy = {"flag": False}
            extracted_ids: list[str] = []

            def fake_llm(prompt: str) -> str:
                # 抽完第 1 轮时模拟前台聊天进来，触发中途让路
                extracted_ids.append(prompt[:20])
                busy["flag"] = True
                return json.dumps({"facts": [], "episodes": [], "open_loops": []})

            r1 = run_extract(
                cfg,
                limit=5,
                cursor=cursor,
                llm=fake_llm,
                should_continue=lambda: not busy["flag"],
            )
            self.assertEqual([r.turn_id for r in r1.results], ["turn-1"])

            # 前台空闲后再次运行，游标必须精确衔接 turn-2，不丢记录
            busy["flag"] = False
            r2 = run_extract(
                cfg,
                limit=5,
                cursor=cursor,
                llm=lambda _p: json.dumps({"facts": [], "episodes": [], "open_loops": []}),
                should_continue=lambda: not busy["flag"],
            )
            self.assertEqual([r.turn_id for r in r2.results], ["turn-2"])

    def test_config_background_idle_seconds_default_and_override(self):
        with mock.patch("st_director.config.load_dotenv", lambda *_a, **_kw: None):
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg_default = load_config()
            self.assertEqual(cfg_default.background_idle_seconds, 15.0)
            self.assertEqual(cfg_default.summary()["background_idle_seconds"], 15.0)

            with mock.patch.dict(os.environ, {"BACKGROUND_IDLE_SECONDS": "0"}, clear=True):
                cfg_zero = load_config()
            self.assertEqual(cfg_zero.background_idle_seconds, 0.0)


class LoggerWriteSafetyTest(unittest.TestCase):
    def test_write_turn_appends_complete_utf8_jsonl_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(log_enabled=True, log_dir=Path(tmp))
            rec = {"turn_id": "t-1", "ts_start": "2026-12-19T12:00:00Z", "msg": "中文测试" * 500}
            logger.write_turn(cfg, rec)
            files = list(Path(tmp).glob("trajectory-*.jsonl"))
            self.assertEqual(len(files), 1)
            raw = files[0].read_text(encoding="utf-8")
            self.assertTrue(raw.endswith("\n"))
            self.assertEqual(json.loads(raw), rec)


class KVCachePrefixAndEpochCompactionTest(unittest.TestCase):
    def setUp(self):
        clear_context_caches()
        self.addCleanup(clear_context_caches)

    def test_stabilize_prefix_relocates_oscillating_world_info_and_keeps_static_prefix_identical(self):
        s0 = {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."}
        s2 = {"role": "system", "content": "# 角色档案：奶茶鼠\n喜欢珍珠奶茶和芝士蛋糕。"}
        s3 = {"role": "system", "content": "[Start a new Chat]"}
        wi_a = {"role": "system", "content": "[背景彩蛋：外星小白鼠的地球滞留事件] " + "设定" * 40}
        wi_b = {"role": "system", "content": "[互动指引：阿鼠的治愈与废话哲学] " + "指引" * 40}

        key = context_session_key([s0, wi_a, s2, s3], scope="鼠宝")

        # Turn 1：首次观测不做猜测
        t1 = [s0, wi_a, s2, s3, {"role": "user", "content": "你好"}]
        out1, meta1 = stabilize_prefix(t1, session_key=key)
        self.assertIsNone(meta1)
        self.assertEqual(out1, t1)

        # Turn 2：World Info 从 wi_a 切换成 wi_b -> 立刻识别 wi_a / wi_b 易变并把 wi_b 移至尾部
        t2 = [s0, wi_b, s2, s3, {"role": "user", "content": "你好"}, {"role": "assistant", "content": "吱～"}, {"role": "user", "content": "今天好累"}]
        out2, meta2 = stabilize_prefix(t2, session_key=key)
        self.assertIsNotNone(meta2)
        self.assertEqual(meta2["relocated"], 1)
        self.assertEqual(out2[:3], [s0, s2, s3])
        self.assertEqual(out2[-1], wi_b)

        # Turn 3：World Info 又切回 wi_a -> wi_a 同样移至尾部，静态前缀与 Turn 2 逐字节一致
        t3 = [s0, wi_a, s2, s3, *t2[4:], {"role": "assistant", "content": "摸摸头"}, {"role": "user", "content": "吃啥"}]
        out3, meta3 = stabilize_prefix(t3, session_key=key)
        self.assertIsNotNone(meta3)
        self.assertEqual(out3[:3], out2[:3])
        self.assertEqual(out3[-1], wi_a)

        # Turn 4：未触发任何 World Info -> 前缀仍然与 Turn 2/3 完全一致
        t4 = [s0, s2, s3, *t3[4:], {"role": "assistant", "content": "芝士蛋糕"}, {"role": "user", "content": "好呀"}]
        out4, meta4 = stabilize_prefix(t4, session_key=key)
        self.assertIsNone(meta4)
        self.assertEqual(out4[:3], out3[:3])

    def test_stabilize_prefix_respects_before_last_user_and_skips_merge_first_system(self):
        s0 = {"role": "system", "content": "main"}
        s2 = {"role": "system", "content": "card"}
        wi1 = {"role": "system", "content": "lore-1"}
        wi2 = {"role": "system", "content": "lore-2"}
        key = "s:pos"

        stabilize_prefix([s0, wi1, s2, {"role": "user", "content": "u1"}], session_key=key, inject_position="before_last_user")
        out, meta = stabilize_prefix(
            [s0, wi2, s2, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}],
            session_key=key,
            inject_position="before_last_user",
        )
        self.assertIsNotNone(meta)
        self.assertEqual(out[:2], [s0, s2])
        self.assertEqual(out[-2], wi2)
        self.assertEqual(out[-1]["content"], "u2")

        # merge_first_system 必须跳过重排
        raw = [s0, wi1, s2, {"role": "user", "content": "u3"}]
        out_m, meta_m = stabilize_prefix(raw, session_key=key, inject_position="merge_first_system")
        self.assertIsNone(meta_m)
        self.assertEqual(out_m, raw)

    def test_stabilize_prefix_promotes_permanently_edited_persona_after_streak(self):
        s0 = {"role": "system", "content": "main"}
        card_v1 = {"role": "system", "content": "card v1"}
        card_v2 = {"role": "system", "content": "card v2 edited"}
        key = "s:edit"

        stabilize_prefix([s0, card_v1, {"role": "user", "content": "u1"}], session_key=key)
        # 永久修改角色卡后，连续稳定出现 3 轮即自动晋升回静态前缀
        out1, meta1 = stabilize_prefix([s0, card_v2, {"role": "user", "content": "u2"}], session_key=key)
        self.assertIsNotNone(meta1)
        out2, meta2 = stabilize_prefix([s0, card_v2, {"role": "user", "content": "u3"}], session_key=key)
        self.assertIsNotNone(meta2)
        out3, meta3 = stabilize_prefix([s0, card_v2, {"role": "user", "content": "u4"}], session_key=key)
        self.assertIsNone(meta3)
        self.assertEqual(out3[:2], [s0, card_v2])

    def test_epoch_compaction_freezes_summary_across_turns_until_budget_exceeded(self):
        key = "s:epoch"
        # 构造 8 轮对话，总长 ~1100 字，首次触顶阈值 700，保留最近 2 轮（~300 字）+ 摘要（~260 字）= ~560 字
        msgs = _make_long_chat(8)
        out1, meta1 = compress_history(
            msgs, max_history_chars=780, keep_recent_turns=2, summary_max_chars=260, session_key=key
        )
        self.assertIsNotNone(meta1)
        self.assertFalse(meta1["epoch_reused"])
        frozen_summary = out1[2]["content"]

        # 新增第 9 轮（短消息）：仍在 780 预算内，应逐字节复用同一份【前情提要】与切分点
        msgs_t9 = [
            *msgs,
            {"role": "user", "content": "第 9 轮短问"},
            {"role": "assistant", "content": "第 9 轮短答"},
        ]
        out2, meta2 = compress_history(
            msgs_t9, max_history_chars=780, keep_recent_turns=2, summary_max_chars=260, session_key=key
        )
        self.assertIsNotNone(meta2)
        self.assertTrue(meta2["epoch_reused"])
        self.assertEqual(out2[2]["content"], frozen_summary)
        # 除尾部新增 2 条消息外，前面整段（静态前缀 + 前情提要 + 旧 recent）逐条完全一致
        self.assertEqual(out2[:-2], out1)

        # 继续追加一大段话超过预算 780 -> 自动触发 Epoch 2 重压
        msgs_t10 = [
            *msgs_t9,
            {"role": "user", "content": "很长的新一轮用户消息" * 30},
            {"role": "assistant", "content": "很长的新一轮助手回复" * 30},
        ]
        out3, meta3 = compress_history(
            msgs_t10, max_history_chars=780, keep_recent_turns=2, summary_max_chars=260, session_key=key
        )
        self.assertIsNotNone(meta3)
        self.assertFalse(meta3["epoch_reused"])
        self.assertGreater(meta3["compressed_messages"], meta1["compressed_messages"])

        # 若用户编辑了早期历史（older_hash 不匹配），缓存自动失效并重新计算
        edited = list(msgs_t9)
        edited[2] = {"role": "user", "content": "被手动改写过的早期消息"}
        out_edited, meta_edited = compress_history(
            edited, max_history_chars=780, keep_recent_turns=2, summary_max_chars=260, session_key=key
        )
        self.assertIsNotNone(meta_edited)
        self.assertFalse(meta_edited["epoch_reused"])

    def test_before_request_stabilizes_and_freezes_prefix_end_to_end(self):
        cfg = dataclasses.replace(
            load_config(),
            memory_inject=False,
            intent_enabled=False,
            tool_routing_enabled=False,
            time_inject=False,
            director_anticliche_enabled=False,
            cache_stabilize_prefix=True,
            context_max_history_chars=820,
            context_keep_recent_turns=2,
            context_summary_max_chars=260,
        )
        s0 = {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."}
        wi1 = {"role": "system", "content": "[背景彩蛋] 外星小白鼠"}
        wi2 = {"role": "system", "content": "[互动指引] 废话哲学"}
        s2 = {"role": "system", "content": "# 角色档案：奶茶鼠"}
        hist = _make_long_chat(7)[2:]  # 去掉默认 system，仅取对话体

        r1 = director.before_request(body={"messages": [s0, wi1, s2, *hist]}, turn_id="t1", config=cfg, scope="鼠宝")
        cc1 = next(n["context_compress"] for n in r1["notes"] if "context_compress" in n)
        self.assertFalse(cc1["epoch_reused"])

        r2 = director.before_request(
            body={"messages": [s0, wi2, s2, *hist, {"role": "user", "content": "短问"}]},
            turn_id="t2",
            config=cfg,
            scope="鼠宝",
        )
        pc2 = [n["prefix_cache"] for n in r2["notes"] if "prefix_cache" in n]
        cc2 = [n["context_compress"] for n in r2["notes"] if "context_compress" in n]
        self.assertEqual(len(pc2), 1)
        self.assertEqual(pc2[0]["relocated"], 1)
        self.assertEqual(len(cc2), 1)
        self.assertTrue(cc2[0]["epoch_reused"])
        self.assertEqual(r2["body"]["messages"][:2], [s0, s2])
        self.assertEqual(r2["body"]["messages"][-1], wi2)

    def test_stabilize_prefix_multislot_gate_keeps_two_large_wi_and_relocates_on_third(self):
        s0 = {"role": "system", "content": "main"}
        s2 = {"role": "system", "content": "card"}
        big_a = {"role": "system", "content": "[大世界书A] " + "背景设定" * 350}  # ~1400 chars > 800
        big_b = {"role": "system", "content": "[大世界书B] " + "互动指引" * 350}  # ~1400 chars > 800
        big_c = {"role": "system", "content": "[大世界书C] " + "新场景设定" * 300}  # ~1500 chars > 800
        key = "s:multislot"

        # Turn 1 (big_a) & Turn 2 (big_b) & Turn 3 (big_a): 仅 2 种超大世界书交替，保留原位吃 Ollama 多 Slot
        out1, meta1 = stabilize_prefix([s0, big_a, s2, {"role": "user", "content": "u1"}], session_key=key)
        self.assertIsNone(meta1)
        out2, meta2 = stabilize_prefix([s0, big_b, s2, {"role": "user", "content": "u2"}], session_key=key)
        self.assertIsNone(meta2)
        self.assertEqual(out2[1], big_b)
        out3, meta3 = stabilize_prefix([s0, big_a, s2, {"role": "user", "content": "u3"}], session_key=key)
        self.assertIsNone(meta3)
        self.assertEqual(out3[1], big_a)

        # Turn 4 (big_c): 第 3 种变体出现 -> 确认击穿多 Slot，立刻开启尾移保护长对话前缀
        out4, meta4 = stabilize_prefix([s0, big_c, s2, {"role": "user", "content": "u4"}], session_key=key)
        self.assertIsNotNone(meta4)
        self.assertEqual(meta4["relocated"], 1)
        self.assertEqual(meta4["volatile_variants"], 3)
        self.assertEqual(out4[:2], [s0, s2])
        self.assertEqual(out4[-1], big_c)

        # 显式设 max_relocate_chars=0（单 Slot 部署）时，2 种超大世界书也会立即尾移
        clear_context_caches()
        stabilize_prefix([s0, big_a, s2, {"role": "user", "content": "u1"}], session_key=key, max_relocate_chars=0)
        out_single, meta_single = stabilize_prefix(
            [s0, big_b, s2, {"role": "user", "content": "u2"}], session_key=key, max_relocate_chars=0
        )
        self.assertIsNotNone(meta_single)
        self.assertEqual(out_single[-1], big_b)


class ActionSkeletonAntiClicheTest(unittest.TestCase):
    def test_detect_cliche_groove_catches_prop_swapped_stage_actions(self):
        # 复现 2026-12-20 真实日志：换掉道具名（小珍珠 -> 芝士奶盖小碎块）后仍应被动作骨架抓出
        msgs = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "周报写完啦"},
            {
                "role": "assistant",
                "content": (
                    "*耳朵轻轻抖了抖，从腮帮子里悄悄掏出一颗小珍珠，轻轻放在你手心，像在说悄悄话。*\n\n"
                    "\"写完了呀～太棒了！本鼠刚刚在阳台上晒太阳看见一只纸飞机。\""
                ),
            },
            {"role": "user", "content": "好耶，明天吃什么"},
            {
                "role": "assistant",
                "content": (
                    "*耳朵轻轻抖了抖，从腮帮子里掏出一颗芝士奶盖小碎块，轻轻放在你手心，像在说悄悄话。*\n\n"
                    "\"芝士蛋糕？本鼠想吃那种会发光的芝士蛋糕哦～\""
                ),
            },
            {"role": "user", "content": "晚安啦"},
        ]
        groove = detect_cliche_groove(msgs)
        self.assertIsNotNone(groove)
        assert groove is not None
        self.assertTrue(groove["triggered"])
        self.assertGreaterEqual(groove.get("action_similarity", 0.0), 0.7)
        self.assertIn("repeated_phrase", groove)

        # 另一组真实日志：前缀加环境描写（阳光刚好照在奶茶杯上）导致 [:34] 错位，动作骨架仍能抓出
        msgs2 = [
            {"role": "user", "content": "下午好"},
            {
                "role": "assistant",
                "content": (
                    "*阳光刚好照在奶茶杯上，鼠宝的耳朵轻轻一抖，从腮帮子里滚出一颗黑糖珍珠，轻轻落在你手边的笔记本上。*\n\n"
                    "\"吱～下午好呀！太阳晒得正好。\""
                ),
            },
            {"role": "user", "content": "呼啦呼啦"},
            {
                "role": "assistant",
                "content": (
                    "*耳朵突然一抖，从腮帮子里滚出一颗黑糖珍珠，像小星星一样在空中划了个圈。*\n\n"
                    "\"呼啦呼啦嘿～本鼠刚刚在沙发上打了个滚。\""
                ),
            },
            {"role": "user", "content": "哈哈"},
        ]
        groove2 = detect_cliche_groove(msgs2)
        self.assertIsNotNone(groove2)
        assert groove2 is not None
        self.assertTrue(groove2["triggered"])
        self.assertGreaterEqual(groove2.get("action_similarity", 0.0), 0.42)

    def test_detect_cliche_groove_zero_false_positive_on_varied_stage_actions(self):
        msgs = [
            {"role": "user", "content": "今天天气怎么样"},
            {"role": "assistant", "content": "*端起桌上的热拿铁抿了一口，抬头看向窗外飘落的细雨。*\n今天挺冷的。"},
            {"role": "user", "content": "你在看什么书"},
            {"role": "assistant", "content": "*合上刚翻完的旧航海日记，顺手把书签夹回第三页。*\n这本书挺有意思。"},
            {"role": "user", "content": "出门要带伞吗"},
            {"role": "assistant", "content": "*从背包里翻出一把折伞递给你，嘴角弯起一点笑意。*\n别淋湿啦。"},
            {"role": "user", "content": "走吧"},
        ]
        self.assertIsNone(detect_cliche_groove(msgs))


class EmbeddingFallbackObservabilityTest(unittest.TestCase):
    def test_vector_scores_for_reports_fallback_status_and_before_request_surfaces_it(self):
        from st_director.embedding import save_vector
        from st_director.memory.retrieve import vector_scores_for

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "m.sqlite3"
            with MemoryStore(db_path) as store:
                store.add_facts(
                    "t1",
                    "2026-12-20T09:00:00Z",
                    [
                        {
                            "kind": "user_fact",
                            "subject": "用户",
                            "predicate": "职业",
                            "object": "插画师",
                            "statement": "用户是一名插画师",
                            "confidence": 0.9,
                        }
                    ],
                )
                fid = store.list_facts(include_retracted=False)[0]["id"]
                save_vector(store, "fact", int(fid), "bge-m3", [1.0, 0.0, 0.0], "2026-12-20T09:00:00Z")
                store.conn.commit()

                cfg = dataclasses.replace(
                    load_config(),
                    memory_db=db_path,
                    memory_inject=True,
                    memory_scope_by_character=False,
                    memory_scope_strict=False,
                    embedding_enabled=True,
                    embedding_model="bge-m3",
                    intent_enabled=False,
                    tool_routing_enabled=False,
                    time_inject=False,
                    director_anticliche_enabled=False,
                    cache_stabilize_prefix=False,
                    context_max_history_chars=0,
                )

                # 1) vector_scores_for 超时/报错时静默降级返回空 dict，同时填充显式可观测状态
                status: dict = {}
                with mock.patch("st_director.embedding.embed_texts", side_effect=TimeoutError("embed timed out")):
                    scores = vector_scores_for(store, "我做什么工作", cfg, status=status)
                self.assertEqual(scores, {})
                self.assertEqual(status.get("state"), "fallback")
                self.assertTrue(status.get("fallback"))
                self.assertIn("TimeoutError", status.get("reason") or "")

            # 2) before_request 把 embedding_fallback 记入 notes，并由 recent_diagnostics 透出且标 warn
            with mock.patch("st_director.embedding.embed_texts", side_effect=TimeoutError("embed timed out")):
                res = director.before_request(
                    body={"messages": [{"role": "system", "content": "角色卡"}, {"role": "user", "content": "我做什么工作"}]},
                    turn_id="t-emb-fb",
                    config=cfg,
                )
            mem_note = next(n["memory"] for n in res["notes"] if isinstance(n, dict) and "memory" in n)
            self.assertTrue(mem_note.get("embedding_fallback"))
            self.assertIn("TimeoutError", mem_note.get("embedding_fallback_reason") or "")

            rec = {
                "turn_id": "t-emb-fb",
                "ts_start": "2026-12-27T12:00:00.000Z",
                "duration_ms": 3200,
                "request": {"model": "qwen3:4b"},
                "director": {"notes": res["notes"]},
                "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "你是插画师呀"},
                "signals": {},
                "error": None,
            }
            (Path(tmp) / "trajectory-2026-12-27.jsonl").write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            diag = recent_diagnostics(tmp, limit=1)
            self.assertEqual(len(diag), 1)
            self.assertEqual(diag[0]["status"], "warn")
            self.assertTrue(diag[0]["embedding_fallback"])
            self.assertIn("TimeoutError", diag[0]["embedding_fallback_reason"] or "")
            self.assertTrue(diag[0]["memory"]["embedding_fallback"])

    def test_vector_scores_for_no_vectors_does_not_flag_fallback(self):
        from st_director.memory.retrieve import vector_scores_for

        with MemoryStore(":memory:") as store:
            cfg = dataclasses.replace(load_config(), embedding_enabled=True, embedding_model="bge-m3")
            status: dict = {}
            scores = vector_scores_for(store, "你好", cfg, status=status)
            self.assertEqual(scores, {})
            self.assertEqual(status.get("state"), "no_vectors")
            self.assertFalse(status.get("fallback", False))


if __name__ == "__main__":
    unittest.main()
