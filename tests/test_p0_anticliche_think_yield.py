"""P0 优化单元测试：A-B-A 隔轮抗套路与复读后审、按模型思考控制与 Ollama 防护、前后台错峰让路。"""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import director, review, server, upstream
from st_director.config import load_config
from st_director.memory.runner import LogCursor, run_extract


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
