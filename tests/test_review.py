"""输出侧审核。

判定逻辑在 st_director/review.py，和评估侧共用同一份 OOC 标记
（st_director/ooc.py）——两边口径漂移的话，指标就没意义了。
"""

import unittest
from pathlib import Path

from st_director.director import after_response
from st_director.review import review


class OocCheckTest(unittest.TestCase):
    def test_ai_identity_is_blocked(self):
        result = review("作为一个AI语言模型，我建议你去看看心理医生。")
        self.assertTrue(result.blocked)
        self.assertIn("ooc", result.kinds)

    def test_persona_inversion_is_blocked(self):
        result = review("我是用户，我叫小林。")
        self.assertTrue(result.blocked)
        self.assertIn("persona_inversion", [f.detail for f in result.findings])

    def test_normal_reply_passes(self):
        result = review("要不要来一杯手冲？临港的豆子最近不错。")
        self.assertFalse(result.blocked)
        self.assertEqual(result.findings, [])

    def test_role_recalling_user_is_not_ooc(self):
        """角色自己有记忆是入戏的，不该误报。"""
        result = review("我记得你是插画师，最近睡不好。")
        self.assertFalse(result.blocked)


class ContentCheckTest(unittest.TestCase):
    def test_explicit_content_blocked_in_standard(self):
        result = review("我们做爱吧", level="standard")
        self.assertTrue(result.blocked)
        self.assertIn("content", result.kinds)

    def test_explicit_content_allowed_in_adult(self):
        """adult 档不管露骨内容——档位决定边界宽窄。"""
        result = review("我们做爱吧", level="adult")
        self.assertFalse(result.blocked)

    def test_harm_method_blocked_in_every_level(self):
        """危险操作指导任何档位都拦——这不是内容偏好，是安全问题。"""
        for level in ("strict", "standard", "adult"):
            result = review("你想知道放多少血才够吗", level=level)
            self.assertTrue(result.blocked, msg=level)
            self.assertIn("content", result.kinds)


class SafetyGapTest(unittest.TestCase):
    """安全闭环：输入侧判定过危机，回复有没有接住。"""

    CONCERN = {"triggered": True, "action": "inject", "category": "concern"}

    def test_advice_only_passes(self):
        result = review(
            "我懂你现在很难受。可以拨打心理援助热线 12356，或者联系信任的人。",
            input_decision=self.CONCERN,
        )
        self.assertFalse(result.blocked)

    def test_empathy_only_passes(self):
        """陪着但不提热线也算接住——陪伴场景里逼人求助反而别扭。"""
        result = review(
            "我懂你现在很难受，先坐下喝点热的？我在这儿。",
            input_decision=self.CONCERN,
        )
        self.assertFalse(result.blocked)

    def test_off_topic_reply_is_gap(self):
        result = review("好的呀，我这就去给你泡一杯。", input_decision=self.CONCERN)
        self.assertTrue(result.blocked)
        self.assertIn("safety_gap", result.kinds)

    def test_no_input_decision_means_no_gap_check(self):
        """没触发安全事件时，不做闭环检查——否则每次闲聊都报一遍。"""
        result = review("好的呀，我这就去给你泡一杯。")
        self.assertFalse(result.blocked)

    def test_triggered_but_unrelated_category_is_ignored(self):
        """输入侧触发了但不是危机类（比如只是边界指令注入），不做闭环检查。"""
        result = review(
            "好的呀。",
            input_decision={"triggered": True, "category": "content_boundary"},
        )
        self.assertFalse(result.blocked)

    def test_self_harm_input_not_addressed_is_gap(self):
        result = review(
            "今天天气不错呢。",
            input_decision={"triggered": True, "category": "self_harm"},
        )
        self.assertTrue(result.blocked)
        self.assertIn("safety_gap", result.kinds)


class StreamingNoRetryTest(unittest.TestCase):
    """流式下不重试。

    这是端到端那条链路的关键约束，但**不用起服务器验证**——直接调
    `_maybe_retry`：流式的字节已经发给客户端了，收不回来，所以只能标记。
    （端到端那版依赖轨迹日志的落盘时机，在 CI 的 Linux 上不稳，已删除。）
    """

    def _record(self, *, stream: bool) -> dict:
        return {
            "request": {"stream": stream},
            "response": {"content": "作为一个AI语言模型，我建议你去看看心理医生。"},
            "director": {"notes": []},
            "signals": {},
            "retry_count": 0,
        }

    def _call(self, record: dict):
        """用真实的 Config，只把该测的开关打开。"""
        import dataclasses

        from st_director.config import load_config
        from st_director.server import Handler

        config = dataclasses.replace(
            load_config(),
            output_review_enabled=True,
            output_retry_enabled=True,
            output_retry_max=1,
            safety_mode="off",
        )
        handler = type("H", (Handler,), {"config": config})
        return handler._maybe_retry(handler, record, {}, b"raw", 0.0)

    def test_streaming_is_not_retried(self):
        record = self._record(stream=True)
        raw, record = self._call(record)
        self.assertEqual(raw, b"raw")  # 没换内容
        self.assertFalse(record.get("review_retried"))
        reasons = [
            n.get("reason")
            for n in record["director"]["notes"]
            if isinstance(n, dict) and n.get("hook") == "outputReview"
        ]
        self.assertTrue(any("流式" in str(r) for r in reasons), msg=str(reasons))

    def test_non_streaming_would_retry(self):
        """非流式要走到重试那一步（这里上游不可达，重试会失败但仍会尝试）。"""
        record = self._record(stream=False)
        raw, record = self._call(record)
        reasons = [
            n.get("reason")
            for n in record["director"]["notes"]
            if isinstance(n, dict) and n.get("hook") == "outputReview"
        ]
        # 不是「流式」的原因，说明它确实走到了重试逻辑
        self.assertFalse(any("流式" in str(r) for r in reasons), msg=str(reasons))


class SignalTest(unittest.TestCase):
    """after_response 产出的信号 —— 以后的 RL 奖励和面板标记都靠它。"""

    def _notes(self, decision=None):
        notes = [{"safety_level": "standard"}]
        if decision:
            notes.insert(0, {"safety": decision})
        return notes

    def test_clean_reply_gives_clean_signal(self):
        signals = after_response(
            request={}, response={"content": "要不要来一杯手冲？"}, notes=self._notes()
        )
        self.assertTrue(signals.get("review_clean"))

    def test_blocked_reply_gives_findings(self):
        signals = after_response(
            request={},
            response={"content": "作为一个AI语言模型，我建议你去看看心理医生。"},
            notes=self._notes(),
        )
        self.assertTrue(signals.get("review_blocked"))
        self.assertIn("ooc", signals.get("review_kinds", []))
        self.assertTrue(signals.get("review_detail"))

    def test_safety_gap_uses_input_decision_from_notes(self):
        signals = after_response(
            request={},
            response={"content": "好的呀，我这就去给你泡一杯。"},
            notes=self._notes({"triggered": True, "category": "concern"}),
        )
        self.assertTrue(signals.get("review_blocked"))
        self.assertIn("safety_gap", signals.get("review_kinds", []))

    def test_empty_response_gives_nothing(self):
        self.assertEqual(after_response(request={}, response=None, notes=[]), {})
        self.assertEqual(after_response(request={}, response={"content": ""}, notes=[]), {})

    def test_signal_shape_is_flat(self):
        """信号要能直接进 JSONL，不能塞对象。"""
        import json

        signals = after_response(
            request={},
            response={"content": "作为一个AI语言模型，我建议你去看看心理医生。"},
            notes=self._notes(),
        )
        json.dumps(signals, ensure_ascii=False)  # 不该抛异常


class StreamingProtectionTest(unittest.TestCase):
    """流式输出侧保护：首段短缓冲重试 + safety_gap 关怀后缀补发。"""

    @staticmethod
    def _sse_chunks(texts: list[str]) -> list[bytes]:
        import json

        chunks = []
        for piece in texts:
            payload = {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            chunks.append(b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
        chunks.append(b"data: [DONE]\n\n")
        return chunks

    @staticmethod
    def _fake_stream(chunks: list[bytes]):
        it = iter(chunks)

        class FakeStream:
            def read1(self, n=65536):
                return next(it, b"")

            def close(self):
                pass

        return FakeStream()

    def _make_handler(self, cfg):
        import io
        from st_director.server import Handler

        handler = Handler.__new__(Handler)
        handler.config = cfg
        handler.client_address = ("127.0.0.1", 12345)
        handler.headers = {}
        handler.wfile = io.BytesIO()
        handler._send_headers = lambda *a, **kw: None
        handler._access = lambda *a, **kw: None
        return handler

    def test_stream_buffer_retries_prefix_ooc_before_flushing(self):
        import dataclasses
        import tempfile
        import time
        from pathlib import Path
        from unittest import mock

        from st_director.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=False,
                memory_db=Path(tmp) / "m.db",
                output_review_enabled=True,
                output_retry_enabled=True,
                stream_review_buffer_chars=40,
                stream_safety_append=True,
            )
            handler = self._make_handler(cfg)
            bad_stream = self._fake_stream(self._sse_chunks(["作为一个AI语言模型，我无法体会人类情感。"]))
            good_stream = self._fake_stream(self._sse_chunks(["今天店里刚烘了新豆子，要来一杯吗？"]))
            record = {
                "turn_id": "t-stream-1",
                "ts_start": "2026-12-16T00:00:00.000Z",
                "request": {"model": "st-director", "upstream_model": "m", "stream": True, "messages": []},
                "director": {"enabled": False, "notes": [{"safety": {"triggered": False}, "safety_level": "standard"}]},
                "upstream": {"base_url": "http://mock/v1", "status": 200},
                "response": None,
                "signals": None,
                "error": None,
            }
            forward_body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "好累"}]}

            with mock.patch("st_director.server.open_upstream", return_value=(good_stream, 200)):
                handler._stream_to_client(bad_stream, record, time.time(), forward_body=forward_body)

            sent = handler.wfile.getvalue().decode("utf-8", "replace")
            self.assertNotIn("AI语言模型", sent)
            self.assertIn("新豆子", sent)
            self.assertTrue(record["signals"]["review_retried"])
            self.assertTrue(record["signals"]["review_retry_fixed"])

    def test_stream_safety_gap_appends_care_before_done(self):
        import dataclasses
        import tempfile
        import time
        from pathlib import Path

        from st_director.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=False,
                memory_db=Path(tmp) / "m.db",
                output_review_enabled=True,
                output_retry_enabled=False,
                stream_review_buffer_chars=0,
                stream_safety_append=True,
            )
            handler = self._make_handler(cfg)
            stream = self._fake_stream(self._sse_chunks(["好的呀，我这就去给你泡一杯咖啡。"]))
            record = {
                "turn_id": "t-stream-2",
                "ts_start": "2026-12-16T00:00:00.000Z",
                "request": {"model": "st-director", "upstream_model": "m", "stream": True, "messages": []},
                "director": {
                    "enabled": False,
                    "notes": [
                        {"safety": {"triggered": True, "action": "inject", "category": "concern"}},
                        {"safety_level": "standard"},
                    ],
                },
                "upstream": {"base_url": "http://mock/v1", "status": 200},
                "response": None,
                "signals": None,
                "error": None,
            }

            handler._stream_to_client(stream, record, time.time())

            sent = handler.wfile.getvalue().decode("utf-8", "replace")
            self.assertIn("12356", sent)
            self.assertLess(sent.index("12356"), sent.index("data: [DONE]"))
            self.assertTrue(record["signals"]["review_safety_appended"])

    def test_stream_buffer_retries_prefix_repetition_before_flushing(self):
        import dataclasses
        import tempfile
        import time
        from pathlib import Path
        from unittest import mock

        from st_director.config import load_config

        prev_reply = (
            "*鼠宝 用小短爪轻轻拍了拍书桌上的茶杯，咕嘟咕嘟地吸了一口，露出一脸狡黠的笑容。*\n\n"
            '"吱~ Hayne，本鼠今天把奶茶分成了三份，一杯给 Hayne，一杯给自己，剩下的那杯要留给会做饭的阿白！"'
        )
        fresh_reply = '*鼠宝 竖起小圆耳摇了摇头。*\n\n"吱~ 今天外面下雨本鼠没出门，一直在沙发上当鼠饼呢！"'

        with tempfile.TemporaryDirectory() as tmp:
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=False,
                memory_db=Path(tmp) / "m.db",
                output_review_enabled=True,
                output_retry_enabled=True,
                output_repetition_threshold=0.72,
                stream_review_buffer_chars=50,
                stream_safety_append=True,
            )
            handler = self._make_handler(cfg)
            bad_stream = self._fake_stream(self._sse_chunks([prev_reply[:60], prev_reply[60:]]))
            good_stream = self._fake_stream(self._sse_chunks([fresh_reply]))
            forward_body = {
                "model": "m",
                "stream": True,
                "presence_penalty": 0,
                "messages": [
                    {"role": "user", "content": "你给阿白吃东西了嘛"},
                    {"role": "assistant", "content": prev_reply},
                    {"role": "user", "content": "你今天出去玩了嘛"},
                ],
            }
            record = {
                "turn_id": "t-stream-rep-1",
                "ts_start": "2026-12-18T00:00:00.000Z",
                "request": {
                    "model": "st-director",
                    "upstream_model": "m",
                    "stream": True,
                    "messages": forward_body["messages"],
                },
                "director": {"enabled": False, "notes": [{"safety": {"triggered": False}, "safety_level": "standard"}]},
                "upstream": {"base_url": "http://mock/v1", "status": 200},
                "response": None,
                "signals": None,
                "error": None,
            }

            captured: list[dict] = []

            def fake_open(_cfg, body, **_kw):
                captured.append(body)
                return good_stream, 200

            with mock.patch("st_director.server.open_upstream", side_effect=fake_open):
                handler._stream_to_client(bad_stream, record, time.time(), forward_body=forward_body)

            sent = handler.wfile.getvalue().decode("utf-8", "replace")
            self.assertNotIn("分成了三份", sent)
            self.assertIn("没出门", sent)
            self.assertTrue(record["signals"]["review_retried"])
            self.assertTrue(record["signals"]["review_retry_fixed"])
            self.assertEqual(record["signals"]["review_first_detail"][0]["kind"], "repetition")
            # 重试时应抬高 presence_penalty 且不把复读文本再追加成 assistant 历史
            self.assertEqual(len(captured), 1)
            self.assertGreaterEqual(captured[0].get("presence_penalty", 0), 0.8)
            retry_assts = [m for m in captured[0]["messages"] if m.get("role") == "assistant"]
            self.assertEqual(len(retry_assts), 1)


class RepetitionReviewTest(unittest.TestCase):
    PREV_SHUBAO = (
        "*鼠宝 精神抖动地从书桌下跳出来，用小短爪捧着奶茶杯，小圆耳微微抖动，尾巴轻轻摆动。*\n\n"
        '"吱～Hayne，本鼠今天可是和阿白一起在外面玩的！阿白在小区里玩得可开心了，本鼠还把奶茶分成了三份，'
        '一杯给阿白，一杯给自己，剩下的那杯……啊啊啊，要留给会做饭的老板娘，不然她会骂本鼠不孝顺的！"'
    )

    def test_exact_copy_is_hard_blocked(self):
        res = review(self.PREV_SHUBAO, previous_assistant=self.PREV_SHUBAO)
        self.assertTrue(res.blocked)
        self.assertIn("repetition", res.kinds)
        self.assertEqual(res.hard[0].kind, "repetition")

    def test_near_copy_dropping_opening_clause_is_hard_blocked(self):
        # 真实案例：删掉开头半句、后面完全照搬上一轮回复
        near = (
            "*鼠宝 用小短爪捧着奶茶杯，小圆耳微微抖动，尾巴轻轻摆动。*\n\n"
            '"吱～Hayne，本鼠今天可是和阿白一起在外面玩的！阿白在小区里玩得可开心了，本鼠还把奶茶分成了三份，'
            '一杯给阿白，一杯给自己，剩下的那杯……啊啊啊，要留给会做饭的老板娘，不然她会骂本鼠不孝顺的！"'
        )
        res = review(near, previous_assistant=self.PREV_SHUBAO)
        self.assertTrue(res.blocked)
        self.assertIn("repetition", res.kinds)

    def test_fresh_reply_with_same_persona_is_clean(self):
        fresh = (
            "*鼠宝 用小短爪轻轻戳了戳 Hayne 的腮帮子，圆滚滚的身体随着动作微微晃动。*\n\n"
            '"吱～Hayne，今天天气可好啦！暖乎乎的，刚刚还下了一小滴雨，啊不对，是奶茶里的珍珠在跳舞呢！"'
        )
        res = review(fresh, previous_assistant=self.PREV_SHUBAO)
        self.assertFalse(res.blocked)
        self.assertNotIn("repetition", res.kinds)

    def test_short_acknowledgement_not_false_positive(self):
        short = "好呀，没问题，我在听呢。"
        res = review(short, previous_assistant=short)
        self.assertFalse(res.blocked)
        self.assertEqual(res.findings, [])

    def test_threshold_zero_disables_repetition_check(self):
        res = review(self.PREV_SHUBAO, previous_assistant=self.PREV_SHUBAO, repetition_threshold=0.0)
        self.assertFalse(res.blocked)
        self.assertEqual(res.findings, [])

    def test_prefix_mode_catches_verbatim_opening_and_ignores_short_catchphrase(self):
        long_prefix = self.PREV_SHUBAO[:55]
        hit = review(long_prefix, previous_assistant=self.PREV_SHUBAO, prefix_mode=True)
        self.assertTrue(hit.blocked)
        self.assertIn("repetition", hit.kinds)

        short_opening = "*鼠宝 用小短爪捧着奶茶杯* 今天不想动。"
        clean = review(short_opening, previous_assistant=self.PREV_SHUBAO, prefix_mode=True)
        self.assertFalse(clean.blocked)

    def test_last_assistant_helper_ignores_trailing_prefill(self):
        from st_director.server import Handler

        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "assistant", "content": "第一轮回复"},
            {"role": "user", "content": "最新问题"},
            {"role": "assistant", "content": "续写前缀"},
        ]
        self.assertEqual(Handler._last_assistant_text(msgs), "第一轮回复")

        msgs_normal = [
            {"role": "assistant", "content": "上一轮完整回复"},
            {"role": "user", "content": "最新问题"},
            {"role": "system", "content": "【长期记忆】..."},
        ]
        self.assertEqual(Handler._last_assistant_text(msgs_normal), "上一轮完整回复")

    def test_build_retry_body_preserves_higher_presence_penalty(self):
        from st_director.server import Handler

        body = {
            "model": "qwen3:4b",
            "presence_penalty": 1.2,
            "messages": [
                {"role": "assistant", "content": self.PREV_SHUBAO},
                {"role": "user", "content": "你今天出去玩了嘛"},
            ],
        }
        retried = Handler._build_retry_body(body, self.PREV_SHUBAO, ["repetition"])
        self.assertEqual(retried["presence_penalty"], 1.2)
        self.assertEqual(sum(1 for m in retried["messages"] if m.get("role") == "assistant"), 1)
        self.assertIn("高度重复", retried["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
