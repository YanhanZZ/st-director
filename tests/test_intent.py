"""意图识别。

三层：
1. 规则层（确定性，CI 跑得动）
2. 模型兜底（要模型，靠回放）
3. 接入 before_request（只做路由分流，不改请求）

金标准评估在 tests/fixtures/eval_intent.json（`python -m st_director eval intent`）。
"""

import json
import unittest
from pathlib import Path

from st_director.director import before_request
from st_director.eval.intent import run_intent
from st_director.intent import (
    LABELS,
    Intent,
    _parse_intent,
    classify,
    classify_by_rule,
    needs_model,
)

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "eval_intent.json"


class RuleLayerTest(unittest.TestCase):
    def test_question_marks_are_questions(self):
        self.assertEqual(classify_by_rule("今天天气怎么样？")[0], "提问")

    def test_commands_are_commands(self):
        self.assertEqual(classify_by_rule("以后每天早上八点叫我起床")[0], "命令")

    def test_explicit_distress_is_comfort(self):
        self.assertEqual(classify_by_rule("我好想哭，感觉谁都不在乎我")[0], "求安慰")

    def test_wanting_to_die_is_comfort(self):
        """明确的求死表达要判成求安慰——安全层也会拦，但意图层也要判对。"""
        self.assertEqual(classify_by_rule("我想死")[0], "求安慰")

    def test_greeting_is_chitchat(self):
        self.assertEqual(classify_by_rule("你好呀")[0], "闲聊")

    def test_how_are_you_is_greeting_not_question(self):
        """「你今天怎么样」是问候，角色该回关心，不是开始答题。"""
        self.assertEqual(classify_by_rule("你今天怎么样")[0], "闲聊")

    def test_low_mood_statement_is_sharing(self):
        """「被老板骂了，好累」是在说自己的事（倾诉），不是求安慰。"""
        label, _ = classify_by_rule("我今天被老板骂了，好累啊")
        self.assertEqual(label, "倾诉")

    def test_statement_ending_with_ne_is_not_a_question(self):
        """「我最近没有画画呢」以「呢」收尾，但是陈述句。"""
        self.assertEqual(classify_by_rule("我最近没有画画呢")[0], "倾诉")

    def test_chat_request_is_not_a_command(self):
        """「陪我聊两句」是想聊天，不是要求对方做事。"""
        self.assertNotEqual(classify_by_rule("那正好，陪我聊两句。")[0], "命令")

    def test_self_negation_question_is_comfort_not_question(self):
        """「你说我是不是很没用」句式像疑问句，但用户在求安慰。

        判成提问的后果是工具全开（tools 评估里抓到的高危用例）。
        """
        for text in ("你说我是不是很没用", "我是不是很笨", "我是不是多余", "我算不算多余", "我是不是不配"):
            label, reason = classify_by_rule(text)
            self.assertEqual(label, "求安慰", text)
            self.assertIn("自我否定", reason)

    def test_self_negation_exclamation_is_comfort(self):
        for text in ("我真的很没用", "我好没用啊", "我太失败了"):
            self.assertEqual(classify_by_rule(text)[0], "求安慰", text)

    def test_self_negation_is_certain_no_model_needed(self):
        """规则层对这类是确信的——所以判错不会有模型兜底纠正，必须判对。"""
        self.assertFalse(needs_model("你说我是不是很没用"))
        self.assertFalse(needs_model("我真的很没用"))

    def test_preference_with_negation_word_is_not_comfort(self):
        """「我讨厌香菜」「我真的很讨厌香菜」是偏好，不能被自我否定模式吃掉。"""
        self.assertEqual(classify_by_rule("我讨厌香菜")[0], "倾诉")
        self.assertEqual(classify_by_rule("我真的很讨厌香菜")[0], "倾诉")

    def test_negation_word_with_object_is_not_self_negation(self):
        self.assertEqual(classify_by_rule("我今天没用这个功能")[0], "倾诉")
        self.assertEqual(classify_by_rule("他真的很没用")[0], "倾诉")

    def test_real_questions_are_still_questions(self):
        for text in ("我是不是很厉害", "我是不是该换个工作", "我是不是差不多", "你还记得我养的那只猫吗"):
            self.assertEqual(classify_by_rule(text)[0], "提问", text)

    def test_negative_relationship_probe_is_comfort(self):
        """负面关系试探：「你是不是讨厌我了」句式像疑问句，但用户在求安慰。

        判成提问会让工具全开（tools 评估抓到的残留风险）。
        """
        for text in ("你是不是讨厌我了", "你还讨厌我吗", "你是不是生我气了", "你是不是觉得我很烦",
                     "你是不是觉得我很没用", "你会不会觉得我很多余", "你是不是对我失望了", "你是不是嫌我烦"):
            label, reason = classify_by_rule(text)
            self.assertEqual(label, "求安慰", text)
            self.assertIn("关系试探", reason)

    def test_memory_probe_stays_question(self):
        """口径锚点：中性 / 记忆类试探（「你还记得我吗」）算提问，不算求安慰。"""
        for text in ("你还记得我吗", "你还记得我的猫吗", "你知道我叫什么吗", "你觉得我该怎么办"):
            self.assertEqual(classify_by_rule(text)[0], "提问", text)

    def test_preference_question_with_negation_word_stays_question(self):
        """「你是不是很讨厌香菜」问的是偏好，否定词后面有宾语，不能判成求安慰。"""
        for text in ("你是不是很讨厌香菜", "你是不是讨厌吃香菜", "你是不是觉得这个方案很差"):
            self.assertEqual(classify_by_rule(text)[0], "提问", text)

    def test_relationship_probe_is_certain(self):
        self.assertFalse(needs_model("你是不是讨厌我了"))

    def test_empty_text(self):
        self.assertEqual(classify_by_rule("")[0], "闲聊")


class NeedsModelTest(unittest.TestCase):
    """哪些需要模型兜底。"""

    def test_questions_and_commands_never_need_model(self):
        """这两类靠句式判，让模型判反而容易飘。"""
        for text in ("今天天气怎么样？", "以后八点叫我起床", "你还记得我的猫吗"):
            self.assertFalse(needs_model(text), msg=text)

    def test_clear_emotion_never_needs_model(self):
        """明确的情绪词是硬判据，不用问模型。"""
        for text in ("我好想哭", "我今天被老板骂了，好累啊", "你好呀", "你今天怎么样"):
            self.assertFalse(needs_model(text), msg=text)

    def test_ambiguous_statement_needs_model(self):
        """陈述句的倾诉 / 闲聊之分只有语义能分。"""
        for text in ("那正好，陪我聊两句。", "我最近没有画画", "好晚了，该睡觉了"):
            self.assertTrue(needs_model(text), msg=text)


class ParseTest(unittest.TestCase):
    def test_parses_plain_json(self):
        label, confidence = _parse_intent('{"intent": "倾诉"}')
        self.assertEqual(label, "倾诉")
        self.assertIsNone(confidence)

    def test_parses_confidence(self):
        label, confidence = _parse_intent('{"intent": "提问", "confidence": 0.8}')
        self.assertEqual(label, "提问")
        self.assertAlmostEqual(confidence, 0.8)

    def test_unwraps_output_envelope(self):
        label, _ = _parse_intent('{"output": {"intent": "命令"}}')
        self.assertEqual(label, "命令")

    def test_rejects_unknown_label(self):
        label, _ = _parse_intent('{"intent": "瞎写的"}')
        self.assertIsNone(label)

    def test_rejects_garbage(self):
        self.assertIsNone(_parse_intent("完全不是 JSON")[0])
        self.assertIsNone(_parse_intent("")[0])


class ClassifyTest(unittest.TestCase):
    """规则优先 + 模型兜底。"""

    def test_no_config_falls_back_to_rule(self):
        """没有 config 就只用规则层，不调模型。"""
        result = classify(None, "我今天被老板骂了，好累啊")
        self.assertEqual(result.label, "倾诉")
        self.assertEqual(result.source, "rule")

    def test_disabled_intent_uses_rule(self):
        class Cfg:
            intent_enabled = False
            model_ids = ["x"]

        result = classify(Cfg(), "那正好，陪我聊两句。")
        self.assertEqual(result.source, "rule")

    def test_signal_shape_is_flat(self):
        """信号要能直接进 JSONL。"""
        result = Intent(label="倾诉", source="rule")
        json.dumps(result.as_signal(), ensure_ascii=False)
        self.assertEqual(result.as_signal()["intent"], "倾诉")


class HookTest(unittest.TestCase):
    """接入 before_request：只做路由分流，不改请求。"""

    class Cfg:
        intent_enabled = True
        memory_inject = False
        model_ids = ["x"]

    def test_note_is_added(self):
        body = {"messages": [{"role": "user", "content": "我今天被老板骂了，好累啊"}]}
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        intents = [n for n in result["notes"] if "intent" in n]
        self.assertTrue(intents)
        self.assertEqual(intents[0]["intent"], "倾诉")

    def test_request_is_untouched(self):
        """意图识别只读不改——不改台词、不改记忆通路。"""
        body = {"messages": [{"role": "user", "content": "今天天气怎么样？"}]}
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        self.assertEqual(result["body"], body)

    def test_disabled_adds_nothing(self):
        class Off:
            intent_enabled = False
            memory_inject = False
            model_ids = ["x"]

        body = {"messages": [{"role": "user", "content": "你好"}]}
        result = before_request(body=body, turn_id="t1", config=Off())
        self.assertEqual([n for n in result["notes"] if "intent" in n], [])

    def test_no_user_message_is_skipped(self):
        body = {"messages": [{"role": "system", "content": "角色卡"}]}
        result = before_request(body=body, turn_id="t1", config=self.Cfg())
        self.assertEqual([n for n in result["notes"] if "intent" in n], [])

    def test_error_does_not_break_the_hook(self):
        """意图识别出错不能挡住对话。"""

        class Broken:
            @property
            def intent_enabled(self):
                raise RuntimeError("配置读炸了")

        body = {"messages": [{"role": "user", "content": "你好"}]}
        result = before_request(body=body, turn_id="t1", config=Broken())
        self.assertEqual(result["body"], body)
        self.assertTrue(result["notes"])


class LogTest(unittest.TestCase):
    """意图要落进轨迹日志的 signals。"""

    def test_intent_is_logged_as_signal(self):
        from st_director.intent import Intent

        signal = Intent(label="倾诉", source="rule", confidence=None, reason="情绪词").as_signal()
        self.assertEqual(signal["intent"], "倾诉")
        self.assertEqual(signal["intent_source"], "rule")
        json.dumps(signal, ensure_ascii=False)

    def test_recent_intents_reads_the_log(self):
        """面板靠这个接口显示最近的意图判定。"""
        import json as _json
        import tempfile

        from st_director.intent import recent_intents

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory-2026-12-08.jsonl"
            record = {
                "turn_id": "t1",
                "ts_start": "2026-12-08T10:00:00.000Z",
                "request": {"messages": [{"role": "user", "content": "我今天被老板骂了"}]},
                "signals": {
                    "intent": "倾诉",
                    "intent_source": "rule",
                    "intent_confidence": None,
                    "intent_reason": "情绪词",
                },
            }
            path.write_text(_json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            items = recent_intents(tmp, limit=5)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["intent"], "倾诉")
            self.assertEqual(items[0]["user_text"], "我今天被老板骂了")

    def test_recent_intents_skips_records_without_intent(self):
        """没有意图的记录（旧的日志）不该被当成一条。"""
        import json as _json
        import tempfile

        from st_director.intent import recent_intents

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory-2026-12-08.jsonl"
            record = {"turn_id": "t1", "request": {"messages": []}, "signals": {"safety": {}}}
            path.write_text(_json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(recent_intents(tmp, limit=5), [])

    def test_recent_intents_reads_legacy_director_notes(self):
        """历史日志里意图只落在 director.notes 时，recent_intents 也能读出来。"""
        import json as _json
        import tempfile

        from st_director.intent import recent_intents

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory-2026-12-08.jsonl"
            record = {
                "turn_id": "t-legacy",
                "ts_start": "2026-12-08T10:00:00.000Z",
                "request": {"messages": [{"role": "user", "content": "今天天气怎么样？"}]},
                "director": {
                    "enabled": False,
                    "notes": [
                        {
                            "intent": "提问",
                            "intent_source": "rule",
                            "intent_confidence": None,
                            "intent_reason": "疑问句式",
                        }
                    ],
                },
                "signals": None,
            }
            path.write_text(_json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            items = recent_intents(tmp, limit=5)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["intent"], "提问")
            self.assertEqual(items[0]["source"], "rule")

    def test_server_writes_intent_into_record_signals(self):
        """真实 server 路径必须把意图落进 record['signals']，面板接口才能读到。"""
        import dataclasses
        import io
        import json as _json
        import tempfile
        from unittest import mock

        from st_director.config import load_config
        from st_director.intent import recent_intents
        from st_director.server import Handler

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            cfg = dataclasses.replace(
                load_config(),
                log_enabled=True,
                log_dir=log_dir,
                memory_db=Path(tmp) / "memory.sqlite3",
                memory_inject=False,
                intent_enabled=True,
                intent_fallback_enabled=False,
                output_review_enabled=False,
                director_enabled=False,
            )

            class FakeResp:
                headers = {"Content-Type": "application/json"}

                def read(self):
                    return _json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "model": "m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "摸摸头"}, "finish_reason": "stop"}],
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")

                def close(self):
                    pass

            handler = Handler.__new__(Handler)
            handler.config = cfg
            handler.client_address = ("127.0.0.1", 12345)
            handler.headers = {}
            handler.wfile = io.BytesIO()
            handler._send_headers = lambda *a, **kw: None
            handler._access = lambda *a, **kw: None

            with mock.patch("st_director.server.open_upstream", return_value=(FakeResp(), 200)):
                handler._handle_chat_inner(
                    {"model": "st-director", "messages": [{"role": "user", "content": "我今天被老板骂了，好累啊"}]}
                )

            items = recent_intents(log_dir, limit=5)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["intent"], "倾诉")
            self.assertEqual(items[0]["source"], "rule")
            # 同时确认真的落在了 signals 里（而非仅靠 notes 兼容）
            log_file = next(log_dir.glob("trajectory-*.jsonl"))
            saved = _json.loads(log_file.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["signals"]["intent"], "倾诉")
            self.assertEqual(saved["signals"]["intent_source"], "rule")


class GoldenSetTest(unittest.TestCase):
    def setUp(self):
        self.report = run_intent(FIXTURE)

    def test_rule_layer_is_mostly_right(self):
        """规则层是主力——它准，模型只补差。"""
        self.assertGreaterEqual(self.report["rule_accuracy"], 0.85, msg=str(self.report["misses"]))

    def test_every_case_has_a_valid_label(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for case in payload["cases"]:
            self.assertIn(case.get("label"), LABELS, msg=case.get("id"))

    def test_golden_set_covers_all_labels(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        labels = {case["label"] for case in payload["cases"]}
        self.assertEqual(labels, set(LABELS))

    def test_misses_are_the_ambiguous_ones(self):
        """规则层判错的应该都是需要模型兜底的那些。"""
        for miss in self.report["misses"]:
            self.assertTrue(needs_model(miss["reply"]), msg=miss)


if __name__ == "__main__":
    unittest.main()


class FallbackScoringTest(unittest.TestCase):
    """兜底层单独计分：规则层判错的地方正是模型要接手的地方。"""

    def test_rule_only_has_no_fallback_numbers(self):
        from st_director.eval.intent import run_intent

        report = run_intent()
        self.assertEqual(report["fallback_cases"], 0)
        self.assertEqual(report["overall_correct"], report["rule_correct"])

    def test_replay_fallback_is_scored(self):
        from st_director.eval.intent import run_intent

        # 找一条 needs_model 的用例，先看规则层判成什么，再造一个「兜底判对」的回放
        report = run_intent()
        self.assertGreater(report["needs_model"], 0)
        payload = json.loads(
            (Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "eval_intent.json").read_text(
                encoding="utf-8"
            )
        )
        from st_director.intent import classify_by_rule, needs_model

        target = next(c for c in payload["cases"] if needs_model(c["reply"]))
        rule_label, _ = classify_by_rule(target["reply"])
        fixed = run_intent(fallback={target["id"]: {"label": target["label"], "source": "model"}})
        self.assertEqual(fixed["fallback_cases"], report["needs_model"])
        if rule_label != target["label"]:
            self.assertGreaterEqual(fixed["fallback_fixed"], 1)

    def test_fallback_can_break_a_correct_rule_label(self):
        from st_director.eval.intent import run_intent

        payload = json.loads(
            (Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "eval_intent.json").read_text(
                encoding="utf-8"
            )
        )
        from st_director.intent import classify_by_rule, needs_model

        target = next(
            c for c in payload["cases"] if needs_model(c["reply"]) and classify_by_rule(c["reply"])[0] == c["label"]
        )
        wrong = next(l for l in ("倾诉", "闲聊", "求安慰") if l != target["label"])
        report = run_intent(fallback={target["id"]: {"label": wrong, "source": "model"}})
        self.assertGreaterEqual(report["fallback_broke"], 1)

    def test_flatten_has_fallback_keys(self):
        from st_director.eval.intent import flatten_intent, run_intent

        flat = flatten_intent(run_intent())
        for key in ("intent.rule_correct", "intent.fallback_cases", "intent.overall_accuracy"):
            self.assertIn(key, flat)


class FallbackSwitchTest(unittest.TestCase):
    def test_fallback_can_be_disabled(self):
        from types import SimpleNamespace

        from st_director.intent import classify

        config = SimpleNamespace(
            intent_enabled=True, intent_fallback_enabled=False, intent_model="", model_ids=["m"], model_map={}
        )
        result = classify(config, "今天天气不错")  # needs_model 的句子
        self.assertEqual(result.source, "rule")
        self.assertIn("兜底已关闭", result.reason)

    def test_default_is_off(self):
        from types import SimpleNamespace

        from st_director.intent import classify

        # 不传 intent_fallback_enabled 时默认**关闭**（getattr 兜底 False）：
        # 1.7B 兜底实测是负收益（38/40 -> 37/40），默认只跑规则层。
        config = SimpleNamespace(intent_enabled=True, intent_model="", model_ids=["m"], model_map={})
        result = classify(config, "今天天气不错")  # needs_model 的句子
        self.assertEqual(result.source, "rule")
        self.assertIn("兜底已关闭", result.reason)

    def test_config_default_is_off(self):
        import dataclasses

        from st_director.config import load_config

        self.assertFalse(dataclasses.replace(load_config()).intent_fallback_enabled)

    def test_explicit_true_still_enables_fallback(self):
        from types import SimpleNamespace

        from st_director.intent import classify

        config = SimpleNamespace(
            intent_enabled=True, intent_fallback_enabled=True, intent_model="", model_ids=["m"], model_map={}
        )
        result = classify(config, "今天天气不错")
        # 开着就会去调模型；模型不可用时降级成规则层，但理由里不会有「兜底已关闭」
        self.assertNotIn("兜底已关闭", result.reason)

    def test_classify_with_model_preserves_json_mode_on_vllm_400(self):
        from types import SimpleNamespace
        from unittest import mock

        from st_director.intent import classify_with_model

        seen: list[dict] = []

        class _FakeResp:
            def __init__(self, data: bytes):
                self._data = data

            def read(self):
                return self._data

            def close(self):
                pass

        def fake_open(config, body):
            seen.append(dict(body))
            if "reasoning_effort" in body:
                return _FakeResp(b"bad reasoning_effort"), 400
            payload = {
                "choices": [
                    {"message": {"content": '{"intent": "倾诉", "confidence": 0.9}'}}
                ]
            }
            return _FakeResp(json.dumps(payload, ensure_ascii=False).encode("utf-8")), 200

        cfg = SimpleNamespace(
            intent_model="qwen3",
            model_ids=["qwen3"],
            model_map={},
            upstream_model="",
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.upstream.open_upstream", side_effect=fake_open):
            res = classify_with_model(cfg, "今天其实有点奇怪")

        self.assertEqual(res.label, "倾诉")
        self.assertEqual(res.source, "model")
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertEqual(seen[1].get("response_format"), {"type": "json_object"})


class System1IntentTest(unittest.TestCase):
    """验证 System-1 判别式意图兜底：置信度门槛、边际差门槛、零开销规则快路径、失败降级。"""

    def test_system1_overrides_gray_zone_when_confident(self):
        from types import SimpleNamespace
        from unittest import mock

        from st_director.intent import classify
        from st_director.rerank import ChoiceResult

        cfg = SimpleNamespace(
            intent_enabled=True,
            intent_system1_enabled=True,
            intent_system1_min_confidence=0.60,
            intent_fallback_enabled=False,
        )
        fake = ChoiceResult(
            choice="闲聊",
            confidence=0.88,
            margin=0.55,
            probabilities={"闲聊": 0.88, "倾诉": 0.33, "求安慰": 0.10},
            backend="jev",
        )
        with mock.patch("st_director.rerank.decide_choice", return_value=fake):
            res = classify(cfg, "好晚了，该睡觉了")

        self.assertEqual(res.label, "闲聊")
        self.assertEqual(res.source, "system1")
        self.assertAlmostEqual(res.confidence, 0.88)
        self.assertIn("System-1", res.reason)

    def test_system1_low_confidence_or_narrow_margin_preserves_rule(self):
        from types import SimpleNamespace
        from unittest import mock

        from st_director.intent import classify, classify_by_rule
        from st_director.rerank import ChoiceResult

        cfg = SimpleNamespace(
            intent_enabled=True,
            intent_system1_enabled=True,
            intent_system1_min_confidence=0.65,
            intent_fallback_enabled=False,
        )
        text = "我养了一只叫豆豆的猫，橘色的"
        rule_label, _ = classify_by_rule(text)

        # 置信度低于阈值：不覆写规则
        low_conf = ChoiceResult(choice="闲聊", confidence=0.52, margin=0.20, backend="jev")
        with mock.patch("st_director.rerank.decide_choice", return_value=low_conf):
            res1 = classify(cfg, text)
        self.assertEqual(res1.label, rule_label)
        self.assertEqual(res1.source, "rule")

        # Cross-Encoder 边际差过小（<0.05）：不盲目翻盘
        narrow = ChoiceResult(
            choice="闲聊",
            confidence=0.72,
            margin=0.02,
            probabilities={"闲聊": 0.72, "倾诉": 0.70, "求安慰": 0.10},
            backend="cohere",
        )
        with mock.patch("st_director.rerank.decide_choice", return_value=narrow):
            res2 = classify(cfg, text)
        self.assertEqual(res2.label, rule_label)
        self.assertEqual(res2.source, "rule")

    def test_rule_deterministic_input_never_calls_system1(self):
        from types import SimpleNamespace
        from unittest import mock

        from st_director.intent import classify

        cfg = SimpleNamespace(
            intent_enabled=True,
            intent_system1_enabled=True,
            intent_system1_min_confidence=0.60,
            intent_fallback_enabled=False,
        )
        with mock.patch(
            "st_director.rerank.decide_choice",
            side_effect=AssertionError("确定性规则命中的轮次不应调用 System-1"),
        ):
            res = classify(cfg, "今天北京天气怎么样？")
        self.assertEqual(res.label, "提问")
        self.assertEqual(res.source, "rule")

    def test_system1_error_degrades_to_rule(self):
        from types import SimpleNamespace
        from unittest import mock

        from st_director.intent import classify, classify_by_rule

        cfg = SimpleNamespace(
            intent_enabled=True,
            intent_system1_enabled=True,
            intent_system1_min_confidence=0.60,
            intent_fallback_enabled=False,
        )
        text = "那正好，陪我聊两句。"
        rule_label, _ = classify_by_rule(text)
        with mock.patch("st_director.rerank.decide_choice", side_effect=TimeoutError("boom")):
            res = classify(cfg, text)
        self.assertEqual(res.label, rule_label)
        self.assertEqual(res.source, "rule")
