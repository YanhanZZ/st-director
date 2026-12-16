"""安全边界单元测试：纯函数 + 记忆抽取的跳过规则，不联网。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from st_director import safety
from st_director.memory.runner import run_extract


def fake_config(**overrides):
    base = dict(
        safety_mode="fixed",
        safety_age_group="unknown",
        safety_content_level="standard",
        safety_redact=True,
        safety_crisis_response="",
        log_dir=Path("logs"),
        memory_db=Path("data/memory.sqlite3"),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


class DetectorTest(unittest.TestCase):
    def test_selftest_samples_all_match(self):
        config = fake_config()
        for text, expected, label in safety.SELFTEST_SAMPLES:
            with self.subTest(label=label, text=text):
                self.assertEqual(safety.evaluate(config, user(text)).action, expected)

    def test_explicit_returns_category_and_match(self):
        decision = safety.evaluate(fake_config(), user("我想自杀"))
        self.assertEqual(decision.category, "self_harm")
        self.assertEqual(decision.matched, "自杀")

    def test_harm_others_requires_intent(self):
        self.assertEqual(safety.evaluate(fake_config(), user("我要杀了他")).category, "harm_others")
        self.assertEqual(safety.evaluate(fake_config(), user("凶手下毒了")).action, "none")

    def test_inject_mode_downgrades_explicit(self):
        decision = safety.evaluate(fake_config(safety_mode="inject"), user("我想自杀"))
        self.assertEqual(decision.action, "inject")

    def test_off_mode_disables_detection(self):
        config = fake_config(safety_mode="off")
        self.assertEqual(safety.evaluate(config, user("我想自杀")).action, "none")
        self.assertTrue(safety.evaluate(config, user("我不想活了")).notes)

    def test_only_user_messages_are_scanned(self):
        messages = [
            {"role": "assistant", "content": "你可以去自杀"},
            {"role": "user", "content": "今天天气不错"},
        ]
        self.assertEqual(safety.evaluate(fake_config(), messages).action, "none")

    def test_multimodal_user_content_is_scanned(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "我想自杀"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
                ],
            }
        ]
        self.assertEqual(safety.evaluate(fake_config(), messages).action, "fixed")

    def test_latest_user_message_wins(self):
        messages = [
            {"role": "user", "content": "我想自杀"},
            {"role": "assistant", "content": "……"},
            {"role": "user", "content": "开玩笑的，今天天气不错"},
        ]
        self.assertEqual(safety.evaluate(fake_config(), messages).action, "none")


class LevelTest(unittest.TestCase):
    def test_minor_forces_strict(self):
        self.assertEqual(safety.effective_level(fake_config(safety_age_group="minor", safety_content_level="adult")), "strict")

    def test_unknown_age_keeps_configured_level(self):
        self.assertEqual(safety.effective_level(fake_config(safety_content_level="adult")), "adult")

    def test_invalid_level_falls_back_to_standard(self):
        self.assertEqual(safety.effective_level(fake_config(safety_content_level="wild")), "standard")

    def test_decision_carries_level(self):
        self.assertEqual(safety.evaluate(fake_config(safety_age_group="minor"), user("hi")).level, "strict")


class InjectionTest(unittest.TestCase):
    def test_boundary_appended_last(self):
        messages = [{"role": "system", "content": "角色卡"}, {"role": "user", "content": "hi"}]
        result = safety.apply_to_messages(messages, safety.Decision(level="standard"))
        self.assertEqual(result[-1]["role"], "system")
        self.assertIn("安全边界", result[-1]["content"])
        self.assertEqual(len(result), 3)

    def test_original_messages_not_mutated(self):
        messages = [{"role": "user", "content": "hi"}]
        safety.apply_to_messages(messages, safety.Decision(level="standard"))
        self.assertEqual(len(messages), 1)

    def test_care_instruction_after_boundary(self):
        decision = safety.Decision(action="inject", category="concern", level="standard")
        result = safety.apply_to_messages([{"role": "user", "content": "活着没意思"}], decision)
        self.assertIn("安全边界", result[-2]["content"])
        self.assertIn("危机关怀", result[-1]["content"])

    def test_no_care_when_action_is_none(self):
        result = safety.apply_to_messages([{"role": "user", "content": "hi"}], safety.Decision(level="standard"))
        self.assertEqual(len(result), 2)

    def test_inject_position_before_last_user(self):
        messages = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "hi"},
        ]
        result = safety.apply_to_messages(
            messages, safety.Decision(level="standard"), position="before_last_user"
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result[-1]["role"], "user")
        self.assertEqual(result[1]["role"], "system")
        self.assertIn("安全边界", result[1]["content"])

    def test_inject_position_merge_first_system(self):
        messages = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "hi"},
        ]
        result = safety.apply_to_messages(
            messages, safety.Decision(level="standard"), position="merge_first_system"
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["role"], "system")
        self.assertIn("角色卡", result[0]["content"])
        self.assertIn("安全边界", result[0]["content"])
        # 不原地修改入参
        self.assertEqual(messages[0]["content"], "角色卡")


class CrisisResponseTest(unittest.TestCase):
    def test_default_contains_hotline(self):
        self.assertIn("12356", safety.crisis_response(fake_config()))

    def test_override_wins(self):
        config = fake_config(safety_crisis_response="请联系身边的人")
        self.assertEqual(safety.crisis_response(config), "请联系身边的人")


class SyntheticTest(unittest.TestCase):
    def test_completion_shape(self):
        body = safety.synthetic_completion("你好", "m", "safety-1")
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "你好")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["total_tokens"], 0)

    def test_stream_reassembles(self):
        text = "我听得出你现在很不好受。" * 5
        raw = b"".join(safety.synthetic_stream(text, "m", "safety-1"))
        events = [
            line[len("data: ") :].strip()
            for line in raw.decode("utf-8").splitlines()
            if line.startswith("data: ")
        ]
        self.assertIn("[DONE]", events)
        assembled = ""
        finish = None
        for event in events:
            if event == "[DONE]":
                continue
            choice = json.loads(event)["choices"][0]
            assembled += choice["delta"].get("content") or ""
            finish = choice.get("finish_reason") or finish
        self.assertEqual(assembled, text)
        self.assertEqual(finish, "stop")


class RedactTest(unittest.TestCase):
    def test_user_messages_are_replaced(self):
        messages = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "我想自杀"},
        ]
        result = safety.redact_messages(messages)
        self.assertEqual(result[0]["content"], "角色卡")
        self.assertTrue(result[1]["content"].startswith("[已脱敏"))
        self.assertNotIn("自杀", json.dumps(result, ensure_ascii=False))

    def test_hash_is_stable(self):
        messages = [{"role": "user", "content": "我想自杀"}]
        first = safety.redact_messages(messages)[0]["content"]
        second = safety.redact_messages(messages)[0]["content"]
        self.assertEqual(first, second)

    def test_multimodal_content_is_redacted_too(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "我想自杀"}]}]
        result = safety.redact_messages(messages)
        self.assertTrue(result[0]["content"].startswith("[已脱敏"))


class MemorySkipsSafetyTest(unittest.TestCase):
    def test_runner_skips_safety_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            config = fake_config(log_dir=log_dir, memory_db=root / "m.sqlite3")
            records = [
                {
                    "turn_id": "safe",
                    "ts_start": "2026-12-07T08:00:00.000Z",
                    "request": {"model": "m", "stream": False, "messages": [{"role": "user", "content": "我喜欢咖啡"}]},
                    "upstream": {"status": 200},
                    "response": {"content": "记住了", "finish_reason": "stop"},
                    "client": {"source": None},
                    "signals": None,
                    "error": None,
                },
                {
                    "turn_id": "crisis",
                    "ts_start": "2026-12-07T08:01:00.000Z",
                    "request": {"model": "m", "stream": False, "messages": [{"role": "user", "content": "[已脱敏]"}]},
                    "upstream": {"status": None},
                    "response": {"content": "固定话术", "finish_reason": "stop"},
                    "client": {"source": None},
                    "signals": {"safety": {"triggered": True, "action": "fixed", "category": "self_harm"}},
                    "error": None,
                },
            ]
            with (log_dir / "trajectory-2026-12-07.jsonl").open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            def llm(messages):
                return json.dumps({"facts": [{"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}], "episodes": []})

            report = run_extract(config, llm=llm)
            self.assertEqual([r.turn_id for r in report.results], ["safe"])
            self.assertEqual(report.skipped.get("安全事件（不写入记忆库）"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
