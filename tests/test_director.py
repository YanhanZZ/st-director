"""before_request 记忆注入测试：纯本地。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import director
from st_director.config import load_config
from st_director.memory.store import MemoryStore
from st_director.proactive import draft_message


def fake_config(db: Path, **overrides):
    base = dict(
        memory_inject=True,
        memory_db=db,
        memory_core_facts=3,
        memory_top_k=5,
        memory_open_loops=3,
        memory_half_life_days=30.0,
        memory_min_score=0.15,
        memory_weights=(0.5, 0.3, 0.2),
        memory_profile_predicates="职业,城市,年龄,家人,宠物,学历,名字,身份",
        memory_profile_facts=5,
        memory_inject_max_chars=600,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def body(user_text="你好"):
    return {"model": "m", "messages": [{"role": "system", "content": "角色卡"}, {"role": "user", "content": user_text}]}


class BeforeRequestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"
        self.config = fake_config(self.db)
        with MemoryStore(self.db) as store:
            store.add_facts(
                "t1",
                "2026-12-07T08:00:00.000Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": 0.9}],
            )
            store.add_open_loops("t1", "2026-12-07T08:00:00.000Z", [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}])

    def test_injects_memory_as_trailing_system_message(self):
        result = director.before_request(body=body(), turn_id="x", config=self.config)
        messages = result["body"]["messages"]
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[-1]["role"], "system")
        self.assertIn("插画师", messages[-1]["content"])
        self.assertIn("周五面试", messages[-1]["content"])

    def test_original_body_is_not_mutated(self):
        original = body()
        director.before_request(body=original, turn_id="x", config=self.config)
        self.assertEqual(len(original["messages"]), 2)

    def test_notes_record_what_was_injected(self):
        notes = director.before_request(body=body(), turn_id="x", config=self.config)["notes"]
        self.assertEqual(len(notes), 1)
        memory = notes[0]["memory"]
        self.assertEqual(len(memory["core"]), 1)
        self.assertEqual(len(memory["open_loops"]), 1)
        self.assertGreater(memory["chars"], 0)

    def test_disabled_when_memory_inject_off(self):
        result = director.before_request(body=body(), turn_id="x", config=fake_config(self.db, memory_inject=False))
        self.assertEqual(len(result["body"]["messages"]), 2)
        self.assertEqual(result["notes"], [])

    def test_no_config_means_no_injection(self):
        result = director.before_request(body=body(), turn_id="x")
        self.assertEqual(len(result["body"]["messages"]), 2)

    def test_no_user_message_means_no_injection(self):
        payload = {"model": "m", "messages": [{"role": "system", "content": "只有系统提示"}]}
        result = director.before_request(body=payload, turn_id="x", config=self.config)
        self.assertEqual(len(result["body"]["messages"]), 1)
        self.assertEqual(result["notes"], [])

    def test_retracted_fact_is_not_injected_but_open_loop_still_is(self):
        with MemoryStore(self.db) as store:
            store.retract_fact(store.list_facts()[0]["id"])
        result = director.before_request(body=body(), turn_id="x", config=self.config)
        injected = result["body"]["messages"][-1]["content"]
        self.assertNotIn("插画师", injected)
        self.assertIn("周五面试", injected)

    def test_empty_store_means_no_injection(self):
        with MemoryStore(self.db) as store:
            store.retract_fact(store.list_facts()[0]["id"])
            for loop in store.list_open_loops("open"):
                store.close_open_loop(loop["id"], "dropped")
        result = director.before_request(body=body(), turn_id="x", config=self.config)
        self.assertEqual(len(result["body"]["messages"]), 2)

    def test_broken_store_is_reported_not_raised(self):
        config = fake_config(Path(self.tmp.name) / "不存在的目录" / "x" / "m.sqlite3")
        # 目录会被自动创建，所以这里改用「不是 sqlite 文件」来制造失败
        bad = Path(self.tmp.name) / "bad.sqlite3"
        bad.write_text("这不是数据库", encoding="utf-8")
        result = director.before_request(body=body(), turn_id="x", config=fake_config(bad))
        self.assertEqual(len(result["body"]["messages"]), 2)
        self.assertTrue(any("memory_error" in note for note in result["notes"]))


class TimeInjectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"

    def test_render_current_time_periods_and_weekdays(self):
        cases = [
            (datetime(2026, 12, 14, 2, 15), "2026-12-14", "02:15", "星期一", "凌晨"),
            (datetime(2026, 12, 15, 6, 30), "2026-12-15", "06:30", "星期二", "清晨"),
            (datetime(2026, 12, 16, 9, 45), "2026-12-16", "09:45", "星期三", "上午"),
            (datetime(2026, 12, 17, 12, 0), "2026-12-17", "12:00", "星期四", "中午"),
            (datetime(2026, 12, 18, 15, 5), "2026-12-18", "15:05", "星期五", "下午"),
            (datetime(2026, 12, 19, 18, 20), "2026-12-19", "18:20", "星期六", "傍晚"),
            (datetime(2026, 12, 20, 20, 40), "2026-12-20", "20:40", "星期日", "晚上"),
            (datetime(2026, 12, 20, 23, 59), "2026-12-20", "23:59", "星期日", "深夜"),
        ]
        for dt, date_str, hm, weekday, period in cases:
            text, meta = director.render_current_time(dt)
            self.assertIn("【当前时间】", text)
            self.assertIn(f"{date_str} {weekday} {hm}（{period}）", text)
            self.assertEqual(meta, {"local": f"{date_str} {hm}", "weekday": weekday, "period": period})

    def test_before_request_injects_time_without_memory(self):
        cfg = fake_config(self.db, memory_inject=False, time_inject=True)
        original = body("现在几点了？")
        result = director.before_request(body=original, turn_id="t-time", config=cfg)
        self.assertEqual(len(original["messages"]), 2)
        msgs = result["body"]["messages"]
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[-1]["role"], "system")
        self.assertTrue(msgs[-1]["content"].startswith("【当前时间】现在是 "))
        time_notes = [n["time"] for n in result["notes"] if "time" in n]
        self.assertEqual(len(time_notes), 1)
        self.assertIn("local", time_notes[0])
        self.assertIn("weekday", time_notes[0])
        self.assertIn("period", time_notes[0])

    def test_before_request_skips_time_when_disabled(self):
        cfg = fake_config(self.db, memory_inject=False, time_inject=False)
        result = director.before_request(body=body("现在几点了？"), turn_id="t-off", config=cfg)
        self.assertEqual(len(result["body"]["messages"]), 2)
        self.assertEqual(result["notes"], [])

    def test_before_request_injects_time_before_memory(self):
        with MemoryStore(self.db) as store:
            store.add_facts(
                "t1",
                "2026-12-18T08:00:00.000Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": 0.9}],
            )
        cfg = fake_config(self.db, memory_inject=True, time_inject=True)
        result = director.before_request(body=body("你好"), turn_id="t-both", config=cfg)
        msgs = result["body"]["messages"]
        self.assertEqual(len(msgs), 4)
        self.assertIn("【当前时间】", msgs[2]["content"])
        self.assertIn("【长期记忆】", msgs[3]["content"])

    def test_before_request_time_respects_inject_position(self):
        cfg_before = fake_config(self.db, memory_inject=False, time_inject=True, inject_position="before_last_user")
        res_before = director.before_request(body=body("几点了"), turn_id="t-pos1", config=cfg_before)
        msgs_before = res_before["body"]["messages"]
        self.assertEqual([m["role"] for m in msgs_before], ["system", "system", "user"])
        self.assertIn("【当前时间】", msgs_before[1]["content"])

        cfg_merge = fake_config(self.db, memory_inject=False, time_inject=True, inject_position="merge_first_system")
        res_merge = director.before_request(body=body("几点了"), turn_id="t-pos2", config=cfg_merge)
        msgs_merge = res_merge["body"]["messages"]
        self.assertEqual(len(msgs_merge), 2)
        self.assertIn("角色卡", msgs_merge[0]["content"])
        self.assertIn("【当前时间】", msgs_merge[0]["content"])

    def test_persona_and_scope_ignore_time_tag(self):
        messages = [
            {"role": "system", "content": "【当前时间】现在是 2026-12-18 星期五 22:00（深夜）。"},
            {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."},
            {"role": "user", "content": "几点了"},
        ]
        self.assertEqual(director.extract_character_name(messages), "鼠宝")
        cfg = SimpleNamespace(memory_scope_by_character=True)
        self.assertEqual(director.resolve_scope({"messages": messages}, config=cfg), "鼠宝")

        # 无英文 ST 模板时回退 persona 哈希，也必须跳过【当前时间】而不是按时间算哈希
        t1 = [
            {"role": "system", "content": "【当前时间】现在是 2026-12-18 星期五 22:00（深夜）。"},
            {"role": "system", "content": "你是固定角色卡内容"},
        ]
        t2 = [
            {"role": "system", "content": "【当前时间】现在是 2026-12-18 星期五 22:05（深夜）。"},
            {"role": "system", "content": "你是固定角色卡内容"},
        ]
        self.assertEqual(
            director.resolve_scope({"messages": t1}, config=cfg),
            director.resolve_scope({"messages": t2}, config=cfg),
        )

    def test_proactive_draft_strips_time_tag_from_persona(self):
        log_dir = Path(self.tmp.name) / "logs"
        log_dir.mkdir()
        record = {
            "request": {
                "messages": [
                    {"role": "system", "content": "你是温柔的鼠宝。"},
                    {"role": "system", "content": "【当前时间】现在是 2026-12-18 星期五 22:00（深夜）。"},
                    {"role": "user", "content": "晚安"},
                ]
            }
        }
        (log_dir / "trajectory-2026-12-18.jsonl").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        cfg = SimpleNamespace(log_dir=log_dir, proactive_model="", model_ids=[])
        captured: list[dict] = []

        def fake_llm(messages):
            captured.extend(messages)
            return "早安呀！"

        out = draft_message(cfg, {"directive": "跟对方打个招呼"}, llm=fake_llm)
        self.assertEqual(out, "早安呀！")
        self.assertIn("你是温柔的鼠宝。", captured[0]["content"])
        self.assertNotIn("【当前时间】", captured[0]["content"])

    def test_config_time_inject_default_and_override(self):
        with mock.patch("st_director.config.load_dotenv", lambda *_a, **_kw: None):
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg_default = load_config()
            self.assertTrue(cfg_default.time_inject)
            self.assertTrue(cfg_default.summary()["time_inject"])

            with mock.patch.dict(os.environ, {"TIME_INJECT": "false"}, clear=True):
                cfg_off = load_config()
            self.assertFalse(cfg_off.time_inject)
            self.assertFalse(cfg_off.summary()["time_inject"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
