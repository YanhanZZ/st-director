"""before_request 记忆注入测试：纯本地。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from st_director import director
from st_director.memory.store import MemoryStore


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
