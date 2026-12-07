"""检索与注入单元测试：纯本地，不联网。"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from st_director.memory.retrieve import recency, relevance, render, select
from st_director.memory.store import MemoryStore

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def ts(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RelevanceTest(unittest.TestCase):
    def test_identical_text_scores_one(self):
        self.assertAlmostEqual(relevance("周五面试", "周五面试"), 1.0)

    def test_unrelated_scores_zero(self):
        self.assertEqual(relevance("周五面试", "今天天气不错"), 0.0)

    def test_partial_overlap_is_between(self):
        score = relevance("周五面试顺利吗", "周五面试很顺利")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_empty_inputs(self):
        self.assertEqual(relevance("", "abc"), 0.0)
        self.assertEqual(relevance("abc", ""), 0.0)

    def test_ignores_whitespace(self):
        self.assertAlmostEqual(relevance("周 五 面 试", "周五面试"), 1.0)


class RecencyTest(unittest.TestCase):
    def test_now_is_one(self):
        self.assertAlmostEqual(recency(ts(0), NOW, 30.0), 1.0, places=3)

    def test_half_life_is_half(self):
        self.assertAlmostEqual(recency(ts(30), NOW, 30.0), 0.5, places=3)

    def test_older_is_smaller(self):
        self.assertLess(recency(ts(90), NOW, 30.0), recency(ts(30), NOW, 30.0))

    def test_invalid_timestamp_is_neutral(self):
        self.assertEqual(recency("不是时间", NOW, 30.0), 0.5)

    def test_zero_half_life_disables_decay(self):
        self.assertEqual(recency(ts(999), NOW, 0.0), 1.0)


class SelectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def fact(self, kind, subject, predicate, obj, days_ago=0.0, confidence=0.9):
        self.store.add_facts(
            "t",
            ts(days_ago),
            [{"kind": kind, "subject": subject, "predicate": predicate, "object": obj, "confidence": confidence}],
        )

    def test_core_facts_are_most_recent_user_facts(self):
        self.fact("user_fact", "用户", "职业", "插画师", days_ago=10)
        self.fact("user_preference", "用户", "喜欢", "手冲咖啡", days_ago=1)
        self.fact("in_fiction", "角色", "身份", "侦探", days_ago=0)
        selection = select(self.store, "你好", now=NOW, core_facts=2)
        core_texts = [pick.text for pick in selection.core]
        self.assertEqual(len(selection.core), 2)
        self.assertTrue(any("手冲咖啡" in text for text in core_texts))
        self.assertFalse(any("侦探" in text for text in core_texts))

    def test_retracted_facts_are_never_selected(self):
        self.fact("user_fact", "用户", "职业", "插画师")
        fact_id = self.store.list_facts()[0]["id"]
        self.store.retract_fact(fact_id)
        selection = select(self.store, "插画师", now=NOW)
        self.assertTrue(selection.is_empty())

    def test_open_loops_always_included(self):
        self.store.add_open_loops("t", ts(5), [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}])
        selection = select(self.store, "今天天气不错", now=NOW)
        self.assertEqual(len(selection.open_loops), 1)
        self.assertEqual(selection.open_loops[0].text, "周五面试")

    def test_open_loops_respect_limit(self):
        self.store.add_open_loops(
            "t", ts(1), [{"subject": "用户", "intent": f"事情{i}"} for i in range(5)]
        )
        selection = select(self.store, "你好", now=NOW, open_loops=2)
        self.assertEqual(len(selection.open_loops), 2)

    def test_min_score_filters_weak_matches(self):
        self.fact("user_fact", "用户", "职业", "插画师", days_ago=200, confidence=0.1)
        selection = select(self.store, "完全无关的一句话", now=NOW, core_facts=0, min_score=0.5)
        self.assertEqual(selection.relevant, [])

    def test_relevant_beats_irrelevant(self):
        self.fact("user_fact", "用户", "职业", "插画师", days_ago=1)
        self.fact("user_fact", "用户", "讨厌", "香菜", days_ago=1)
        selection = select(self.store, "我今天去面试了，插画师的工作", now=NOW, core_facts=0)
        self.assertTrue(selection.relevant)
        self.assertIn("插画师", selection.relevant[0].text)

    def test_episodes_use_valence_as_salience(self):
        self.store.add_episodes("t", ts(1), [
            {"summary": "用户说面试很紧张", "valence": -0.9},
            {"summary": "用户说今天吃了饭", "valence": 0.0},
        ])
        selection = select(self.store, "面试", now=NOW, min_score=0.0)
        self.assertEqual(len(selection.episodes), 2)
        self.assertIn("紧张", selection.episodes[0].text)

    def test_empty_store_gives_empty_selection(self):
        self.assertTrue(select(self.store, "你好", now=NOW).is_empty())

    def test_as_note_lists_ids(self):
        self.fact("user_fact", "用户", "职业", "插画师")
        self.store.add_open_loops("t", ts(1), [{"subject": "用户", "intent": "面试"}])
        note = select(self.store, "你好", now=NOW).as_note()
        self.assertEqual(len(note["core"]), 1)
        self.assertEqual(len(note["open_loops"]), 1)


class DedupeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_near_duplicate_facts_are_injected_once(self):
        # 措辞略不同的同一件事
        for statement in ("用户正在完成这个项目整合", "用户正在完成项目整合", "用户提到要完成项目整合"):
            self.store.add_facts(
                "t", ts(1),
                [{"kind": "user_fact", "subject": "用户", "predicate": statement[2:6], "object": "项目整合",
                  "statement": statement, "confidence": 0.9}],
            )
        selection = select(self.store, "项目整合", now=NOW, core_facts=5, profile_predicates=())
        texts = [pick.text for pick in selection.core] + [pick.text for pick in selection.relevant]
        self.assertEqual(len(texts), 1, f"应该只注入一条，实际 {texts}")

    def test_distinct_facts_are_kept(self):
        for statement in ("用户是插画师", "用户住在杭州"):
            self.store.add_facts(
                "t", ts(1),
                [{"kind": "user_fact", "subject": "用户", "predicate": statement[2:4], "object": statement[-3:],
                  "statement": statement, "confidence": 0.9}],
            )
        selection = select(self.store, "你好", now=NOW, core_facts=5, profile_predicates=())
        self.assertEqual(len(selection.core), 2)

    def test_fact_duplicating_an_open_loop_is_dropped(self):
        self.store.add_open_loops("t", ts(1), [{"subject": "用户", "intent": "完成项目整合"}])
        self.store.add_facts(
            "t", ts(1),
            [{"kind": "user_fact", "subject": "用户", "predicate": "正在完成", "object": "项目整合",
              "statement": "用户正在完成项目整合", "confidence": 0.9}],
        )
        selection = select(self.store, "项目整合", now=NOW, core_facts=5, profile_predicates=())
        self.assertEqual(len(selection.open_loops), 1)
        self.assertEqual(len(selection.core) + len(selection.relevant), 0)


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_empty_renders_none(self):
        self.assertIsNone(render(select(self.store, "你好", now=NOW)))

    def test_includes_headers_and_date(self):
        self.store.add_facts("t", ts(1), [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}])
        self.store.add_open_loops("t", ts(1), [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}])
        text = render(select(self.store, "你好", now=NOW))
        self.assertIn("【长期记忆】", text)
        self.assertIn("【还没完成的事】", text)
        self.assertIn("插画师", text)
        self.assertIn("周五面试（2026-12-12）", text)
        self.assertLess(text.index("还没完成的事"), text.index("长期记忆"))

    def test_budget_keeps_open_loops(self):
        self.store.add_facts(
            "t", ts(1),
            [{"kind": "user_fact", "subject": "用户", "predicate": f"属性{i}", "object": "很长的内容" * 10} for i in range(10)],
        )
        self.store.add_open_loops("t", ts(1), [{"subject": "用户", "intent": "周五面试"}])
        text = render(select(self.store, "你好", now=NOW, core_facts=10, top_k=10), max_chars=200)
        self.assertIn("周五面试", text)
        self.assertLessEqual(len(text), 260)  # 允许最后一行略微超出，但整体被砍过


if __name__ == "__main__":
    unittest.main(verbosity=2)
