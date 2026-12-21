"""记忆模块单元测试：不联网，用 stub LLM。

    python -m unittest tests.test_memory -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from st_director.memory.extract import (
    ParseError,
    build_messages,
    content_to_text,
    extract_turn,
    parse_extraction,
    turn_texts,
)
from st_director.memory.runner import LogCursor, run_extract, skip_reason
from st_director.memory.store import MemoryStore
from st_director.memory.worker import run_worker


def make_record(
    turn_id="t1",
    user="我喜欢喝咖啡",
    assistant="好的，我记住了。",
    ts="2026-12-07T08:00:00.000Z",
    status=200,
    error=None,
    source=None,
    content=None,
):
    return {
        "schema": "st-director.trajectory.v1",
        "turn_id": turn_id,
        "ts_start": ts,
        "request": {
            "model": "m",
            "stream": True,
            "params": {},
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": content if content is not None else user},
            ],
        },
        "upstream": {"base_url": "x", "status": status},
        "response": {"content": assistant, "finish_reason": "stop"},
        "client": {"ip": "127.0.0.1", "ua": "node-fetch", "source": source},
        "error": error,
    }


def stub_llm(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)

    def call(messages):
        return text

    return call


def exploding_llm(message="boom"):
    def call(messages):
        raise RuntimeError(message)

    return call


GOOD_PAYLOAD = {
    "facts": [
        {
            "kind": "user_preference",
            "subject": "用户",
            "predicate": "喜欢",
            "object": "咖啡",
            "statement": "用户喜欢咖啡",
            "confidence": 0.9,
        }
    ],
    "episodes": [{"summary": "用户说自己喜欢喝咖啡", "actors": ["用户"], "valence": 0.4}],
}


class ParseTest(unittest.TestCase):
    def test_plain_json(self):
        facts, episodes, _, warnings = parse_extraction(json.dumps(GOOD_PAYLOAD, ensure_ascii=False))
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["kind"], "user_preference")
        self.assertEqual(facts[0]["object"], "咖啡")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(warnings, [])

    def test_fenced_json(self):
        text = "```json\n" + json.dumps(GOOD_PAYLOAD, ensure_ascii=False) + "\n```"
        facts, _, _, warnings = parse_extraction(text)
        self.assertEqual(len(facts), 1)
        self.assertEqual(warnings, [])

    def test_json_with_prose_around(self):
        text = "好的，结果如下：\n" + json.dumps(GOOD_PAYLOAD, ensure_ascii=False) + "\n希望有帮助。"
        facts, _, _, _ = parse_extraction(text)
        self.assertEqual(len(facts), 1)

    def test_no_json_raises(self):
        with self.assertRaises(ParseError):
            parse_extraction("抱歉，我无法抽取。")

    def test_empty_payload_is_fine(self):
        facts, episodes, _, _ = parse_extraction('{"facts":[],"episodes":[]}')
        self.assertEqual(facts, [])
        self.assertEqual(episodes, [])

    def test_invalid_kind_dropped_with_warning(self):
        payload = {"facts": [{"kind": "random", "subject": "a", "predicate": "b", "object": "c"}]}
        facts, _, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts, [])
        self.assertTrue(any("kind 非法" in w for w in warnings))

    def test_missing_fields_dropped(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业"}]}
        facts, _, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts, [])
        self.assertTrue(any("缺 subject" in w for w in warnings))

    def test_confidence_and_valence_clamped(self):
        payload = {
            "facts": [
                {"kind": "user_fact", "subject": "用户", "predicate": "年龄", "object": "26", "confidence": 7}
            ],
            "episodes": [{"summary": "s", "valence": -9}],
        }
        facts, episodes, _, _ = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["confidence"], 1.0)
        self.assertEqual(episodes[0]["valence"], -1.0)

    def test_statement_defaults_to_triple(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}]}
        facts, _, _, _ = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["statement"], "用户职业插画师")

    def test_non_numeric_confidence_falls_back(self):
        payload = {
            "facts": [
                {"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": "高"}
            ]
        }
        facts, _, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["confidence"], 0.5)
        self.assertTrue(any("不是数字" in w for w in warnings))


class TransientGuardTest(unittest.TestCase):
    """瞬时状态 / 身份猜测护栏：提示词之外的第二道防线。"""

    @staticmethod
    def payload(*facts):
        return json.dumps({"facts": list(facts), "episodes": [], "open_loops": []}, ensure_ascii=False)

    @staticmethod
    def fact(predicate, obj, statement, kind="user_fact"):
        return {
            "kind": kind,
            "subject": "用户",
            "predicate": predicate,
            "object": obj,
            "statement": statement,
            "confidence": 0.9,
        }

    def test_time_predicate_downgraded_to_episode(self):
        facts, episodes, _, warnings = parse_extraction(
            self.payload(self.fact("今天", "被上司骂了", "用户今天被上司骂了"))
        )
        self.assertEqual(facts, [])
        self.assertEqual([e["summary"] for e in episodes], ["用户今天被上司骂了"])
        self.assertTrue(any("瞬时状态" in w for w in warnings))

    def test_state_predicate_downgraded(self):
        facts, episodes, _, _ = parse_extraction(self.payload(self.fact("状态", "好困", "用户好困")))
        self.assertEqual(facts, [])
        self.assertEqual(len(episodes), 1)

    def test_recent_predicate_downgraded(self):
        facts, episodes, _, _ = parse_extraction(
            self.payload(self.fact("最近", "没有画画", "用户最近没有画画"))
        )
        self.assertEqual(facts, [])
        self.assertEqual(len(episodes), 1)

    def test_time_prefixed_object_downgraded(self):
        facts, _, _, _ = parse_extraction(
            self.payload(self.fact("正在做的事", "今天在看柯南剧场版", "用户今天在看柯南剧场版"))
        )
        self.assertEqual(facts, [])

    def test_durable_fact_kept(self):
        facts, episodes, _, warnings = parse_extraction(
            self.payload(
                self.fact("职业", "插画师", "用户是插画师"),
                self.fact("城市", "杭州", "用户在杭州"),
                self.fact("喜欢", "手冲咖啡", "用户喜欢手冲咖啡", kind="user_preference"),
            )
        )
        self.assertEqual(len(facts), 3)
        self.assertEqual(episodes, [])
        self.assertEqual(warnings, [])

    def test_ai_identity_question_dropped(self):
        facts, episodes, _, warnings = parse_extraction(
            self.payload(self.fact("是否AI", "是", "用户是AI"))
        )
        self.assertEqual(facts, [])
        self.assertEqual(episodes, [])  # 身份猜测直接丢，不降级
        self.assertTrue(any("身份猜测" in w for w in warnings))

    def test_ai_identity_only_applies_to_user_subject(self):
        facts, _, _, _ = parse_extraction(
            self.payload(
                {
                    "kind": "world_fact",
                    "subject": "故事世界",
                    "predicate": "存在",
                    "object": "AI 管家",
                    "statement": "故事世界里有一个 AI 管家",
                    "confidence": 0.9,
                }
            )
        )
        self.assertEqual(len(facts), 1)

    def test_downgrade_does_not_duplicate_existing_episode(self):
        payload = json.dumps(
            {
                "facts": [self.fact("今天", "被上司骂了", "用户今天被上司骂了")],
                "episodes": [{"summary": "用户今天被上司骂了", "actors": ["用户"], "valence": -0.5}],
                "open_loops": [],
            },
            ensure_ascii=False,
        )
        facts, episodes, _, _ = parse_extraction(payload)
        self.assertEqual(facts, [])
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["valence"], -0.5)


class OpenLoopParseTest(unittest.TestCase):
    def test_parses_open_loops(self):
        payload = {"open_loops": [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}]}
        _, _, loops, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0]["intent"], "周五面试")
        self.assertEqual(loops[0]["due"], "2026-12-12")
        self.assertEqual(warnings, [])

    def test_bad_due_becomes_null_with_warning(self):
        payload = {"open_loops": [{"subject": "用户", "intent": "下周面试", "due": "下周五"}]}
        _, _, loops, warnings = parse_extraction(json.dumps(payload))
        self.assertIsNone(loops[0]["due"])
        self.assertTrue(any("due 格式不对" in w for w in warnings))

    def test_missing_fields_dropped(self):
        payload = {"open_loops": [{"subject": "用户"}, {"intent": "面试"}]}
        _, _, loops, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(loops, [])
        self.assertEqual(len(warnings), 2)

    def test_null_due_is_fine(self):
        payload = {"open_loops": [{"subject": "用户", "intent": "改简历", "due": None}]}
        _, _, loops, warnings = parse_extraction(json.dumps(payload))
        self.assertIsNone(loops[0]["due"])
        self.assertEqual(warnings, [])


class ContentTest(unittest.TestCase):
    def test_content_to_text_handles_parts(self):
        content = [
            {"type": "text", "text": "你好"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            {"type": "text", "text": "在吗"},
        ]
        self.assertEqual(content_to_text(content), "你好\n在吗")

    def test_turn_texts_picks_last_user_message(self):
        record = make_record()
        record["request"]["messages"].append({"role": "assistant", "content": "上一轮"})
        record["request"]["messages"].append({"role": "user", "content": "最新这句"})
        user_text, assistant_text = turn_texts(record)
        self.assertEqual(user_text, "最新这句")
        self.assertEqual(assistant_text, "好的，我记住了。")

    def test_build_messages_truncates_long_excerpt(self):
        messages = build_messages("用" * 5000, "助" * 5000)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("…", messages[1]["content"])
        self.assertLess(len(messages[1]["content"]), 2000)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_dedupes_identical_fact(self):
        fact = {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}
        first = self.store.add_facts("t1", "2026-12-07T08:00:00.000Z", [fact])
        second = self.store.add_facts("t2", "2026-12-07T08:01:00.000Z", [dict(fact)])
        self.assertEqual((first.added, first.duplicates), (1, 0))
        self.assertEqual((second.added, second.duplicates), (0, 1))
        self.assertEqual(self.store.stats()["facts"], 1)

    def test_normalizes_whitespace(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": " 用户 ", "predicate": "职业", "object": "插画师"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": " 插画师 "}])
        self.assertEqual(result.duplicates, 1)

    def test_flags_conflict_on_different_object(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}])
        self.assertEqual(result.conflicts, 1)
        conflicts = self.store.list_conflicts()
        self.assertEqual(len(conflicts), 1)
        self.assertIn("插画师", conflicts[0]["a_statement"] + conflicts[0]["b_statement"])

    def test_no_conflict_across_kinds(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "in_fiction", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}])
        self.assertEqual(result.conflicts, 0)

    def test_conflict_pair_not_duplicated(self):
        base = {"kind": "user_fact", "subject": "用户", "predicate": "职业"}
        self.store.add_facts("t1", "ts", [{**base, "object": "插画师"}])
        self.store.add_facts("t2", "ts", [{**base, "object": "程序员"}])
        result = self.store.add_facts("t3", "ts", [{**base, "object": "程序员"}])
        self.assertEqual(result.duplicates, 1)
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_episode_dedup_within_turn(self):
        episode = {"summary": "用户说喜欢咖啡", "actors": ["用户"], "valence": 0.4}
        self.assertEqual(self.store.add_episodes("t1", "ts", [episode]), 1)
        self.assertEqual(self.store.add_episodes("t1", "ts", [episode]), 0)

    def test_processed_status_roundtrip(self):
        self.assertIsNone(self.store.processed_status("t1"))
        self.store.mark_processed("t1", "extracted", facts_added=2)
        self.assertEqual(self.store.processed_status("t1"), "extracted")
        self.store.mark_processed("t1", "parse_error", error="bad")
        self.assertEqual(self.store.processed_status("t1"), "parse_error")


class OpenLoopStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_add_and_list(self):
        added = self.store.add_open_loops("t1", "ts", [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}])
        self.assertEqual(added, 1)
        loops = self.store.list_open_loops("open")
        self.assertEqual(loops[0]["intent"], "周五面试")
        self.assertEqual(loops[0]["due"], "2026-12-12")

    def test_dedupes_open_loop(self):
        loop = {"subject": "用户", "intent": "周五面试"}
        self.assertEqual(self.store.add_open_loops("t1", "ts", [loop]), 1)
        self.assertEqual(self.store.add_open_loops("t2", "ts", [loop]), 0)

    def test_close_then_can_add_again(self):
        self.store.add_open_loops("t1", "ts", [{"subject": "用户", "intent": "面试"}])
        loop_id = self.store.list_open_loops("open")[0]["id"]
        self.assertTrue(self.store.close_open_loop(loop_id, "done", "已问过"))
        self.assertEqual(self.store.list_open_loops("open"), [])
        self.assertEqual(self.store.add_open_loops("t2", "ts", [{"subject": "用户", "intent": "面试"}]), 1)

    def test_close_rejects_bad_status(self):
        self.store.add_open_loops("t1", "ts", [{"subject": "用户", "intent": "面试"}])
        loop_id = self.store.list_open_loops("open")[0]["id"]
        self.assertFalse(self.store.close_open_loop(loop_id, "whatever"))
        self.assertEqual(len(self.store.list_open_loops("open")), 1)

    def test_stats_counts_open_loops(self):
        self.store.add_open_loops("t1", "ts", [{"subject": "用户", "intent": "面试"}])
        self.assertEqual(self.store.stats()["open_loops_open"], 1)


class CorrectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        self.store.add_facts(
            "t1",
            "2026-12-07T08:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": 0.9}],
        )
        self.fact_id = self.store.list_facts()[0]["id"]

    def test_retract_hides_from_active_list(self):
        self.assertTrue(self.store.retract_fact(self.fact_id, "用户否认"))
        self.assertEqual(self.store.list_facts(include_retracted=False), [])
        self.assertEqual(self.store.stats()["facts"], 0)
        self.assertEqual(self.store.stats()["facts_retracted"], 1)

    def test_retract_twice_is_noop(self):
        self.assertTrue(self.store.retract_fact(self.fact_id))
        self.assertFalse(self.store.retract_fact(self.fact_id))

    def test_edit_fact(self):
        self.assertTrue(self.store.edit_fact(self.fact_id, {"object": "程序员", "statement": "用户是程序员"}))
        fact = self.store.list_facts()[0]
        self.assertEqual(fact["object"], "程序员")
        self.assertEqual(fact["turn_id"], "t1")  # provenance 不动

    def test_edit_rejects_unknown_fields_and_bad_kind(self):
        self.assertFalse(self.store.edit_fact(self.fact_id, {"turn_id": "hacked"}))
        self.assertFalse(self.store.edit_fact(self.fact_id, {"kind": "bogus"}))
        self.assertTrue(self.store.edit_fact(self.fact_id, {"kind": "user_preference"}))


class ConflictResolutionTest(unittest.TestCase):
    """冲突的自动收敛与重新成立。

    早先的判定把「同一属性异取值」写成了「四元组不相等」，于是谓词一改
    （职业 -> 工作）冲突还赖着不走；又因为只查 resolved=0 的行，
    一旦收敛就再也回不来。这里把这些行为钉住。
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def _two_conflicting(self):
        """两条同属性异取值的事实，返回它们的 id。"""
        self.store.add_facts(
            "t1",
            "2026-12-01T00:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}],
        )
        self.store.add_facts(
            "t2",
            "2026-12-02T00:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}],
        )
        rows = self.store.list_facts(limit=10)
        ids = {row["object"]: row["id"] for row in rows}
        return ids["插画师"], ids["程序员"]

    def test_conflict_is_detected(self):
        self._two_conflicting()
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_retract_one_side_resolves(self):
        a, _ = self._two_conflicting()
        self.store.retract_fact(a, "用户否认")
        self.assertEqual(len(self.store.list_conflicts()), 0)

    def test_edit_to_same_value_resolves(self):
        a, _ = self._two_conflicting()
        self.store.edit_fact(a, {"object": "程序员", "statement": "用户是程序员"})
        self.assertEqual(len(self.store.list_conflicts()), 0)

    def test_edit_to_different_predicate_resolves(self):
        """谓词改到别的属性上，就不是同一个属性了，冲突该消失。"""
        a, _ = self._two_conflicting()
        self.store.edit_fact(a, {"predicate": "爱好", "statement": "用户的爱好是插画师"})
        self.assertEqual(len(self.store.list_conflicts()), 0)

    def test_conflict_reopens_when_predicate_comes_back(self):
        """谓词改走又改回来，冲突要能重新成立——早先只查 resolved=0，回不来了。"""
        a, _ = self._two_conflicting()
        self.store.edit_fact(a, {"predicate": "爱好", "statement": "用户的爱好是插画师"})
        self.assertEqual(len(self.store.list_conflicts()), 0)
        self.store.edit_fact(a, {"predicate": "职业", "statement": "用户是插画师"})
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_edit_creating_new_conflict_is_recorded(self):
        """改写属性之后撞上另一条事实，这种冲突原来根本没被记录过。"""
        a, _ = self._two_conflicting()
        self.store.edit_fact(a, {"predicate": "爱好", "statement": "用户的爱好是插画师"})
        self.assertEqual(len(self.store.list_conflicts()), 0)
        # 「职业」上还有别的取值吗？没有——换句话说，改到「爱好」后应与爱好类的另一条撞上
        self.store.add_facts(
            "t3",
            "2026-12-03T00:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "爱好", "object": "手冲咖啡"}],
        )
        self.store.edit_fact(a, {"object": "攀岩", "statement": "用户的爱好是攀岩"})
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_manual_resolution_is_not_overridden(self):
        """人工裁决过的冲突，不该被自动逻辑推翻。"""
        a, _ = self._two_conflicting()
        conflict_id = self.store.list_conflicts()[0]["id"]
        self.store.resolve_conflict(conflict_id, "manual", "两个都留着")
        self.assertEqual(len(self.store.list_conflicts()), 0)
        # 再改一次属性，自动逻辑不该把它重新打开
        self.store.edit_fact(a, {"object": "咖啡师", "statement": "用户是咖啡师"})
        self.assertEqual(len(self.store.list_conflicts()), 0)
        row = self.store.conn.execute(
            "SELECT resolved, resolved_by FROM conflicts WHERE id=?", (conflict_id,)
        ).fetchone()
        self.assertEqual((row["resolved"], row["resolved_by"]), (1, "manual"))


class AdjudicationTest(unittest.TestCase):
    """人工裁决。

    关键点：裁决必须**同时处理两边的事实**。只把冲突标记成已解决是不够的——
    两条互相矛盾的事实还在库里，下次抽取又会撞出新的冲突。
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        self.store.add_facts(
            "t1",
            "2026-12-01T00:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}],
        )
        self.store.add_facts(
            "t2",
            "2026-12-02T00:00:00.000Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}],
        )
        self.conflict_id = self.store.list_conflicts()[0]["id"]

    def _active(self):
        return [f["object"] for f in self.store.list_facts(limit=10, include_retracted=False)]

    def _status(self, obj):
        for fact in self.store.list_facts(limit=10):
            if fact["object"] == obj:
                return fact["status"]
        return None

    def test_trust_a_keeps_a_retracts_b(self):
        result = self.store.adjudicate(self.conflict_id, "trust_a", "用户说一直是插画师")
        self.assertTrue(result["ok"])
        self.assertEqual(self._active(), ["插画师"])
        self.assertEqual(self._status("程序员"), "retracted")

    def test_trust_b_keeps_b_retracts_a(self):
        self.store.adjudicate(self.conflict_id, "trust_b", "用户改行了")
        self.assertEqual(self._active(), ["程序员"])
        self.assertEqual(self._status("插画师"), "retracted")

    def test_keep_both_keeps_everything(self):
        self.store.adjudicate(self.conflict_id, "keep_both", "两个职业都有")
        self.assertEqual(set(self._active()), {"程序员", "插画师"})

    def test_drop_both_retracts_everything(self):
        self.store.adjudicate(self.conflict_id, "drop_both", "这条属性记错了")
        self.assertEqual(self._active(), [])

    def test_conflict_marked_resolved_by_manual(self):
        self.store.adjudicate(self.conflict_id, "trust_b")
        self.assertEqual(self.store.list_conflicts(), [])
        row = self.store.conn.execute(
            "SELECT resolved, resolved_by, decision FROM conflicts WHERE id=?", (self.conflict_id,)
        ).fetchone()
        self.assertEqual(row["resolved"], 1)
        self.assertEqual(row["resolved_by"], "manual")
        self.assertEqual(row["decision"], "trust_b")

    def test_manual_resolution_survives_later_edit(self):
        """人工拍过板的冲突，不能被后面的自动逻辑推翻。"""
        self.store.adjudicate(self.conflict_id, "keep_both")
        rows = self.store.list_facts(limit=10)
        target = [r for r in rows if r["object"] == "插画师"][0]
        self.store.edit_fact(target["id"], {"object": "设计师", "statement": "用户是设计师"})
        # 两条都还活着、取值不同 —— 自动逻辑会想重新打开，但人工裁决优先
        self.assertEqual(self.store.list_conflicts(), [])
        row = self.store.conn.execute(
            "SELECT resolved, resolved_by FROM conflicts WHERE id=?", (self.conflict_id,)
        ).fetchone()
        self.assertEqual((row["resolved"], row["resolved_by"]), (1, "manual"))

    def test_unknown_decision_rejected(self):
        result = self.store.adjudicate(self.conflict_id, "whatever")
        self.assertFalse(result["ok"])
        self.assertIn("未知的裁决动作", result["error"])
        # 拒绝之后冲突还在
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_missing_conflict_rejected(self):
        result = self.store.adjudicate(9999, "trust_a")
        self.assertFalse(result["ok"])
        self.assertIn("不存在", result["error"])

    def test_reopen_puts_it_back(self):
        self.store.adjudicate(self.conflict_id, "trust_b")
        self.assertEqual(self.store.list_conflicts(), [])
        self.assertTrue(self.store.reopen_conflict(self.conflict_id))
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_reopen_restores_retracted_fact(self):
        """撤销后两边的事实都要活过来——否则冲突摆回去了却没法重新裁决。"""
        self.store.adjudicate(self.conflict_id, "trust_b")
        self.assertEqual(self._active(), ["程序员"])
        self.store.reopen_conflict(self.conflict_id)
        self.assertEqual(set(self._active()), {"插画师", "程序员"})

    def test_reopen_clears_decision_trace(self):
        """重新摆回待处理后，旧的裁决痕迹要清掉。"""
        self.store.adjudicate(self.conflict_id, "trust_b", "用户说改行了")
        self.store.reopen_conflict(self.conflict_id)
        row = self.store.conn.execute(
            "SELECT resolved, resolved_by, decision, note FROM conflicts WHERE id=?",
            (self.conflict_id,),
        ).fetchone()
        self.assertEqual(row["resolved"], 0)
        self.assertIsNone(row["resolved_by"])
        self.assertIsNone(row["decision"])
        self.assertIsNone(row["note"])

    def test_list_conflicts_carries_decision_info(self):
        """面板要靠这些字段渲染「采信 A / 采信 B」按钮。"""
        row = self.store.list_conflicts()[0]
        for key in (
            "a_id", "a_statement", "a_ts", "a_newer", "a_status",
            "b_id", "b_statement", "b_ts", "b_status",
            "resolved", "resolved_by", "decision", "note",
        ):
            self.assertIn(key, row)
        # a 是旧的（12-01），b 是新的（12-02）
        self.assertFalse(row["a_newer"])


class ExtractTurnTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        self.record = make_record()

    def test_writes_facts_with_provenance(self):
        result = extract_turn(self.store, self.record, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(result.status, "extracted")
        self.assertEqual(result.added, 1)
        self.assertEqual(result.episodes_added, 1)
        facts = self.store.list_facts()
        self.assertEqual(facts[0]["turn_id"], "t1")
        self.assertEqual(facts[0]["turn_ts"], "2026-12-07T08:00:00.000Z")
        self.assertEqual(self.store.processed_status("t1"), "extracted")

    def test_dry_run_writes_nothing(self):
        result = extract_turn(self.store, self.record, llm=stub_llm(GOOD_PAYLOAD), dry_run=True)
        self.assertEqual(result.status, "dry_run")
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(self.store.stats()["facts"], 0)
        self.assertIsNone(self.store.processed_status("t1"))

    def test_llm_error_is_recorded(self):
        result = extract_turn(self.store, self.record, llm=exploding_llm("connection reset"))
        self.assertEqual(result.status, "llm_error")
        self.assertIn("connection reset", result.error)
        self.assertEqual(self.store.processed_status("t1"), "llm_error")

    def test_parse_error_keeps_raw_output(self):
        result = extract_turn(self.store, self.record, llm=stub_llm("我不知道怎么抽"))
        self.assertEqual(result.status, "parse_error")
        self.assertIn("我不知道", result.raw_output)
        self.assertEqual(self.store.processed_status("t1"), "parse_error")

    def test_writes_open_loops(self):
        payload = {
            "facts": [],
            "episodes": [],
            "open_loops": [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}],
        }
        # 用户这句话里得真的提到面试，否则会被可追溯护栏拦掉（见 test_guards.py）
        record = make_record(user="我周五要面试")
        result = extract_turn(self.store, record, llm=stub_llm(payload))
        self.assertEqual(result.status, "extracted")
        self.assertEqual(result.open_loops_added, 1)
        self.assertEqual(self.store.list_open_loops("open")[0]["intent"], "周五面试")

    def test_warnings_are_returned(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}, {"kind": "bogus"}]}
        result = extract_turn(self.store, make_record(user="我是插画师"), llm=stub_llm(payload))
        self.assertEqual(result.status, "extracted")
        self.assertEqual(result.added, 1)
        self.assertTrue(result.warnings)

    def test_guards_can_be_disabled(self):
        """护栏是可选的第二道防线：关掉之后，无依据的待办也能写进去（用于对照实验）。"""
        payload = {
            "facts": [],
            "episodes": [],
            "open_loops": [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}],
        }
        result = extract_turn(
            self.store,
            make_record(user="今天天气不错"),
            llm=stub_llm(payload),
            guards={
                "grounding": False,
                "grounding_facts": False,
                "grounding_loops": False,
                "example_leak": False,
                "speech_act": False,
                "subject": False,
            },
        )
        self.assertEqual(result.open_loops_added, 1)


class CursorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_dir = Path(self.tmp.name) / "logs"
        self.log_dir.mkdir()
        self.path = self.log_dir / "trajectory-2026-12-07.jsonl"

    def append(self, *records, newline=True):
        with self.path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + ("\n" if newline else ""))

    def test_reads_only_new_records(self):
        cursor = LogCursor()
        self.append(make_record(turn_id="a"), make_record(turn_id="b"))
        first = [r["turn_id"] for r in cursor.iter_new(self.log_dir)]
        self.assertEqual(first, ["a", "b"])
        self.append(make_record(turn_id="c"))
        second = [r["turn_id"] for r in cursor.iter_new(self.log_dir)]
        self.assertEqual(second, ["c"])
        self.assertEqual(list(cursor.iter_new(self.log_dir)), [])

    def test_ignores_partial_line(self):
        cursor = LogCursor()
        self.append(make_record(turn_id="a"))
        self.append(make_record(turn_id="b"), newline=False)  # 写了一半
        self.assertEqual([r["turn_id"] for r in cursor.iter_new(self.log_dir)], ["a"])
        # 补上换行后，下一轮才读得到
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        self.assertEqual([r["turn_id"] for r in cursor.iter_new(self.log_dir)], ["b"])

    def test_resets_when_file_shrinks(self):
        cursor = LogCursor()
        self.append(make_record(turn_id="a"), make_record(turn_id="b"))
        self.assertEqual(len(list(cursor.iter_new(self.log_dir))), 2)
        self.path.write_text(json.dumps(make_record(turn_id="a"), ensure_ascii=False) + "\n", encoding="utf-8")
        self.assertEqual([r["turn_id"] for r in cursor.iter_new(self.log_dir)], ["a"])

    def test_skips_bad_json_lines(self):
        self.path.write_text("{坏行\n" + json.dumps(make_record(turn_id="ok"), ensure_ascii=False) + "\n", encoding="utf-8")
        cursor = LogCursor()
        self.assertEqual([r["turn_id"] for r in cursor.iter_new(self.log_dir)], ["ok"])


def worker_config(root: Path, **overrides):
    base = dict(
        log_dir=root / "logs",
        memory_db=root / "memory.sqlite3",
        log_enabled=True,
        memory_batch=2,
        memory_max_attempts=2,
        memory_poll_seconds=0.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "logs").mkdir()
        self.config = worker_config(self.root)

    def write(self, count: int):
        path = self.root / "logs" / "trajectory-2026-12-07.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for index in range(count):
                handle.write(json.dumps(make_record(turn_id=f"t{index}"), ensure_ascii=False) + "\n")

    def facts(self) -> int:
        with MemoryStore(self.config.memory_db) as store:
            return store.stats()["facts"]

    def test_extracts_when_idle(self):
        self.write(2)
        lines = []
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=1, on_report=lines.append)
        self.assertEqual(self.facts(), 1)  # 两条记录抽到同一个事实，第二次算重复
        self.assertTrue(any("抽取" in line for line in lines))

    def test_does_nothing_when_busy(self):
        self.write(2)
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=2, should_run=lambda: False)
        self.assertEqual(self.facts(), 0)

    def test_respects_batch_limit(self):
        self.write(5)
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=1)
        with MemoryStore(self.config.memory_db) as store:
            self.assertEqual(store.stats()["turns_processed"], 2)

    def test_batch_limit_does_not_drop_remaining_turns_across_cycles(self):
        """超过 memory_batch 的轮次必须在后续周期继续抽完，不能被游标越过永久丢弃。"""
        self.write(5)
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=3)
        with MemoryStore(self.config.memory_db) as store:
            self.assertEqual(store.stats()["turns_processed"], 5)
            for idx in range(5):
                self.assertEqual(store.processed_status(f"t{idx}"), "extracted")

    def test_cursor_prevents_rescan(self):
        self.write(2)
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=1)
        run_worker(self.config, llm=stub_llm(GOOD_PAYLOAD), max_cycles=1)
        with MemoryStore(self.config.memory_db) as store:
            self.assertEqual(store.stats()["turns_processed"], 2)

    def test_stops_after_max_attempts(self):
        self.write(1)
        run_worker(self.config, llm=exploding_llm("上游挂了"), max_cycles=5)
        with MemoryStore(self.config.memory_db) as store:
            status, attempts = store.processed_info("t0")
        self.assertEqual(status, "llm_error")
        self.assertEqual(attempts, 2)  # memory_max_attempts=2，之后不再重试

    def test_disabled_when_logging_off(self):
        self.write(1)
        run_worker(worker_config(self.root, log_enabled=False), llm=stub_llm(GOOD_PAYLOAD), max_cycles=1)
        self.assertFalse(self.config.memory_db.exists())

    def test_worker_survives_llm_crash(self):
        self.write(1)
        # llm 抛异常时 worker 不能退出，也不能把异常抛出来
        run_worker(self.config, llm=exploding_llm("boom"), max_cycles=2)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir()
        self.config = SimpleNamespace(
            log_dir=self.log_dir, memory_db=self.root / "memory.sqlite3"
        )

    def write(self, records):
        with (self.log_dir / "trajectory-2026-12-07.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def test_skips_preflight_error_and_empty(self):
        self.write(
            [
                make_record(turn_id="ok", user="我喜欢咖啡", assistant="记住了"),
                make_record(turn_id="pre", source="preflight"),
                make_record(turn_id="err", error={"stage": "upstream_response"}),
                make_record(turn_id="bad", status=500),
                make_record(turn_id="empty", assistant=""),
            ]
        )
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.scanned, 5)
        self.assertEqual(len(report.results), 1)
        self.assertEqual(report.results[0].turn_id, "ok")
        self.assertEqual(report.skipped.get("预检流量"), 1)
        self.assertEqual(report.skipped.get("上游出错"), 1)
        self.assertEqual(report.skipped.get("助手正文为空"), 1)

    def test_second_run_is_idempotent(self):
        self.write([make_record(turn_id="ok")])
        first = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        second = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(first.counts()["facts_added"], 1)
        self.assertEqual(second.counts()["facts_added"], 0)
        self.assertEqual(second.skipped.get("已处理过"), 1)

    def test_dry_run_does_not_mark_processed(self):
        self.write([make_record(turn_id="ok")])
        run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), dry_run=True)
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.counts()["facts_added"], 1)

    def test_since_filter(self):
        self.write(
            [
                make_record(turn_id="old", ts="2026-12-07T07:00:00.000Z"),
                make_record(turn_id="new", ts="2026-12-07T09:00:00.000Z"),
            ]
        )
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), since="2026-12-07T08:00:00Z")
        self.assertEqual([r.turn_id for r in report.results], ["new"])
        self.assertEqual(report.skipped.get("早于 --since"), 1)

    def test_bad_since_raises(self):
        self.write([make_record()])
        with self.assertRaises(ValueError):
            run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), since="昨天")

    def test_limit(self):
        self.write([make_record(turn_id=f"t{i}") for i in range(5)])
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), limit=2)
        self.assertEqual(len(report.results), 2)
        self.assertEqual(report.skipped.get("超过 --limit"), 3)

    def test_retry_failed(self):
        self.write([make_record(turn_id="ok")])
        run_extract(self.config, llm=exploding_llm())
        blocked = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(len(blocked.results), 0)
        retried = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), retry_failed=True)
        self.assertEqual(len(retried.results), 1)
        self.assertEqual(retried.counts()["facts_added"], 1)

    def test_bad_json_line_is_ignored(self):
        path = self.log_dir / "trajectory-2026-12-07.jsonl"
        path.write_text("{不是 json\n" + json.dumps(make_record(turn_id="ok"), ensure_ascii=False) + "\n", encoding="utf-8")
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.scanned, 1)
        self.assertEqual(len(report.results), 1)

    def test_max_attempts_blocks_retry(self):
        self.write([make_record(turn_id="ok")])
        config = SimpleNamespace(log_dir=self.log_dir, memory_db=self.root / "memory.sqlite3")
        run_extract(config, llm=exploding_llm())
        blocked = run_extract(config, llm=stub_llm(GOOD_PAYLOAD), retry_failed=True, max_attempts=1)
        self.assertEqual(len(blocked.results), 0)
        self.assertEqual(blocked.skipped.get("超过重试上限（1 次）"), 1)
        allowed = run_extract(config, llm=stub_llm(GOOD_PAYLOAD), retry_failed=True, max_attempts=5)
        self.assertEqual(len(allowed.results), 1)

    def test_skip_reason_returns_none_for_good_record(self):
        self.assertIsNone(
            skip_reason(make_record(), include_preflight=False, since=None, store=None, retry_failed=False)
        )


class FeedbackLookupTest(unittest.TestCase):
    def test_find_turn_scans_most_recent_and_ignores_feedback_files(self):
        """日志超过 limit 条时必须匹配最新轮次，且不能把 feedback-*.jsonl 算进配额。"""
        from st_director.memory.feedback import find_turn

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            # 先写一批旧的 feedback-*.jsonl（文件名按字典序在 trajectory-*.jsonl 之前）
            (log_dir / "feedback-2026-12-01.jsonl").write_text(
                "\n".join(json.dumps({"action": "swipe"}) for _ in range(10)) + "\n",
                encoding="utf-8",
            )
            # 写 10 条旧轨迹 + 1 条最新轨迹，然后用 limit=3 查最新那条
            traj = log_dir / "trajectory-2026-12-07.jsonl"
            lines = [
                json.dumps(make_record(turn_id=f"old-{i}", assistant=f"旧回复-{i}"), ensure_ascii=False)
                for i in range(10)
            ]
            lines.append(
                json.dumps(make_record(turn_id="latest-turn", assistant="最新回复正文"), ensure_ascii=False)
            )
            traj.write_text("\n".join(lines) + "\n", encoding="utf-8")

            found = find_turn(log_dir, "最新回复正文", limit=3)
            self.assertIsNotNone(found)
            self.assertEqual(found["turn_id"], "latest-turn")
            # 超过 limit 窗口之外的旧记录不应被扫描到
            self.assertIsNone(find_turn(log_dir, "旧回复-0", limit=3))

    def test_find_turn_prefers_newest_when_duplicate_replies_exist(self):
        from st_director.memory.feedback import find_turn

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            (log_dir / "trajectory-2026-12-07.jsonl").write_text(
                json.dumps(make_record(turn_id="older", assistant="好的呀"), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (log_dir / "trajectory-2026-12-08.jsonl").write_text(
                json.dumps(make_record(turn_id="newer", assistant="好的呀"), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            found = find_turn(log_dir, "好的呀", limit=10)
            self.assertEqual(found["turn_id"], "newer")


class StoreOptimizationAndScopeTest(unittest.TestCase):
    def test_wal_enabled_and_schema_initialized_once_per_file(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "memory.sqlite3"
            with MemoryStore(db) as first:
                mode = first.conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
            # 同一个库再次打开应命中进程内已初始化标记，不再重复执行 _init_schema
            with mock.patch.object(MemoryStore, "_init_schema", side_effect=AssertionError("不应重复建表迁移")):
                with MemoryStore(db) as second:
                    self.assertEqual(second.stats()["facts"], 0)

    def test_multi_character_scope_isolation(self):
        """不同角色隔离戏内设定/事件/待办/关系状态，同时共享真实世界用户档案。"""
        from st_director.director import resolve_scope
        from st_director.memory import relationship as rel
        from st_director.memory.retrieve import select

        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                # 共享真实用户事实
                store.add_facts(
                    "t1", "2026-12-01T10:00:00Z",
                    [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "statement": "用户是插画师"}],
                    scope="林夏",
                )
                # 角色 A / B 各自的戏内设定（同 predicate 不同取值不应跨角色冲突）
                res_a = store.add_facts(
                    "t2", "2026-12-01T10:01:00Z",
                    [{"kind": "in_fiction", "subject": "用户", "predicate": "身份", "object": "咖啡馆常客", "statement": "用户是咖啡馆常客"}],
                    scope="林夏",
                )
                res_b = store.add_facts(
                    "t3", "2026-12-01T10:02:00Z",
                    [{"kind": "in_fiction", "subject": "用户", "predicate": "身份", "object": "王国骑士", "statement": "用户是王国骑士"}],
                    scope="骑士团长",
                )
                self.assertEqual(res_a.conflicts, 0)
                self.assertEqual(res_b.conflicts, 0)

                store.add_episodes("t2", "2026-12-01T10:01:00Z", [{"summary": "一起喝手冲咖啡", "actors": ["用户"], "valence": 0.5}], scope="林夏")
                store.add_episodes("t3", "2026-12-01T10:02:00Z", [{"summary": "一起出征讨伐巨龙", "actors": ["用户"], "valence": 0.5}], scope="骑士团长")
                store.add_open_loops("t2", "2026-12-01T10:01:00Z", [{"subject": "用户", "intent": "周末去咖啡馆", "due": "2026-12-12"}], scope="林夏")
                store.add_open_loops("t3", "2026-12-01T10:02:00Z", [{"subject": "用户", "intent": "明天演武场比试", "due": "2026-12-12"}], scope="骑士团长")

                # 角色 A 关系刷高，角色 B 仍应停留在初识
                rel.update_from_turn(
                    store,
                    {"turn_id": "t2", "ts_start": "2026-12-01T10:01:00Z", "request": {"messages": [{"role": "user", "content": "谢谢你，你真好，抱抱"}]}, "response": {"content": "…"}, "client": {"scope": "林夏"}},
                )
                self.assertEqual(store.get_relationship("林夏")["turns"], 1)
                self.assertEqual(store.get_relationship("骑士团长")["turns"], 0)
                self.assertEqual(store.get_relationship("骑士团长")["stage"], "初识")

                # 检索角色 B：应包含共享的「插画师」与角色 B 自己的戏内设定/待办/事件，但不包含角色 A 的内容
                sel_b = select(store, "骑士 巨龙", min_score=0.0, scope="骑士团长")
                texts_b = " ".join(p.text for p in sel_b.everything())
                self.assertIn("插画师", texts_b)
                self.assertIn("王国骑士", texts_b)
                self.assertIn("演武场比试", texts_b)
                self.assertNotIn("咖啡馆常客", texts_b)
                self.assertNotIn("周末去咖啡馆", texts_b)
                self.assertNotIn("手冲咖啡", texts_b)

            # resolve_scope 优先级：显式 header > persona 哈希（开启开关时） > default
            cfg_on = SimpleNamespace(memory_scope_by_character=True)
            cfg_off = SimpleNamespace(memory_scope_by_character=False)
            body_a = {"messages": [{"role": "system", "content": "你是林夏"}, {"role": "user", "content": "你好"}]}
            body_b = {"messages": [{"role": "system", "content": "你是骑士团长"}, {"role": "user", "content": "你好"}]}
            self.assertEqual(resolve_scope(body_a, cfg_off, "林夏"), "林夏")
            self.assertEqual(resolve_scope(body_a, cfg_off), "default")
            scope_a = resolve_scope(body_a, cfg_on)
            scope_b = resolve_scope(body_b, cfg_on)
            self.assertTrue(scope_a.startswith("persona:"))
            self.assertNotEqual(scope_a, scope_b)


class FeedbackAnalyticsTest(unittest.TestCase):
    def test_summarize_and_export_retracted_feedback_cases(self):
        from st_director.memory.feedback import (
            append_feedback,
            export_feedback_cases,
            render_feedback_summary,
            summarize_feedback,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            cfg = SimpleNamespace(log_dir=log_dir)
            (log_dir / "trajectory-2026-12-08.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(make_record(turn_id="t-good", user="今天喝了拿铁", assistant="不错呀"), ensure_ascii=False),
                        json.dumps(make_record(turn_id="t-bad", user="我最近好困啊", assistant="早点睡"), ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            append_feedback(cfg, {"action": "swipe", "turn_id": "t-bad", "matched": True, "swipe_count": 2})
            append_feedback(cfg, {"action": "edit", "turn_id": None, "matched": False})

            with MemoryStore(root / "memory.sqlite3") as store:
                store.add_facts(
                    "t-bad",
                    "2026-12-08T10:00:00Z",
                    [{"kind": "user_fact", "subject": "用户", "predicate": "状态", "object": "好困", "statement": "用户好困"}],
                )
                fact_id = store.list_facts(limit=10)[0]["id"]
                store.retract_fact(fact_id, "用户在面板里否认")

                summary = summarize_feedback(log_dir, store=store)
                self.assertEqual(summary["total"], 2)
                self.assertEqual(summary["matched"], 1)
                self.assertEqual(summary["total_turns"], 2)
                self.assertEqual(summary["multi_swipe_turns"], 1)
                self.assertAlmostEqual(summary["clean_turn_rate"], 0.5)
                self.assertEqual(summary["memory_feedback"]["retracted_facts"], 1)
                self.assertIn("用户反馈统计", render_feedback_summary(summary))

                cases = export_feedback_cases(log_dir, store)
                self.assertEqual(len(cases), 1)
                self.assertEqual(cases[0]["turn_id"], "t-bad")
                self.assertEqual(cases[0]["user"], "我最近好困啊")
                self.assertIn("好困", cases[0]["forbidden"])


class InterestPromotionTest(unittest.TestCase):
    def test_recurring_consumption_promotes_while_pure_state_never_promotes(self):
        from st_director.memory.extract import detect_interest_candidate, extract_turn

        # 具象消费行为可识别为候选；纯状态/泛指词不会成为候选
        self.assertIsNotNone(
            detect_interest_candidate(
                {"kind": "user_fact", "subject": "用户", "predicate": "今天", "object": "在看柯南"}
            )
        )
        self.assertIsNone(
            detect_interest_candidate(
                {"kind": "user_fact", "subject": "用户", "predicate": "今天", "object": "好困"}
            )
        )
        self.assertIsNone(
            detect_interest_candidate(
                {"kind": "user_fact", "subject": "用户", "predicate": "在看", "object": "电影"}
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(memory_promote_threshold=2, embedding_enabled=False)
            payload = json.dumps(
                {
                    "facts": [
                        {
                            "kind": "user_fact",
                            "subject": "用户",
                            "predicate": "今天",
                            "object": "在看柯南",
                            "statement": "用户今天在看柯南",
                            "confidence": 0.8,
                        }
                    ],
                    "episodes": [],
                    "open_loops": [],
                },
                ensure_ascii=False,
            )
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                # 第 1 次提及：保持降级为 episode，不直接进 facts，候选计数=1
                r1 = extract_turn(
                    store,
                    make_record(turn_id="t-conan-1", user="今天在看柯南"),
                    llm=lambda _: payload,
                    config=cfg,
                )
                self.assertEqual(r1.status, "extracted")
                self.assertEqual(store.list_facts(include_retracted=False), [])
                cands = store.list_interest_candidates()
                self.assertEqual(len(cands), 1)
                self.assertEqual(cands[0]["mentions"], 1)
                self.assertEqual(cands[0]["promoted"], 0)

                # 第 2 次提及（不同 turn_id）：达到阈值 2，自动晋升为 user_preference
                r2 = extract_turn(
                    store,
                    make_record(turn_id="t-conan-2", user="今晚又在看柯南"),
                    llm=lambda _: payload,
                    config=cfg,
                )
                self.assertEqual(r2.status, "extracted")
                facts = store.list_facts(include_retracted=False)
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0]["kind"], "user_preference")
                self.assertEqual(facts[0]["object"], "柯南")
                self.assertTrue(any("自动晋升为偏好" in w for w in r2.warnings))


class StructuredUpstreamFallbackTest(unittest.TestCase):
    """验证 extract.call_llm / open_structured_upstream 按字段独立降级（vLLM / OpenAI / 最小兼容上游）。"""

    @staticmethod
    def _fake_resp(payload: dict | str):
        raw = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )

        class _Resp:
            def __init__(self, data: bytes):
                self._data = data
                self.closed = False

            def read(self):
                return self._data

            def close(self):
                self.closed = True

        return _Resp(raw)

    @staticmethod
    def _ok_body(content: str = '{"facts":[]}'):
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    def test_vllm_400_switches_to_enable_thinking_and_keeps_json_mode(self):
        """vLLM 0.11 拒收 reasoning_effort='none' 时，应切换到 enable_thinking=False 且保留 response_format。"""
        from unittest import mock

        from st_director.memory.extract import call_llm

        seen: list[dict] = []

        def fake_open(config, body):
            seen.append(dict(body))
            if "reasoning_effort" in body:
                return self._fake_resp("unsupported reasoning_effort"), 400
            return self._fake_resp(self._ok_body()), 200

        cfg = SimpleNamespace(
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open):
            out = call_llm(cfg, [{"role": "user", "content": "hi"}], model="qwen3")

        self.assertEqual(out, '{"facts":[]}')
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0].get("reasoning_effort"), "none")
        self.assertEqual(seen[0].get("response_format"), {"type": "json_object"})
        # 第二次：reasoning_effort 已去掉，切为 enable_thinking=False，且 response_format 完好保留
        self.assertNotIn("reasoning_effort", seen[1])
        self.assertEqual(seen[1].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertEqual(seen[1].get("response_format"), {"type": "json_object"})

    def test_openai_400_drops_thinking_kwarg_and_keeps_json_mode(self):
        """OpenAI 官方同时拒收 reasoning_effort='none' 和 chat_template_kwargs 时，仍保留 response_format。"""
        from unittest import mock

        from st_director.memory.extract import call_llm

        seen: list[dict] = []

        def fake_open(config, body):
            seen.append(dict(body))
            if "reasoning_effort" in body or "chat_template_kwargs" in body:
                return self._fake_resp("unknown parameter"), 400
            return self._fake_resp(self._ok_body()), 200

        cfg = SimpleNamespace(
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open):
            out = call_llm(cfg, [{"role": "user", "content": "hi"}], model="gpt-4o-mini")

        self.assertEqual(out, '{"facts":[]}')
        self.assertEqual(len(seen), 3)
        self.assertNotIn("reasoning_effort", seen[2])
        self.assertNotIn("chat_template_kwargs", seen[2])
        self.assertEqual(seen[2].get("response_format"), {"type": "json_object"})

    def test_disable_thinking_flag_sends_chat_template_kwargs_first(self):
        """MEMORY_DISABLE_THINKING=true 首轮直接发 chat_template_kwargs，不发 reasoning_effort。"""
        from unittest import mock

        from st_director.memory.extract import call_llm

        seen: list[dict] = []

        def fake_open(config, body):
            seen.append(dict(body))
            return self._fake_resp(self._ok_body()), 200

        cfg = SimpleNamespace(
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_disable_thinking=True,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open):
            call_llm(cfg, [{"role": "user", "content": "hi"}], model="qwen3")

        self.assertEqual(len(seen), 1)
        self.assertNotIn("reasoning_effort", seen[0])
        self.assertEqual(seen[0].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertEqual(seen[0].get("response_format"), {"type": "json_object"})

    def test_non_400_errors_do_not_trigger_fallback(self):
        """401 / 500 等非参数错误不应浪费重试，必须直接报错。"""
        from unittest import mock

        from st_director.memory.extract import LLMError, call_llm

        calls = 0

        def fake_open(config, body):
            nonlocal calls
            calls += 1
            return self._fake_resp("unauthorized"), 401

        cfg = SimpleNamespace(
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open):
            with self.assertRaises(LLMError):
                call_llm(cfg, [{"role": "user", "content": "hi"}], model="m")

        self.assertEqual(calls, 1)

    def test_json_schema_degrades_smoothly_to_json_object_then_plain(self):
        """make_llm 默认发严格 JSON Schema；上游 400 不认时先降级到 json_object 再去掉 response_format。"""
        from unittest import mock

        from st_director.memory.extract import EXTRACTION_JSON_SCHEMA, make_llm

        seen: list[dict] = []

        def fake_open(config, body):
            seen.append(dict(body))
            rf = body.get("response_format")
            if isinstance(rf, dict) and rf.get("type") == "json_schema":
                return self._fake_resp("json_schema not supported"), 400
            return self._fake_resp(self._ok_body()), 200

        cfg = SimpleNamespace(
            memory_model="qwen3:1.7b",
            model_ids=["qwen3:1.7b"],
            model_map={},
            upstream_model="",
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_json_schema=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open):
            out = make_llm(cfg)([{"role": "user", "content": "hi"}])

        self.assertEqual(out, '{"facts":[]}')
        # 1: reasoning_effort + json_schema -> 400
        # 2: 平滑降级为 reasoning_effort + json_object（不误丢关思考参数）-> 200
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            seen[0].get("response_format"),
            {"type": "json_schema", "json_schema": EXTRACTION_JSON_SCHEMA},
        )
        self.assertEqual(seen[1].get("reasoning_effort"), "none")
        self.assertEqual(seen[1].get("response_format"), {"type": "json_object"})

    def test_json_schema_succeeds_first_try_and_respects_disable_flag(self):
        """支持 json_schema 的上游（Ollama / vLLM / OpenAI）首轮即命中；关开关后退回 json_object。"""
        from unittest import mock

        from st_director.memory.consolidate import CONSOLIDATE_REACT_JSON_SCHEMA, make_consolidate_llm
        from st_director.memory.extract import EXTRACTION_JSON_SCHEMA, make_llm

        seen_extract: list[dict] = []
        seen_cons: list[dict] = []

        def fake_open_ext(_cfg, body):
            seen_extract.append(dict(body))
            return self._fake_resp(self._ok_body()), 200

        def fake_open_cons(_cfg, body):
            seen_cons.append(dict(body))
            return self._fake_resp(self._ok_body('{"thought":"ok","action":"finish","args":{"summary":"done"}}')), 200

        cfg = SimpleNamespace(
            memory_model="qwen3:1.7b",
            memory_consolidate_model="",
            model_ids=["qwen3:1.7b"],
            model_map={},
            upstream_model="",
            memory_reasoning_effort="none",
            memory_json_mode=True,
            memory_json_schema=True,
            memory_disable_thinking=False,
        )
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open_ext):
            make_llm(cfg)([{"role": "user", "content": "hi"}])
        with mock.patch("st_director.memory.consolidate.open_upstream", side_effect=fake_open_cons):
            make_consolidate_llm(cfg)([{"role": "user", "content": "hi"}])

        self.assertEqual(seen_extract[0]["response_format"]["type"], "json_schema")
        self.assertEqual(seen_extract[0]["response_format"]["json_schema"], EXTRACTION_JSON_SCHEMA)
        self.assertEqual(seen_cons[0]["response_format"]["type"], "json_schema")
        self.assertEqual(seen_cons[0]["response_format"]["json_schema"], CONSOLIDATE_REACT_JSON_SCHEMA)

        # 关闭 MEMORY_JSON_SCHEMA 后回退为 json_object
        cfg_off = SimpleNamespace(**{**cfg.__dict__, "memory_json_schema": False})
        seen_extract.clear()
        with mock.patch("st_director.memory.extract.open_upstream", side_effect=fake_open_ext):
            make_llm(cfg_off)([{"role": "user", "content": "hi"}])
        self.assertEqual(seen_extract[0]["response_format"], {"type": "json_object"})


class OpenLoopsAutoCloseTest(unittest.TestCase):
    """验证未闭合待办（open_loops）的确定性自动闭合逻辑与防误关护栏。"""

    def test_detect_closed_loops_done_and_dropped(self):
        from st_director.memory.extract import detect_closed_loops

        loops = [
            {"id": 1, "intent": "周五去面试"},
            {"id": 2, "intent": "下周二去医院体检"},
            {"id": 3, "intent": "考驾照科目三"},
            {"id": 4, "intent": "提交毕业论文"},
        ]

        res1 = detect_closed_loops("周五的面试终于结束了，感觉发挥还不错！", loops)
        self.assertEqual([(i, s) for i, s, _ in res1], [(1, "done")])

        res2 = detect_closed_loops("下周体检取消了，临时改到下个月再看", loops)
        self.assertEqual([(i, s) for i, s, _ in res2], [(2, "dropped")])

        res3 = detect_closed_loops("科目三终于考过了！太开心了", loops)
        self.assertEqual([(i, s) for i, s, _ in res3], [(3, "done")])

        res4 = detect_closed_loops("今天终于把毕业论文交完了", loops)
        self.assertEqual([(i, s) for i, s, _ in res4], [(4, "done")])

        # 混合分句：前句陈述完成、后句提问，仍应闭合前句待办
        res5 = detect_closed_loops("周五的面试结束了，顺便问下你明天有空吗？", loops)
        self.assertEqual([(i, s) for i, s, _ in res5], [(1, "done")])

    def test_detect_closed_loops_rejects_questions_future_and_negations(self):
        from st_director.memory.extract import detect_closed_loops

        loops = [
            {"id": 1, "intent": "周五去面试"},
            {"id": 2, "intent": "提交毕业论文"},
            {"id": 3, "intent": "下周二去医院体检"},
        ]
        safe_utterances = [
            "我周五面试，你觉得我能过吗",
            "周五面试结束了吗？",
            "要是周五面试顺利通过了就好了",
            "打算明天把毕业论文交了",
            "毕业论文还没交呢，愁死了",
            "周五的面试没通过，有点难过",
            "下周体检居然没取消，还得早起",
            "今天工作好累，终于搞定了",  # 无关主题
        ]
        for text in safe_utterances:
            self.assertEqual(detect_closed_loops(text, loops), [], msg=f"不应误关: {text}")

    def test_extract_turn_auto_closes_prior_loop_and_updates_relationship(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                # 第 1 轮创建待办「周五面试」
                p1 = {
                    "facts": [],
                    "episodes": [],
                    "open_loops": [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}],
                }
                r1 = extract_turn(
                    store,
                    make_record(turn_id="t-open", user="我周五要去面试，好紧张"),
                    llm=stub_llm(p1),
                )
                self.assertEqual(r1.open_loops_added, 1)
                self.assertEqual(r1.open_loops_closed, 0)
                trust_before = store.get_relationship()["trust"]

                # 第 2 轮汇报完成：自动闭合 + 关系 trust 提升
                r2 = extract_turn(
                    store,
                    make_record(turn_id="t-done", user="周五的面试终于结束了！"),
                    llm=stub_llm({"facts": [], "episodes": [], "open_loops": []}),
                )
                self.assertEqual(r2.open_loops_closed, 1)
                self.assertEqual(store.list_open_loops("open"), [])
                done_rows = store.list_open_loops("done")
                self.assertEqual(len(done_rows), 1)
                self.assertEqual(done_rows[0]["intent"], "周五面试")
                self.assertIn("自动闭合", done_rows[0]["note"] or "")
                self.assertGreater(store.get_relationship()["trust"], trust_before)

    def test_extract_turn_never_closes_same_turn_loop_and_respects_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                p1 = {
                    "facts": [],
                    "episodes": [],
                    "open_loops": [{"subject": "用户", "intent": "周五面试"}],
                }
                # 同轮里带「搞定了」不能把本轮刚抽出的待办当场关掉
                r1 = extract_turn(
                    store,
                    make_record(turn_id="t-same", user="我周五面试，简历已经搞定了"),
                    llm=stub_llm(p1),
                )
                self.assertEqual(r1.open_loops_added, 1)
                self.assertEqual(r1.open_loops_closed, 0)
                self.assertEqual(len(store.list_open_loops("open")), 1)

                # MEMORY_AUTO_CLOSE_LOOPS=false 时关闭自动闭合
                cfg_off = SimpleNamespace(memory_auto_close_loops=False, embedding_enabled=False)
                r2 = extract_turn(
                    store,
                    make_record(turn_id="t-off", user="周五面试结束了"),
                    llm=stub_llm({"facts": [], "episodes": [], "open_loops": []}),
                    config=cfg_off,
                )
                self.assertEqual(r2.open_loops_closed, 0)
                self.assertEqual(len(store.list_open_loops("open")), 1)

    def test_extract_turn_auto_close_respects_scope_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                rec_a = make_record(turn_id="t-a1", user="我周五要面试")
                rec_a["client"] = {"scope": "char_a"}
                extract_turn(
                    store,
                    rec_a,
                    llm=stub_llm(
                        {"facts": [], "episodes": [], "open_loops": [{"subject": "用户", "intent": "周五面试"}]}
                    ),
                )
                rec_b = make_record(turn_id="t-b1", user="周五面试结束了")
                rec_b["client"] = {"scope": "char_b"}
                r_b = extract_turn(
                    store,
                    rec_b,
                    llm=stub_llm({"facts": [], "episodes": [], "open_loops": []}),
                )
                self.assertEqual(r_b.open_loops_closed, 0)
                self.assertEqual(len(store.list_open_loops("open", scope="char_a")), 1)


class RestoreFactAndEpisodeTest(unittest.TestCase):
    """验证事实恢复（撤销否认/整理撤回并重同步冲突）与事件恢复（撤销归档）。"""

    def test_restore_fact_reactivates_and_reopens_auto_resolved_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                store.add_facts(
                    "t1",
                    "2026-12-01T08:00:00Z",
                    [{"kind": "user_fact", "subject": "用户", "predicate": "城市", "object": "上海"}],
                )
                store.add_facts(
                    "t2",
                    "2026-12-02T08:00:00Z",
                    [{"kind": "user_fact", "subject": "用户", "predicate": "城市", "object": "杭州"}],
                )
                self.assertEqual(len(store.list_conflicts(unresolved_only=True)), 1)
                facts = sorted(store.list_facts(include_retracted=False), key=lambda f: f["id"])
                shanghai_id = facts[0]["id"]

                # 撤回上海 -> 冲突自动收敛
                self.assertTrue(store.retract_fact(shanghai_id, "测试撤回"))
                self.assertEqual(len(store.list_conflicts(unresolved_only=True)), 0)

                # 恢复上海 -> 事实变回 active，自动收敛的冲突重新打开
                self.assertTrue(store.restore_fact(shanghai_id, "用户撤销撤回"))
                self.assertFalse(store.restore_fact(shanghai_id, "重复恢复返回 False"))
                self.assertEqual(len(store.list_facts(include_retracted=False)), 2)
                self.assertEqual(len(store.list_conflicts(unresolved_only=True)), 1)

    def test_restore_episode_reactivates_archived_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "memory.sqlite3") as store:
                store.add_episodes(
                    "t1",
                    "2026-12-07T08:00:00Z",
                    [{"summary": "用户说今天加班很累", "actors": ["用户"], "valence": -0.5}],
                )
                ep_id = store.list_episodes()[0]["id"]
                self.assertTrue(store.archive_episode(ep_id, "归档测试"))
                self.assertEqual(store.list_episodes(), [])
                self.assertEqual(store.stats()["episodes_archived"], 1)

                self.assertTrue(store.restore_episode(ep_id, "恢复测试"))
                self.assertEqual(len(store.list_episodes()), 1)
                self.assertEqual(store.stats()["episodes_archived"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
