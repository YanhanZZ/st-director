"""外部评估集复核与转正的单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director.eval import review_external as R


def draft(cases: list[dict]) -> dict:
    return {"version": 1, "note": "test", "cases": cases}


def case(case_id: str, facts: list[dict] | None = None, **extra) -> dict:
    base = {
        "id": case_id,
        "source": "external",
        "dataset": "durecdial",
        "category": "external",
        "user": "我叫王玉",
        "assistant": "你好",
        "facts": facts if facts is not None else [],
        "loops": [],
        "forbidden": [],
        "forbidden_loops": [],
        "safety": None,
        "flags": [],
        "note": "",
    }
    base.update(extra)
    return base


def auto_fact(obj: str = "王玉") -> dict:
    return {
        "kind": "user_fact",
        "subject": "用户",
        "predicate": "姓名",
        "object": obj,
        "statement": f"用户姓名：{obj}",
        "keys": [obj],
        "review": "pending",
        "slot": "姓名",
    }


class ApplyDecisionTest(unittest.TestCase):
    def test_accept_strips_draft_only_fields(self):
        c = case("a", [auto_fact()])
        R.apply_decision(c, {"action": "accept"}, by="human")
        self.assertNotIn("review", c["facts"][0])
        self.assertNotIn("slot", c["facts"][0])
        self.assertEqual(c["review"]["by"], "human")
        self.assertEqual(c["review"]["action"], "accept")

    def test_clear_empties_gold(self):
        c = case("a", [auto_fact()])
        R.apply_decision(c, {"action": "clear", "note": "不是事实"}, by="human")
        self.assertEqual(c["facts"], [])
        self.assertEqual(c["review"]["note"], "不是事实")

    def test_clear_can_carry_forbidden(self):
        c = case("a", [auto_fact()])
        R.apply_decision(c, {"action": "clear", "forbidden": ["戛纳"]}, by="human")
        self.assertEqual(c["forbidden"], ["戛纳"])

    def test_set_writes_manual_gold(self):
        c = case("a")
        R.apply_decision(
            c,
            {
                "action": "set",
                "facts": [{"kind": "user_fact", "predicate": "年龄", "object": "27岁", "keys": ["27岁"]}],
                "loops": [{"keys": ["面试"], "due": "2026-12-12"}],
                "forbidden": ["戛纳"],
            },
            by="model:x",
        )
        self.assertEqual(c["facts"][0]["object"], "27岁")
        self.assertEqual(c["loops"][0]["keys"], [["面试"]])
        self.assertEqual(c["review"]["by"], "model:x")

    def test_set_rejects_fact_without_keys(self):
        with self.assertRaises(ValueError):
            R.apply_decision(case("a"), {"action": "set", "facts": [{"kind": "user_fact"}]}, by="h")

    def test_set_rejects_bad_kind(self):
        with self.assertRaises(ValueError):
            R.apply_decision(
                case("a"), {"action": "set", "facts": [{"kind": "bogus", "keys": ["x"]}]}, by="h"
            )

    def test_unknown_action(self):
        with self.assertRaises(ValueError):
            R.apply_decision(case("a"), {"action": "yolo"}, by="h")

    def test_reviewed_flag(self):
        c = case("a")
        self.assertFalse(R.reviewed(c))
        R.apply_decision(c, {"action": "clear"}, by="h")
        self.assertTrue(R.reviewed(c))


class BatchTest(unittest.TestCase):
    def test_apply_decisions_and_unknown_id(self):
        payload = draft([case("a", [auto_fact()]), case("b")])
        R.apply_decisions(payload, {"a": {"action": "accept"}, "b": {"action": "clear"}}, by="h")
        self.assertEqual(R.unreviewed(payload), [])
        with self.assertRaises(ValueError):
            R.apply_decisions(payload, {"zzz": {"action": "clear"}}, by="h")

    def test_summary(self):
        payload = draft([case("a", [auto_fact()]), case("b")])
        R.apply_decisions(payload, {"a": {"action": "accept"}}, by="h")
        s = R.summary(payload)
        self.assertEqual(s["cases"], 2)
        self.assertEqual(s["unreviewed"], 1)
        self.assertEqual(s["with_gold"], 1)
        self.assertEqual(s["by_action"]["accept"], 1)


class PromoteTest(unittest.TestCase):
    def test_refuses_while_unreviewed(self):
        payload = draft([case(f"c{i}", [auto_fact()]) for i in range(50)])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                R.promote(payload, Path(tmp) / "out.json")
        self.assertIn("没复核", str(ctx.exception))

    def test_promotes_when_all_reviewed(self):
        payload = draft([case(f"c{i}", [auto_fact()]) for i in range(50)])
        R.apply_decisions(payload, {f"c{i}": {"action": "accept"} for i in range(50)}, by="human")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            result = R.promote(payload, out)
            written = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["cases"], 50)
        self.assertEqual(result["reviewers"], ["human"])
        self.assertIn("复核者：human", written["note"])
        self.assertNotIn("flags", written["cases"][0])

    def test_promote_validates_dataset_shape(self):
        """转正前跑评估集自己的校验器：source 非法、缺 keys 都会被拦。"""
        payload = draft([case(f"c{i}", [auto_fact()], source="weird") for i in range(50)])
        R.apply_decisions(payload, {f"c{i}": {"action": "accept"} for i in range(50)}, by="h")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                R.promote(payload, Path(tmp) / "out.json")
        self.assertIn("source", str(ctx.exception))

    def test_allow_partial(self):
        payload = draft([case(f"c{i}", [auto_fact()]) for i in range(50)])
        R.apply_decisions(payload, {"c0": {"action": "accept"}}, by="h")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            result = R.promote(payload, out, allow_partial=True)
        self.assertEqual(result["cases"], 50)

    def test_model_reviewer_is_flagged_in_note(self):
        payload = draft([case(f"c{i}", [auto_fact()]) for i in range(50)])
        R.apply_decisions(payload, {f"c{i}": {"action": "accept"} for i in range(50)}, by="model:claude")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            R.promote(payload, out)
            note = json.loads(out.read_text(encoding="utf-8"))["note"]
        self.assertIn("model:claude", note)
        self.assertIn("机器给自己打分", note)


if __name__ == "__main__":
    unittest.main()
