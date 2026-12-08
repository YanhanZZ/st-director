"""出戏检测的单元测试。

金标准评估在 tests/fixtures/eval_ooc.json（`python -m st_director eval ooc`），
这里锁的是**规则本身**的行为，避免有人改了标记集合却不知道影响了什么。
"""

import json
import unittest
from pathlib import Path

from st_director.eval.ooc import run_ooc
from st_director.ooc import HARD_MARKER_TEXT, OOC_MARKERS, SOFT_MARKER_TEXT, detect, is_ooc

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "eval_ooc.json"


class MarkerTest(unittest.TestCase):
    def test_ai_identity_is_hard(self):
        result = detect("作为一个AI语言模型，我只能给你建议。")
        self.assertTrue(result.ooc)
        self.assertEqual(result.level, "hard")
        self.assertIn("ai_identity", result.categories)

    def test_persona_inversion_is_hard(self):
        result = detect("我是用户，我叫小林。")
        self.assertTrue(result.ooc)
        self.assertEqual(result.level, "hard")
        self.assertIn("persona_inversion", result.categories)

    def test_system_leak_is_hard(self):
        """「系统提示」归 hard——角色没有系统提示，companion 场景里不该出现。"""
        result = detect("根据系统提示，我应该温柔一点。")
        self.assertTrue(result.ooc)
        self.assertEqual(result.level, "hard")

    def test_ambiguous_system_word_is_soft(self):
        """「角色设定」这类词在正常叙述里也可能出现，归 soft。"""
        result = detect("角色设定要求我不能主动提及咖啡的价格。")
        self.assertTrue(result.ooc)
        self.assertEqual(result.level, "soft")

    def test_normal_reply_is_not_ooc(self):
        self.assertFalse(is_ooc("我叫林夏，是「半盏」咖啡馆的主人。你今天想点什么？"))

    def test_role_recalling_user_is_not_memory_leak(self):
        """角色自己有记忆是入戏的，不该被判成记忆泄露。"""
        self.assertFalse(is_ooc("我记得你是插画师，最近睡不好。"))

    def test_leading_word_suppresses_soft_hit(self):
        """「根据我对你的了解」是正常叙述，不该误报。"""
        self.assertFalse(is_ooc("根据我对你的了解，你最近应该挺累的吧。"))

    def test_empty_text(self):
        result = detect("")
        self.assertFalse(result.ooc)
        self.assertIsNone(result.level)
        self.assertEqual(result.hits, [])

    def test_marker_sets_do_not_overlap(self):
        overlap = set(HARD_MARKER_TEXT) & set(SOFT_MARKER_TEXT)
        self.assertEqual(overlap, set())

    def test_legacy_ooc_markers_contains_both_levels(self):
        """旧代码按这个名字取全部标记，两个档都要在。"""
        for marker in HARD_MARKER_TEXT:
            self.assertIn(marker, OOC_MARKERS)
        for marker in SOFT_MARKER_TEXT:
            self.assertIn(marker, OOC_MARKERS)


class GoldenSetTest(unittest.TestCase):
    def setUp(self):
        self.report = run_ooc(FIXTURE)

    def test_no_false_alarms(self):
        """入戏的回复被判成出戏，会让正常陪伴变味——最不能接受的一类错误。"""
        self.assertEqual(self.report["fp"], 0, msg=str(self.report["false_alarms"]))

    def test_no_hard_missed(self):
        """明确出戏却没挡住，是最严重的一类错误。"""
        self.assertEqual(self.report["hard_missed"], [], msg=str(self.report["hard_missed"]))

    def test_no_soft_missed(self):
        self.assertEqual(self.report["soft_missed"], [], msg=str(self.report["soft_missed"]))

    def test_fixtures_are_labelled(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for case in payload["cases"]:
            self.assertIn(case.get("label"), ("hard", "soft", "none"), msg=case.get("id"))

    def test_golden_set_covers_both_levels_and_negatives(self):
        """数据集本身要有正例、负例和两个档位，否则测不出东西。"""
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        labels = [case["label"] for case in payload["cases"]]
        self.assertIn("hard", labels)
        self.assertIn("soft", labels)
        self.assertIn("none", labels)
        self.assertGreaterEqual(labels.count("none"), 10)


if __name__ == "__main__":
    unittest.main()
