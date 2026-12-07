"""外部数据集转换器的单元测试：不碰真实数据集，用合成的 DuRecDial 形状样本。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director.eval import import_external as E


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return path


USER_FIRST = {
    "goal": "[1] 问 天气-->[2] 美食 推荐 ( 烤鱼 )-->[3] 再见",
    "user_profile": {"姓名": "胡超宇", "性别": "男", "居住地": "九江", "同意 的 美食": "烤鱼", "拒绝": ["电影"]},
    "conversation": [
        "[1] 今天天气 咋样 ？",
        "九江 今天 晴 , 最高 气温 27 度 。",
        "真棒 ， 知道 的 真 详细 。",
        "[2] 这样 的 天气 来 一份 烤鱼 岂 不美哉 。",
        "呦 呵 ， 来 我 的 最爱 烤鱼 你 都 知道 ？",
        "是 的 ， 关键 这道 热菜 ， 吃 完 心里 也 暖暖的 。",
        "我 叫 胡超宇 ， 住 在 九江 。",
        "记 住 了 。",
    ],
    "goal_type_list": ["问 天气"] * 8,
    "goal_topic_list": ["问 天气"] * 8,
    "knowledge": [[] for _ in range(8)],
    "situation": "",
}

AGENT_FIRST = {
    "goal": "[1] 寒暄-->[2] 问 User 姓名-->[3] 再见",
    "user_profile": {"姓名": "任晓倩", "性别": "女"},
    "conversation": [
        "[1] 你好 啊",
        "你好 ！",
        "近来 生活 怎么样 啊",
        "最近 学习 挺 轻松 的 。",
        "[2] 对 了 ， 你 叫 什么 啊",
        "任晓倩 。",
        "你 是 男士 还是 女士 呢",
        "肯定 女 的 咯 。",
    ],
    "goal_type_list": ["寒暄"] * 8,
    "goal_topic_list": ["寒暄"] * 8,
    "knowledge": [[] for _ in range(8)],
    "situation": "",
}


class DetokenizeTest(unittest.TestCase):
    def test_removes_spaces_between_chinese(self):
        self.assertEqual(E._detokenize("今天天气 咋样 ？"), "今天天气咋样？")

    def test_keeps_space_between_latin(self):
        self.assertEqual(E._detokenize("iPhone 15 Pro"), "iPhone 15 Pro")

    def test_drops_space_between_chinese_and_latin(self):
        # 中文和英文之间的空格也删掉：分词痕迹，对抽取器没影响
        self.assertEqual(E._detokenize("我喜欢 iPhone 15"), "我喜欢iPhone 15")

    def test_strips_goal_marker(self):
        self.assertEqual(E._strip_goal_marker("[2] 对 了 ， 你 叫 什么 啊"), "对 了 ， 你 叫 什么 啊")
        self.assertEqual(E._strip_goal_marker("没有标记"), "没有标记")


class PairingTest(unittest.TestCase):
    def test_user_first(self):
        pairs, order = E.durecdial_pairs(USER_FIRST)
        self.assertEqual(order, "user_first")
        self.assertEqual(pairs[0][0], "今天天气咋样？")
        self.assertEqual(pairs[0][1], "九江今天晴,最高气温27度。")
        self.assertEqual(len(pairs), 4)

    def test_agent_first_when_goal_is_greeting(self):
        pairs, order = E.durecdial_pairs(AGENT_FIRST)
        self.assertEqual(order, "agent_first")
        # 推荐方先开口，所以用户是奇数位：第一句「你好！」才是用户说的
        self.assertEqual(pairs[0][0], "你好！")
        self.assertEqual(pairs[1][0], "最近学习挺轻松的。")
        self.assertEqual(pairs[2][0], "任晓倩。")

    def test_last_user_turn_without_reply(self):
        record = dict(USER_FIRST, conversation=USER_FIRST["conversation"][:1])
        pairs, _ = E.durecdial_pairs(record)
        self.assertEqual(pairs[-1][1], "")


class ProfileTest(unittest.TestCase):
    def test_slot_to_kind(self):
        facts = E.durecdial_profile_facts(USER_FIRST["user_profile"])
        by_slot = {f["slot"]: f for f in facts}
        self.assertEqual(by_slot["姓名"]["kind"], "user_fact")
        self.assertEqual(by_slot["同意 的 美食"]["kind"], "user_preference")
        self.assertEqual(by_slot["拒绝"]["kind"], "user_preference")
        self.assertEqual(by_slot["拒绝"]["predicate"], "拒绝")

    def test_list_values_become_multiple_facts(self):
        facts = E.durecdial_profile_facts({"拒绝": ["电影", "恐怖片"]})
        self.assertEqual([f["object"] for f in facts], ["电影", "恐怖片"])

    def test_empty_profile(self):
        self.assertEqual(E.durecdial_profile_facts({}), [])


class GoldDraftTest(unittest.TestCase):
    def test_asserted_gold_is_kept(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        case = next(c for c in cases if c["user"] == "我叫胡超宇，住在九江。")
        self.assertEqual({f["object"] for f in case["facts"]}, {"胡超宇", "九江"})
        self.assertNotIn("gold_from_question", case["flags"])

    def test_question_hit_is_flagged_not_trusted(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        case = next(c for c in cases if "最爱烤鱼" in c["user"])
        self.assertTrue(case["facts"])
        self.assertIn("gold_from_question", case["flags"])

    def test_no_gold_when_profile_not_in_turn(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        case = next(c for c in cases if c["user"] == "真棒，知道的真详细。")
        self.assertEqual(case["facts"], [])
        self.assertIn("profile_not_in_turn", case["flags"])

    def test_turn_without_reply_is_skipped(self):
        record = dict(USER_FIRST, conversation=USER_FIRST["conversation"][:1])
        cases = E.import_durecdial_from_records([record])
        self.assertEqual(cases, [])

    def test_source_and_dataset_fields(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        self.assertTrue(all(c["source"] == "external" for c in cases))
        self.assertTrue(all(c["dataset"] == "durecdial" for c in cases))
        self.assertTrue(all(f["review"] == "pending" for c in cases for f in c["facts"]))


class SampleTest(unittest.TestCase):
    def test_stratified_and_reproducible(self):
        cases = E.import_durecdial_from_records([USER_FIRST] * 5 + [AGENT_FIRST] * 5)
        first = E.sample_cases(cases, 10, positives_ratio=0.4, seed=7)
        second = E.sample_cases(cases, 10, positives_ratio=0.4, seed=7)
        self.assertEqual([c["id"] for c in first], [c["id"] for c in second])
        positives = [c for c in first if c["facts"] and "gold_from_question" not in c["flags"]]
        self.assertTrue(positives)
        self.assertTrue(len(first) <= 10)

    def test_zero_returns_all(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        self.assertEqual(len(E.sample_cases(cases, 0)), len(cases))


class WriteDraftTest(unittest.TestCase):
    def test_refuses_to_write_official_fixture(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / E.OFFICIAL_FIXTURE_NAME
            with self.assertRaises(ValueError):
                E.write_draft(cases, target)
            E.write_draft(cases, target, force=True)
            self.assertTrue(target.is_file())

    def test_draft_note_warns_about_auto_gold(self):
        cases = E.import_durecdial_from_records([USER_FIRST])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "draft.json"
            E.write_draft(cases, target)
            payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertIn("自动起草", payload["note"])
        self.assertEqual(payload["cases"][0]["source"], "external")


class GenericMappingTest(unittest.TestCase):
    def test_role_based_turns(self):
        record = {
            "dialogue": [
                {"role": "user", "text": "我是插画师"},
                {"role": "assistant", "text": "记住了"},
                {"role": "user", "text": "我住在杭州"},
                {"role": "assistant", "text": "好的"},
            ],
            "user_profile": [{"slot": "职业", "value": "插画师"}, {"slot": "城市", "value": "杭州"}],
        }
        mapping = dict(
            E.DEFAULT_MAPPING,
            role_field="role",
            text_field="text",
            profile_is_pairs=True,
            profile_slot_field="slot",
            profile_value_field="value",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jsonl(Path(tmp) / "d.jsonl", [record])
            cases = E.import_cases(path, mapping)
        self.assertEqual([c["user"] for c in cases], ["我是插画师", "我住在杭州"])
        self.assertEqual({f["object"] for f in cases[0]["facts"]}, {"插画师"})

    def test_field_based_turns(self):
        record = {"user": ["我喜欢咖啡"], "assistant": ["手冲很香"], "user_profile": ["喜欢咖啡"]}
        mapping = dict(E.DEFAULT_MAPPING, utterances_path="", user_field="user", assistant_field="assistant")
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jsonl(Path(tmp) / "d.jsonl", [record])
            cases = E.import_cases(path, mapping)
        self.assertEqual(cases[0]["user"], "我喜欢咖啡")
        self.assertEqual(cases[0]["assistant"], "手冲很香")

    def test_bad_records_path_raises_with_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jsonl(Path(tmp) / "d.jsonl", [{"a": 1}])
            with self.assertRaises(ValueError) as ctx:
                E.import_cases(path, dict(E.DEFAULT_MAPPING, records_path="nope"))
        self.assertIn("--inspect", str(ctx.exception))

    def test_inspect_prints_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jsonl(Path(tmp) / "d.jsonl", [USER_FIRST])
            text = E.inspect(path)
        self.assertIn("user_profile", text)
        self.assertIn("conversation", text)


if __name__ == "__main__":
    unittest.main()
