"""抽取护栏的单元测试：可追溯 / 言语行为 / 主体必须是用户。"""

from __future__ import annotations

import unittest

from st_director.memory.guards import (
    EXAMPLE_TOKENS,
    FIRST_PERSON,
    SPEECH_ACT_PREDICATES,
    apply_guards,
    grounded,
    has_trace,
    normalize,
)

def flags(**overrides) -> dict:
    """默认全关，再按需打开某一条——这样每条护栏是被单独测的。"""
    base = dict(
        grounding=False,
        grounding_facts=False,
        grounding_loops=False,
        example_leak=False,
        speech_act=False,
        subject=False,
    )
    base.update(overrides)
    return base


def fact(predicate: str, obj: str, kind: str = "user_fact") -> dict:
    return {
        "kind": kind,
        "subject": "用户",
        "predicate": predicate,
        "object": obj,
        "statement": f"用户{predicate}{obj}",
        "confidence": 0.9,
    }


def loop(intent: str, due: str | None = None) -> dict:
    return {"subject": "用户", "intent": intent, "due": due}


class GroundedTest(unittest.TestCase):
    def test_substring(self):
        self.assertTrue(grounded("插画师", "我是插画师，在杭州"))

    def test_ignores_punctuation_and_spaces(self):
        self.assertTrue(grounded("周五面试", "我 周五 要 面试 ！"))

    def test_tolerates_rewrite(self):
        # 「周五面试」对「我周五要面试」：二元组 2/3
        self.assertTrue(grounded("周五面试", "我周五要面试"))

    def test_rejects_unrelated(self):
        self.assertFalse(grounded("周五面试", "好啊，他可是我最喜欢的明星呢"))

    def test_empty_is_not_grounded(self):
        self.assertFalse(grounded("", "随便什么"))
        self.assertFalse(grounded("插画师", ""))

    def test_normalize(self):
        self.assertEqual(normalize(" 周五 ， 面试 ！"), "周五面试")


class SpeechActTest(unittest.TestCase):
    def test_speech_act_predicates_are_dropped(self):
        facts = [fact("说", "谢谢你"), fact("陈述", "他很红"), fact("知道", "他入围过")]
        kept, _, warnings = apply_guards(facts, [], "谢谢你，你真聪明", **flags(speech_act=True))
        self.assertEqual(kept, [])
        self.assertEqual(len(warnings), 3)

    def test_real_predicate_survives(self):
        kept, _, _ = apply_guards([fact("职业", "插画师")], [], "我是插画师", **flags(speech_act=True))
        self.assertEqual(len(kept), 1)

    def test_can_be_disabled(self):
        kept, _, _ = apply_guards([fact("说", "谢谢你")], [], "谢谢你", **flags())
        self.assertEqual(len(kept), 1)

    def test_blacklist_has_no_duplicates_after_normalize(self):
        self.assertEqual(len({normalize(p) for p in SPEECH_ACT_PREDICATES}), len(SPEECH_ACT_PREDICATES))


class SubjectTest(unittest.TestCase):
    def test_third_party_without_first_person_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("获得奖项", "第3届最佳新锐演员")], [], "是呀，他还是第3届最佳新锐演员哦",
            **flags(subject=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("第三方", warnings[0])

    def test_family_fact_with_first_person_is_kept(self):
        """「我和我妈一起住，她退休了」——她是我妈，说的是我家的事，不是第三方。"""
        kept, _, _ = apply_guards([fact("家人", "退休")], [], "我和我妈一起住，她退休了", **flags(subject=True))
        self.assertEqual(len(kept), 1)

    def test_omitted_subject_is_kept(self):
        """中文常省主语：「上周的面试已经结束了」没有「我」，但说的是用户自己。"""
        kept, _, _ = apply_guards([fact("经历", "面试")], [], "上周的面试已经结束了", **flags(subject=True))
        self.assertEqual(len(kept), 1)

    def test_preference_without_first_person_is_kept(self):
        kept, _, _ = apply_guards(
            [fact("不喜欢", "这首歌", kind="user_preference")], [], "对这首歌不感兴趣，不好意思哈",
            **flags(subject=True),
        )
        self.assertEqual(len(kept), 1)

    def test_only_applies_to_user_kinds(self):
        kept, _, _ = apply_guards(
            [fact("设定", "他是一个骑士", kind="in_fiction")], [], "我们设定他是一个骑士",
            **flags(subject=True),
        )
        self.assertEqual(len(kept), 1)

    def test_can_be_disabled(self):
        kept, _, _ = apply_guards(
            [fact("获得奖项", "第3届最佳新锐演员")], [], "是呀，他还是第3届最佳新锐演员哦", **flags()
        )
        self.assertEqual(len(kept), 1)

    def test_first_person_markers(self):
        self.assertIn("我", FIRST_PERSON)


class GroundingGuardTest(unittest.TestCase):
    def test_ungrounded_fact_is_dropped_when_enabled(self):
        kept, _, warnings = apply_guards(
            [fact("职业", "厨师")], [], "今天天气不错", **flags(grounding=True, grounding_facts=True)
        )
        self.assertEqual(kept, [])
        self.assertIn("内容痕迹", warnings[0])

    def test_fact_grounding_is_off_by_default(self):
        """默认不开：它会误杀同义词（「母亲」对「我妈」），实测召回 0.79 -> 0.73。

        用「厨师」而不是「插画师」：后者是提示词例子里的词，会被 example_leak 拦掉，
        测的就不是事实痕迹检查了。
        """
        kept, _, _ = apply_guards([fact("职业", "厨师")], [], "今天天气不错")
        self.assertEqual(len(kept), 1)

    def test_has_trace_tolerates_category_words(self):
        self.assertTrue(has_trace(fact("养了一只猫", "宠物"), "我是插画师，住在杭州，养了一只猫"))
        self.assertFalse(has_trace(fact("职业", "插画师"), "今天天气不错"))

    def test_leaked_example_loop_is_dropped(self):
        """提示词例子里有「周五面试」，无关轮次会被模型照抄出来。"""
        _, loops, warnings = apply_guards(
            [], [loop("周五面试", "2026-12-12")], "好啊，他可是我最喜欢的明星呢",
            **flags(grounding=True, grounding_loops=True),
        )
        self.assertEqual(loops, [])
        self.assertIn("找不到依据", warnings[0])

    def test_real_loop_is_kept(self):
        _, loops, _ = apply_guards(
            [], [loop("周五面试", "2026-12-12")], "我周五要面试",
            **flags(grounding=True, grounding_loops=True),
        )
        self.assertEqual(len(loops), 1)

    def test_real_loop_with_example_word_is_kept(self):
        """「我周五有个面试」里的「面试」是例子词，但意图整体有依据，不能当泄漏。"""
        _, loops, _ = apply_guards([], [loop("周五面试")], "我周五有个面试")
        self.assertEqual(len(loops), 1)

    def test_can_be_disabled(self):
        _, loops, _ = apply_guards([], [loop("周五面试")], "今天天气不错", **flags())
        self.assertEqual(len(loops), 1)

    def test_does_not_mutate_inputs(self):
        facts = [fact("职业", "插画师")]
        loops = [loop("周五面试")]
        apply_guards(facts, loops, "今天天气不错", grounding=True, grounding_facts=True)
        self.assertEqual(facts[0]["object"], "插画师")
        self.assertEqual(loops[0]["intent"], "周五面试")


class ExampleLeakTest(unittest.TestCase):
    def test_fact_copying_example_is_dropped(self):
        kept, _, warnings = apply_guards([fact("职业", "插画师")], [], "今天天气不错")
        self.assertEqual(kept, [])
        self.assertIn("照抄", warnings[0])

    def test_fact_mentioning_example_in_text_is_kept(self):
        kept, _, _ = apply_guards([fact("职业", "插画师")], [], "我是插画师")
        self.assertEqual(len(kept), 1)

    def test_leaked_loop_is_dropped(self):
        _, loops, warnings = apply_guards([], [loop("周五面试", "2026-12-12")], "好啊，他可是我最喜欢的明星呢")
        self.assertEqual(loops, [])
        self.assertIn("照抄", warnings[0])

    def test_example_tokens_stay_in_sync_with_prompt(self):
        """EXAMPLE_TOKENS 是照抄提示词例子来的：提示词改了、词表没改，这条测试会红。"""
        from st_director.memory.extract import INSTRUCTION

        for token in EXAMPLE_TOKENS:
            self.assertIn(token, INSTRUCTION, f"提示词里已经没有「{token}」，把它从 EXAMPLE_TOKENS 删掉")


class CombinedTest(unittest.TestCase):
    def test_all_three_guards_together(self):
        facts = [
            fact("说", "谢谢你"),                       # 言语行为
            fact("职业", "插画师"),                      # 无依据
            fact("获得奖项", "第3届最佳新锐演员"),        # 第三方
            fact("年龄", "27岁"),                        # 保留
        ]
        kept, loops, warnings = apply_guards(
            facts, [loop("周五面试")], "我今年刚好27岁呢。",
            **flags(
                grounding=True, grounding_facts=True, grounding_loops=True,
                example_leak=True, speech_act=True, subject=True,
            ),
        )
        self.assertEqual([f["object"] for f in kept], ["27岁"])
        self.assertEqual(loops, [])
        self.assertEqual(len(warnings), 4)


if __name__ == "__main__":
    unittest.main()
