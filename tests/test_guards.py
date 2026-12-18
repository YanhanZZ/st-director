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
        predicate_guard=False,
        due_guard=False,
        object_guard=False,
        habit_guard=False,
        kind_repair=False,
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
            [fact("讨厌", "香菜", kind="user_preference")], [], "香菜我可不碰",
            **flags(subject=True),
        )
        self.assertEqual(len(kept), 1)

    def test_only_applies_to_user_kinds(self):
        kept, _, _ = apply_guards(
            [fact("设定", "他是一个骑士", kind="in_fiction")], [], "我们设定他是一个骑士",
            **flags(subject=True),
        )
        self.assertEqual(len(kept), 1)

    def test_object_guard_does_not_apply_to_fiction(self):
        """戏内设定允许指代和泛指：object 护栏只管 user_fact / user_preference。"""
        kept, _, _ = apply_guards(
            [fact("设定", "他是一个骑士", kind="in_fiction")], [], "我们设定他是一个骑士",
            **flags(object_guard=True),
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


class ObjectGuardTest(unittest.TestCase):
    def test_deictic_object_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("讨厌", "这首歌", kind="user_preference")], [], "对这首歌不感兴趣",
            **flags(object_guard=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("指代", warnings[0])

    def test_generic_object_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("喜欢", "明星", kind="user_preference")], [], "他可是我最喜欢的明星呢",
            **flags(object_guard=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("泛指", warnings[0])

    def test_question_fragment_object_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("想", "了解下这部电影是什么类型的啊？")], [], "我想先了解下这部电影是什么类型的啊？",
            **flags(object_guard=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("问话", warnings[0])

    def test_named_object_is_kept(self):
        kept, _, _ = apply_guards(
            [fact("喜欢", "周迅", kind="user_preference")], [], "我超级喜欢周迅",
            **flags(object_guard=True),
        )
        self.assertEqual(len(kept), 1)

    def test_can_be_disabled(self):
        kept, _, _ = apply_guards(
            [fact("喜欢", "明星", kind="user_preference")], [], "他可是我最喜欢的明星呢",
            **flags(),
        )
        self.assertEqual(len(kept), 1)


class PredicateGuardTest(unittest.TestCase):
    def test_long_predicate_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("说一下郭富城的信息", "郭富城")], [], "说一下郭富城的信息吧",
            **flags(predicate_guard=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("太长", warnings[0])

    def test_short_predicate_is_kept(self):
        kept, _, _ = apply_guards(
            [fact("喜欢", "手冲咖啡", kind="user_preference")], [], "我喜欢手冲咖啡",
            **flags(predicate_guard=True),
        )
        self.assertEqual(len(kept), 1)


class DueGuardTest(unittest.TestCase):
    def test_fabricated_due_is_nulled_not_dropped(self):
        _, loops, warnings = apply_guards(
            [], [loop("看谢霆锋的电影", "2026-12-08")],
            "这部电影我以后看吧，我现在更想看谢霆锋的电影。",
            **flags(due_guard=True),
        )
        self.assertEqual(len(loops), 1)
        self.assertIsNone(loops[0]["due"])
        self.assertIn("编的", warnings[0])

    def test_real_due_is_kept(self):
        _, loops, _ = apply_guards([], [loop("周五面试", "2026-12-12")], "我周五要面试", **flags(due_guard=True))
        self.assertEqual(loops[0]["due"], "2026-12-12")

    def test_vague_time_word_is_not_enough(self):
        """「以后 / 最近」这种模糊说法撑不起一个具体日期。"""
        _, loops, _ = apply_guards(
            [], [loop("考试", "2026-12-20")], "我最近在准备一个考试，还没考", **flags(due_guard=True)
        )
        self.assertIsNone(loops[0]["due"])

    def test_can_be_disabled(self):
        _, loops, _ = apply_guards(
            [], [loop("看谢霆锋的电影", "2026-12-08")], "我现在更想看谢霆锋的电影", **flags()
        )
        self.assertEqual(loops[0]["due"], "2026-12-08")


class HabitGuardTest(unittest.TestCase):
    def test_habit_is_not_a_loop(self):
        _, loops, warnings = apply_guards(
            [], [loop("周末爬山")], "我周一到周五上班，周末喜欢爬山", **flags(habit_guard=True)
        )
        self.assertEqual(loops, [])
        self.assertIn("习惯", warnings[0])

    def test_commitment_wins_over_habit_word(self):
        """「每周三要去看牙医」有承诺词，仍然是待办。"""
        _, loops, _ = apply_guards(
            [], [loop("看牙医", "2026-12-10")], "我每周三要去看牙医", **flags(habit_guard=True, due_guard=True)
        )
        self.assertEqual(len(loops), 1)

    def test_daily_routine_is_not_a_loop(self):
        _, loops, _ = apply_guards([], [loop("坐地铁")], "我每天坐地铁上班", **flags(habit_guard=True))
        self.assertEqual(loops, [])

    def test_can_be_disabled(self):
        _, loops, _ = apply_guards([], [loop("周末爬山")], "周末喜欢爬山", **flags())
        self.assertEqual(len(loops), 1)


class TransientKindTest(unittest.TestCase):
    def test_action_predicate_only_for_user_kinds(self):
        from st_director.memory.extract import _is_transient

        self.assertTrue(_is_transient("正在播放", "音乐", "user_fact"))
        self.assertFalse(_is_transient("正在调查", "失踪案", "in_fiction"))

    def test_state_object_only_for_user_kinds(self):
        from st_director.memory.extract import _is_transient

        self.assertTrue(_is_transient("工作", "比较忙", "user_fact"))
        self.assertFalse(_is_transient("剧情", "很紧张", "in_fiction"))


class KindRepairTest(unittest.TestCase):
    def test_preference_predicate_repairs_kind(self):
        kept, _, warnings = apply_guards(
            [fact("最喜欢", "家人(Live)")], [], "我最喜欢的歌是家人(Live)", **flags(kind_repair=True)
        )
        self.assertEqual(kept[0]["kind"], "user_preference")
        self.assertIn("user_preference", warnings[0])

    def test_object_is_untouched(self):
        kept, _, _ = apply_guards(
            [fact("最喜欢", "家人(Live)")], [], "我最喜欢的歌是家人(Live)", **flags(kind_repair=True)
        )
        self.assertEqual(kept[0]["object"], "家人(Live)")

    def test_non_preference_kind_unchanged(self):
        kept, _, _ = apply_guards([fact("职业", "插画师")], [], "我是插画师", **flags(kind_repair=True))
        self.assertEqual(kept[0]["kind"], "user_fact")

    def test_can_be_disabled(self):
        kept, _, _ = apply_guards([fact("最喜欢", "家人(Live)")], [], "我最喜欢的歌是家人(Live)", **flags())
        self.assertEqual(kept[0]["kind"], "user_fact")


class LongObjectTest(unittest.TestCase):
    def test_sentence_object_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("言论", "林志颖是梦想照进现实的人，执行力超强！佩服同时崇敬！")],
            [],
            "林志颖是梦想照进现实的人，执行力超强！佩服同时崇敬！",
            **flags(object_guard=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("一整句话", warnings[0])

    def test_short_object_is_kept(self):
        kept, _, _ = apply_guards(
            [fact("喜欢", "手冲咖啡", kind="user_preference")], [], "我喜欢手冲咖啡", **flags(object_guard=True)
        )
        self.assertEqual(len(kept), 1)


class ThirdPartyAttributeTest(unittest.TestCase):
    def test_attribute_predicate_without_first_person_is_dropped(self):
        kept, _, warnings = apply_guards(
            [fact("说话方式", "沉默而低调")], [], "对啊，沉默而低调，浮华散去，最入人心",
            **flags(subject=True),
        )
        self.assertEqual(kept, [])
        self.assertIn("实体属性", warnings[0])

    def test_kept_when_first_person_present(self):
        kept, _, _ = apply_guards(
            [fact("性格", "内向")], [], "我性格比较内向", **flags(subject=True)
        )
        self.assertEqual(len(kept), 1)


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


class RealWorldLeaksRegressionTest(unittest.TestCase):
    """钉住真实记忆库里抓到的 4 类伪事实（问句取值 / 疑问谓词 / 提问陈述 / 系统日期泄漏）。"""

    def test_blocks_four_real_world_leaked_facts(self):
        cases = [
            (
                "你一般几点钟睡觉？",
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "睡觉时间",
                    "object": "几点钟",
                    "statement": "用户一般几点钟睡觉",
                },
            ),
            (
                "你还记得我养的那只狗吗？",
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "是否记得",
                    "object": "养的那只狗",
                    "statement": "用户记得养的那只狗",
                },
            ),
            (
                "明天会下雨吗？",
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "是否下雨",
                    "object": "明天",
                    "statement": "用户问明天是否会下雨",
                },
            ),
            (
                "今天天气不错",
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "时间",
                    "object": "2026-12-08",
                    "statement": "用户今天是2026-12-08",
                },
            ),
        ]
        for user_text, item in cases:
            kept, _, warns = apply_guards([item], [], user_text)
            self.assertEqual(kept, [], msg=f"应拦截真实伪事实：{user_text} -> {item}")
            self.assertTrue(warns)

    def test_preserves_valid_declarative_boolean_and_explicit_dates(self):
        # 陈述句里的「是否讨厌」（如 chg_03「我其实不讨厌香菜」）不能被误杀
        kept1, _, _ = apply_guards(
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "是否讨厌",
                    "object": "香菜",
                    "statement": "用户不讨厌香菜",
                }
            ],
            [],
            "我其实不讨厌香菜",
        )
        self.assertEqual(len(kept1), 1)

        # 用户自己说出具体生日日期不能被误杀
        kept2, _, _ = apply_guards(
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "生日",
                    "object": "1998-05-01",
                    "statement": "用户生日是1998-05-01",
                }
            ],
            [],
            "我的生日是 1998-05-01",
        )
        self.assertEqual(len(kept2), 1)

        # 含「哪」字的片名不能被误杀
        kept3, _, _ = apply_guards(
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "喜欢",
                    "object": "哪吒",
                    "statement": "用户喜欢哪吒",
                }
            ],
            [],
            "我很喜欢看哪吒",
        )
        self.assertEqual(len(kept3), 1)


if __name__ == "__main__":
    unittest.main()
