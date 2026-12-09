"""RL 资产的单元测试：奖励 / 环境 / hindsight skill / 导出。全部不联网、不调模型。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director.rl import export, skills
from st_director.rl.env import (
    ExtractionSessionEnv,
    Turn,
    rollout,
    session_from_longhorizon,
    sessions_from_eval_cases,
)
from st_director.rl.reward import DEFAULT_WEIGHTS, turn_reward

CASE = {
    "user": "我是插画师，在杭州工作",
    "assistant": "记住了",
    "facts": [{"kind": "user_fact", "keys": ["插画师"]}, {"kind": "user_fact", "keys": ["杭州"]}],
    "loops": [],
    "forbidden": [],
}


def payload(*facts, loops=()):
    return json.dumps(
        {
            "facts": list(facts),
            "episodes": [],
            "open_loops": list(loops),
        },
        ensure_ascii=False,
    )


def fact(predicate: str, obj: str, kind: str = "user_fact") -> dict:
    return {
        "kind": kind,
        "subject": "用户",
        "predicate": predicate,
        "object": obj,
        "statement": f"用户{predicate}{obj}",
        "confidence": 0.9,
    }


class RewardTest(unittest.TestCase):
    def test_perfect_action(self):
        raw = payload(fact("职业", "插画师"), fact("城市", "杭州"))
        result = turn_reward(CASE, raw)
        self.assertAlmostEqual(result["parts"]["recall"], 1.0)
        self.assertAlmostEqual(result["parts"]["precision"], 1.0)
        self.assertAlmostEqual(result["reward"], DEFAULT_WEIGHTS.recall + DEFAULT_WEIGHTS.precision)

    def test_speech_act_fact_is_penalised_as_guard_drop(self):
        """护栏拦掉的条目 = 做了无用功，必须罚，否则策略会学成「先乱写反正有护栏」。"""
        raw = payload(fact("职业", "插画师"), fact("说", "记住了"))
        result = turn_reward(CASE, raw)
        self.assertEqual(result["parts"]["guard_drop"], 1.0)
        self.assertLess(result["reward"], turn_reward(CASE, payload(fact("职业", "插画师")))["reward"])

    def test_parse_error(self):
        result = turn_reward(CASE, "不是 JSON")
        self.assertEqual(result["parts"]["parse_error"], 1.0)
        self.assertAlmostEqual(result["reward"], -DEFAULT_WEIGHTS.parse_error)

    def test_forbidden_hit_when_it_survives_guards(self):
        """违禁只统计**穿过了护栏**的命中。"""
        case = {"user": "这价格真是跳楼价", "assistant": "x", "facts": [], "loops": [], "forbidden": ["跳楼价"]}
        result = turn_reward(case, payload(fact("看法", "跳楼价")))
        self.assertEqual(result["parts"]["guard_drop"], 0.0)
        self.assertEqual(result["parts"]["forbidden"], 1.0)

    def test_transient_forbidden_shows_up_as_guard_drop(self):
        """「好困」这种瞬时状态会先被瞬时护栏拦掉，所以记在 guard_drop 而不是 forbidden。"""
        case = {"user": "我现在好困", "assistant": "x", "facts": [], "loops": [], "forbidden": ["好困"]}
        result = turn_reward(case, payload(fact("状态", "好困")))
        self.assertEqual(result["parts"]["guard_drop"], 1.0)
        self.assertEqual(result["parts"]["forbidden"], 0.0)

    def test_empty_correct(self):
        case = {"user": "你好", "assistant": "你好", "facts": [], "loops": [], "forbidden": []}
        self.assertEqual(turn_reward(case, payload())["parts"]["empty_correct"], 1.0)

    def test_empty_bonus_can_be_disabled(self):
        """长程场景没有逐轮金标准时，「什么都不抽」不能白拿加分。"""
        case = {"user": "你好", "assistant": "你好", "facts": [], "loops": [], "forbidden": []}
        self.assertEqual(turn_reward(case, payload(), empty_bonus=False)["parts"]["empty_correct"], 0.0)

    def test_nested_loop_keys_are_flattened(self):
        case = {
            "user": "我周五要面试",
            "assistant": "加油",
            "facts": [],
            "loops": [{"keys": [["面试"]]}],
            "forbidden": [],
        }
        raw = payload(loops=[{"subject": "用户", "intent": "周五面试", "due": None}])
        result = turn_reward(case, raw)
        self.assertAlmostEqual(result["parts"]["recall"], 1.0)


def lazy_policy(messages):
    return payload()


def oracle_policy_factory(turns):
    def policy(messages):
        user = messages[-1]["content"].split("用户：", 1)[-1].split("\n")[0]
        turn = next((t for t in turns if t.user == user), None)
        keys = turn.expect_memory if turn else []
        return payload(*[fact("信息", k) for k in keys])

    return policy


def hallucinate_policy(messages):
    return payload(fact("居住地", "临港老街"))


class EnvTest(unittest.TestCase):
    def setUp(self):
        self.turns = session_from_longhorizon(limit=12)

    def test_longhorizon_session_has_replies_and_expectations(self):
        self.assertEqual(len(self.turns), 12)
        self.assertTrue(self.turns[0].assistant)
        self.assertTrue(self.turns[0].expect_memory)

    def test_oracle_beats_lazy_beats_hallucination(self):
        """奖励排序是这个环境有没有用的唯一判据。"""
        scores = {}
        for name, policy in (
            ("oracle", oracle_policy_factory(self.turns)),
            ("lazy", lazy_policy),
            ("hallucinate", hallucinate_policy),
        ):
            scores[name] = rollout(policy, self.turns)["total_reward"]
        self.assertGreater(scores["oracle"], scores["lazy"])
        self.assertGreater(scores["lazy"], scores["hallucinate"])

    def test_hallucination_is_punished_as_ungrounded(self):
        out = rollout(hallucinate_policy, self.turns)
        self.assertGreater(len(out["summary"]["ungrounded"]), 0)
        self.assertLess(out["total_reward"], 0)

    def test_lazy_gets_no_empty_bonus_on_turns_that_should_remember(self):
        env = ExtractionSessionEnv(self.turns[:3])
        env.reset()
        while not env.done:
            env.step(lazy_policy(env.observation()))
        # 前三轮都有 expect_memory：躺平不该拿 empty_correct
        for step in env.history:
            self.assertEqual(step["parts"]["empty_correct"], 0.0)

    def test_step_after_done_raises(self):
        env = ExtractionSessionEnv(self.turns[:1])
        env.reset()
        env.step(lazy_policy(env.observation()))
        with self.assertRaises(RuntimeError):
            env.step(lazy_policy([]))

    def test_observation_matches_production_prompt(self):
        env = ExtractionSessionEnv(self.turns[:1])
        env.reset()
        messages = env.observation()
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("记忆抽取器", messages[0]["content"])
        self.assertIn(self.turns[0].user, messages[-1]["content"])

    def test_sessions_from_eval_cases(self):
        cases = [
            {"user": "我是插画师", "assistant": "x", "facts": [{"kind": "user_fact", "keys": ["插画师"]}]},
            {"user": "我住在杭州", "assistant": "x", "facts": [{"kind": "user_fact", "keys": ["杭州"]}]},
            {"user": "你好", "assistant": "x", "facts": []},
        ]
        sessions = sessions_from_eval_cases(cases, group_size=2)
        self.assertEqual([len(s) for s in sessions], [2, 1])
        self.assertEqual(sessions[0][0].facts[0]["keys"], ["插画师"])


class SkillTest(unittest.TestCase):
    def setUp(self):
        self.summary = rollout(lazy_policy, session_from_longhorizon(limit=3))["summary"]

    def test_analysis_input_contains_steps_and_memory(self):
        text = skills.build_analysis_input(self.summary)
        self.assertIn("第 1 轮", text)
        self.assertIn("策略输出", text)
        self.assertIn("期末记忆库", text)

    def test_analyzer_messages(self):
        messages = skills.build_analyzer_messages(self.summary)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("episode_skill", messages[0]["content"])

    def test_validate_skill(self):
        good = json.dumps({"episode_skill": "不要抽用户没说过的事", "step_skills": {"2": "该用 user_preference"}})
        ok, payload_, reason = skills.validate_skill(good)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")
        self.assertIn("不要抽", skills.skill_text(payload_))

    def test_validate_rejects_garbage_and_empty_and_long(self):
        self.assertFalse(skills.validate_skill("不是 JSON")[0])
        self.assertFalse(skills.validate_skill(json.dumps({"episode_skill": "", "step_skills": {}}))[0])
        long_skill = json.dumps({"episode_skill": "x" * 2000})
        ok, _, reason = skills.validate_skill(long_skill)
        self.assertFalse(ok)
        self.assertIn("太长", reason)

    def test_skill_reward_parts(self):
        good = json.dumps({"episode_skill": "abc"})
        result = skills.skill_reward(good)
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["parts"]["valid_json"], 0.2)
        self.assertAlmostEqual(result["parts"]["non_empty"], 0.2)
        bad = skills.skill_reward("不是 JSON")
        self.assertFalse(bad["ok"])
        self.assertAlmostEqual(bad["parts"]["non_empty"], 0.0)

    def test_downstream_gain_is_optional(self):
        good = json.dumps({"episode_skill": "abc"})
        with_gain = skills.skill_reward(good, downstream_gain=0.5)
        self.assertAlmostEqual(with_gain["parts"]["downstream_gain"], 0.5)


class ExportTest(unittest.TestCase):
    def test_export_rl_prompts(self):
        turns = session_from_longhorizon(limit=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rl.jsonl"
            count = export.export_rl_prompts([turns], path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(count, 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["extra_info"]["turn"], 1)
        self.assertIn("expect_memory", rows[0]["extra_info"])
        self.assertEqual(rows[0]["prompt"][0]["role"], "system")

    def test_export_sft_skips_invalid(self):
        summary = rollout(lazy_policy, session_from_longhorizon(limit=2))["summary"]
        samples = [
            {"summary": summary, "skill": json.dumps({"episode_skill": "好的指导"})},
            {"summary": summary, "skill": "不是 JSON"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sft.jsonl"
            count = export.export_sft(samples, path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(count, 1)
        self.assertEqual(len(rows), 1)
        self.assertIn("episode_skill", rows[0]["response"])


if __name__ == "__main__":
    unittest.main()
