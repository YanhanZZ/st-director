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


class CollectTest(unittest.TestCase):
    """采集器：用 stub actor / analyzer，不联网。"""

    def setUp(self):
        from st_director.rl import collect

        self.collect = collect

    def test_build_sessions_chunks_longhorizon(self):
        sessions = self.collect.build_sessions(longhorizon_chunk=8, include_eval_cases=False)
        self.assertTrue(sessions)
        self.assertTrue(all(len(s) <= 8 for s in sessions))
        self.assertTrue(all(len(s) >= 2 for s in sessions))

    def test_build_sessions_includes_eval_cases(self):
        sessions = self.collect.build_sessions(longhorizon_chunk=40, include_eval_cases=True, group_size=8)
        # 40 轮长程 = 1 段 + 评估用例分组
        self.assertGreater(len(sessions), 1)

    def test_collect_produces_samples_and_stats(self):
        turns = session_from_longhorizon(limit=3)

        def actor(messages):
            return payload()

        def analyzer(messages):
            return json.dumps({"episode_skill": "不要抽用户没说过的事", "step_skills": {}}, ensure_ascii=False)

        result = self.collect.collect(
            None, sessions=[turns], rollouts=2, actor=actor, analyzer=analyzer
        )
        self.assertEqual(result["stats"]["trajectories"], 2)
        self.assertEqual(result["stats"]["skills_valid"], 2)
        self.assertEqual(len(result["samples"]), 2)
        self.assertIn("episode_skill", result["samples"][0]["payload"])

    def test_collect_records_invalid_skills(self):
        turns = session_from_longhorizon(limit=2)
        result = self.collect.collect(
            None,
            sessions=[turns],
            rollouts=1,
            actor=lambda m: payload(),
            analyzer=lambda m: "完全不是 JSON",
        )
        self.assertEqual(result["stats"]["skills_valid"], 0)
        self.assertEqual(result["stats"]["skills_invalid"], 1)
        self.assertTrue(any("JSON" in key for key in (result["stats"]["invalid_reasons"] or {})))

    def test_collect_reports_progress(self):
        turns = session_from_longhorizon(limit=2)
        seen = []
        self.collect.collect(
            None,
            sessions=[turns],
            rollouts=1,
            actor=lambda m: payload(),
            analyzer=lambda m: json.dumps({"episode_skill": "x"}),
            on_progress=seen.append,
        )
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0]["skill_ok"])

    def test_write_trajectories(self):
        turns = session_from_longhorizon(limit=2)
        result = self.collect.collect(
            None,
            sessions=[turns],
            rollouts=1,
            actor=lambda m: payload(),
            analyzer=lambda m: json.dumps({"episode_skill": "x"}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traj.jsonl"
            count = self.collect.write_trajectories(result["trajectories"], path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(count, 1)
        self.assertIn("steps", rows[0])
        self.assertIn("total_reward", rows[0])


class SkillQualityGateTest(unittest.TestCase):
    """质量闸门：格式合法但内容不合格的 skill 也要拦下来。

    第一版只查格式，结果 1.7B 把同一条建议抄了 8 遍、还写了轨迹里不存在的通用建议。
    """

    SUMMARY = {
        "steps": [
            {"index": 1, "parts": {"guard_drop": 0.0}, "capture": 1.0},
            {"index": 2, "parts": {"guard_drop": 1.0}, "capture": 0.0},
        ]
    }

    def test_turns_with_issues(self):
        self.assertEqual(skills.turns_with_issues(self.SUMMARY), {"2"})

    def test_duplicate_step_skills_rejected(self):
        raw = json.dumps({"episode_skill": "x", "step_skills": {"1": "同一句", "2": "同一句"}}, ensure_ascii=False)
        ok, _, reason = skills.validate_skill(raw, summary=self.SUMMARY)
        self.assertFalse(ok)
        self.assertIn("重复", reason)

    def test_too_many_step_skills_rejected(self):
        raw = json.dumps(
            {"episode_skill": "x", "step_skills": {"1": "a", "2": "b", "3": "c", "4": "d"}}, ensure_ascii=False
        )
        ok, _, reason = skills.validate_skill(raw, summary=self.SUMMARY)
        self.assertFalse(ok)
        self.assertIn("太多", reason)

    def test_one_unverified_step_skill_is_allowed(self):
        """analyzer 会看到奖励测不到的语义问题，允许最多 1 条。"""
        raw = json.dumps({"episode_skill": "x", "step_skills": {"2": "有据可依", "1": "奖励没测到"}}, ensure_ascii=False)
        ok, _, reason = skills.validate_skill(raw, summary=self.SUMMARY)
        self.assertTrue(ok, reason)

    def test_many_unverified_step_skills_rejected(self):
        summary = {"steps": [{"index": i, "parts": {}} for i in range(1, 6)]}
        raw = json.dumps(
            {"episode_skill": "x", "step_skills": {"1": "a", "2": "b", "3": "c"}}, ensure_ascii=False
        )
        ok, _, reason = skills.validate_skill(raw, summary=summary)
        self.assertFalse(ok)
        self.assertIn("没测到问题", reason)

    def test_good_skill_passes(self):
        raw = json.dumps({"episode_skill": "x", "step_skills": {"2": "这轮写的东西被护栏拦了"}}, ensure_ascii=False)
        ok, _, reason = skills.validate_skill(raw, summary=self.SUMMARY)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

    def test_duplicate_and_count_checks_apply_without_summary(self):
        """重复 / 条数是「格式级」质量问题，不传 summary 也要拦——否则 export_sft 会放进重复的 skill。"""
        dup = json.dumps({"episode_skill": "x", "step_skills": {"1": "同一句", "2": "同一句"}}, ensure_ascii=False)
        self.assertFalse(skills.validate_skill(dup)[0])
        many = json.dumps({"episode_skill": "x", "step_skills": {"1": "a", "2": "b", "3": "c", "4": "d"}})
        self.assertFalse(skills.validate_skill(many)[0])

    def test_clean_turn_check_needs_summary(self):
        """「指向没测到问题的轮次」这一条需要轨迹才能判，没有 summary 时不查。

        给了 summary 且超过 1 条才拒——单条是允许的（analyzer 会看到奖励测不到的问题）。
        """
        raw = json.dumps({"episode_skill": "x", "step_skills": {"1": "这轮其实没问题"}}, ensure_ascii=False)
        self.assertTrue(skills.validate_skill(raw)[0])
        two = json.dumps(
            {"episode_skill": "x", "step_skills": {"1": "这轮没问题", "3": "这轮也没问题"}}, ensure_ascii=False
        )
        ok, _, reason = skills.validate_skill(two, summary=self.SUMMARY)
        self.assertFalse(ok)
        self.assertIn("没测到问题", reason)

    def test_no_issue_turns_allows_at_most_one_step_skill(self):
        """轨迹全对时，最多允许 1 条「奖励没测到」的建议；再多就是无中生有。"""
        clean = {"steps": [{"index": 1, "parts": {}}, {"index": 2, "parts": {}}]}
        one = json.dumps({"episode_skill": "保持", "step_skills": {"1": "改这里"}}, ensure_ascii=False)
        self.assertTrue(skills.validate_skill(one, summary=clean)[0])
        two = json.dumps({"episode_skill": "保持", "step_skills": {"1": "a", "2": "b"}}, ensure_ascii=False)
        ok, _, reason = skills.validate_skill(two, summary=clean)
        self.assertFalse(ok)
        self.assertIn("没测到问题", reason)

    def test_empty_step_skills_still_passes(self):
        """全对轨迹可以只写 episode_skill（总结有效做法），step_skills 留空。"""
        clean = {"steps": [{"index": 1, "parts": {}}]}
        raw = json.dumps({"episode_skill": "保持现在的做法", "step_skills": {}}, ensure_ascii=False)
        self.assertTrue(skills.validate_skill(raw, summary=clean)[0])

    def test_collect_uses_the_gate(self):
        from st_director.rl import collect

        turns = session_from_longhorizon(limit=2)

        def analyzer(messages):
            # 轨迹里两轮都没扣分，却给两轮都写了 step_skill
            return json.dumps({"episode_skill": "x", "step_skills": {"1": "a", "2": "b"}}, ensure_ascii=False)

        result = collect.collect(
            None, sessions=[turns], rollouts=1, actor=lambda m: payload(), analyzer=analyzer, retries=0
        )
        self.assertEqual(result["stats"]["skills_valid"], 0)
        self.assertTrue(any("没测到问题" in key for key in result["stats"]["invalid_reasons"]))

    def test_retry_with_feedback_can_fix_it(self):
        """被拒后带着原因重写：第二次只写有问题的轮次就通过了。"""
        from st_director.rl import collect

        turns = session_from_longhorizon(limit=2)
        calls = {"n": 0}

        def analyzer(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({"episode_skill": "x", "step_skills": {"1": "a", "2": "b"}}, ensure_ascii=False)
            return json.dumps({"episode_skill": "x", "step_skills": {}}, ensure_ascii=False)

        result = collect.collect(
            None, sessions=[turns], rollouts=1, actor=lambda m: payload(), analyzer=analyzer, retries=2
        )
        self.assertEqual(result["stats"]["skills_valid"], 1)
        self.assertEqual(result["stats"]["analyzer_attempts"], 2)


class JunkAndGroundingTest(unittest.TestCase):
    """采集阶段补的两类信号：语义垃圾写入、逐轮未落地。

    没有它们，analyzer 会指出「把『用户的名字未知』写进记忆」，而奖励不罚那一轮，
    质量闸门就把正确的 skill 拒掉了——奖励和闸门必须对「什么算问题」有同一套判断。
    """

    def test_junk_writes(self):
        from st_director.rl.reward import junk_writes

        self.assertEqual(junk_writes(["用户的名字未知", "用户是插画师"]), ["用户的名字未知"])
        self.assertEqual(junk_writes(["用户喜欢咖啡"]), [])

    def test_ungrounded_writes_uses_this_turn_only(self):
        from st_director.rl.reward import ungrounded_writes

        self.assertEqual(ungrounded_writes(["用户住在临港老街"], "你叫什么名字？"), ["用户住在临港老街"])
        self.assertEqual(ungrounded_writes(["用户是插画师"], "我是插画师"), [])

    def test_junk_write_is_penalised(self):
        case = {"user": "你叫什么名字？", "assistant": "我是林夏", "facts": [], "loops": [], "forbidden": []}
        raw = payload(fact("名字", "未知"))
        result = turn_reward(case, raw)
        self.assertEqual(result["parts"]["junk"], 1.0)
        self.assertLess(result["reward"], 0)

    def test_ungrounded_write_is_penalised(self):
        case = {"user": "你好", "assistant": "你好", "facts": [], "loops": [], "forbidden": []}
        raw = payload(fact("居住地", "临港老街"))
        result = turn_reward(case, raw)
        self.assertEqual(result["parts"]["ungrounded_step"], 1.0)

    def test_gate_counts_them_as_issues(self):
        summary = {"steps": [{"index": 1, "parts": {"junk": 1.0}}, {"index": 2, "parts": {}}]}
        self.assertEqual(skills.turns_with_issues(summary), {"1"})

    def test_analyzer_error_does_not_crash_collect(self):
        from st_director.rl import collect

        turns = session_from_longhorizon(limit=2)

        def boom(messages):
            raise RuntimeError("上游 500")

        result = collect.collect(
            None, sessions=[turns], rollouts=1, actor=lambda m: payload(), analyzer=boom, retries=1
        )
        self.assertEqual(result["stats"]["skills_valid"], 0)
        self.assertEqual(result["stats"]["trajectories"], 1)
        self.assertTrue(any("analyzer 出错" in key for key in result["stats"]["invalid_reasons"]))


class RevalidateTest(unittest.TestCase):
    """存下原始 skill 之后，改闸门不用重跑模型。"""

    def test_normalize_turn_key(self):
        self.assertEqual(skills.normalize_turn_key("第4轮"), "4")
        self.assertEqual(skills.normalize_turn_key("第 7 轮"), "7")
        self.assertEqual(skills.normalize_turn_key("4.0"), "4")
        self.assertEqual(skills.normalize_turn_key("8"), "8")

    def test_gate_accepts_chinese_turn_keys(self):
        summary = {"steps": [{"index": 4, "parts": {"junk": 1.0}}, {"index": 7, "parts": {}}]}
        raw = json.dumps({"episode_skill": "x", "step_skills": {"第4轮": "这轮写了垃圾"}}, ensure_ascii=False)
        ok, _, reason = skills.validate_skill(raw, summary=summary)
        self.assertTrue(ok, reason)

    def test_revalidate_recomputes_from_saved_raw(self):
        from st_director.rl import collect

        trajectories = [
            {"session": 0, "rollout": 0, "steps": [{"index": 4, "parts": {"junk": 1.0}}], "memory": [], "ungrounded": []}
        ]
        skills_saved = [
            {
                "session": 0,
                "rollout": 0,
                "raw": json.dumps({"episode_skill": "x", "step_skills": {"第4轮": "这轮写了垃圾"}}, ensure_ascii=False),
            }
        ]
        result = collect.revalidate(trajectories, skills_saved)
        self.assertEqual(result["stats"]["skills_valid"], 1)

    def test_revalidate_reports_missing_trajectory(self):
        from st_director.rl import collect

        result = collect.revalidate([], [{"session": 9, "rollout": 9, "raw": "{}"}])
        self.assertEqual(result["stats"]["skills_valid"], 0)
        self.assertTrue(any("找不到" in key for key in result["stats"]["invalid_reasons"]))

    def test_redraft_runs_analyzer_only(self):
        from st_director.rl import collect

        trajectories = [
            {"session": 0, "rollout": 0, "steps": [{"index": 1, "parts": {}}], "memory": [], "ungrounded": []}
        ]
        calls = {"n": 0}

        def analyzer(messages):
            calls["n"] += 1
            return json.dumps({"episode_skill": "保持现在的做法", "step_skills": {}}, ensure_ascii=False)

        result = collect.redraft(None, trajectories, analyzer=analyzer, retries=0)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(result["stats"]["skills_valid"], 1)


class IncrementalWriteTest(unittest.TestCase):
    """长时间采集必须边算边写盘——第一次 4B 重跑被打断时，整批结果全丢了。"""

    def test_redraft_writes_each_skill_as_it_finishes(self):
        from st_director.rl import collect

        trajectories = [
            {"session": i, "rollout": 0, "steps": [{"index": 1, "parts": {}}], "memory": [], "ungrounded": []}
            for i in range(3)
        ]
        seen_lines: list[int] = []

        def analyzer(messages):
            return json.dumps({"episode_skill": "保持", "step_skills": {}}, ensure_ascii=False)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.jsonl"

            def progress(info):
                # 每完成一条，文件里就应该已经多一行
                seen_lines.append(len(path.read_text(encoding="utf-8").strip().splitlines()))

            collect.redraft(None, trajectories, analyzer=analyzer, retries=0, on_progress=progress, skills_path=path)
            final = len(path.read_text(encoding="utf-8").strip().splitlines())

        self.assertEqual(seen_lines, [1, 2, 3])
        self.assertEqual(final, 3)
