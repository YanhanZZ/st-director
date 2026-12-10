"""SEED 接线的测试：不 import verl / SEED / pandas。

薄壳（`st_director_seed_ext.env_manager`）需要 `agent_system.environments.base`，
这里用桩模块顶上——桩的形状照 SEED 的 `base.py` 抄（`to_numpy` + `EnvironmentManagerBase`）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

from st_director.memory.extract import build_messages
from st_director.rl import seed_export
from st_director.rl.env import session_from_longhorizon
from st_director.rl.skills import build_analyzer_messages
from st_director.rl.verl_adapter import (
    ANALYZER_LEGEND,
    DIALOG_MARKER,
    StDirectorEnvManager,
    build_anchor_text,
    build_obs_text,
)

EMPTY = json.dumps({"facts": [], "episodes": [], "open_loops": []}, ensure_ascii=False)


class ObsTextTest(unittest.TestCase):
    def setUp(self):
        self.messages = build_messages("我是插画师", "记住了", today="2026-01-01", include_assistant=False)

    def test_marker_goes_right_before_the_turn(self):
        text = build_obs_text(self.messages, marker=True)
        self.assertIn(DIALOG_MARKER, text)
        self.assertLess(text.find(DIALOG_MARKER), text.find("我是插画师"))
        # 指令里的例子也有「对话：」，锚点必须是唯一的那一行
        self.assertEqual(text.count(DIALOG_MARKER), 1)

    def test_skill_is_between_instruction_and_turn(self):
        text = build_obs_text(self.messages, skill="别抽没说过的事", marker=True)
        self.assertLess(text.find("别抽没说过的事"), text.find(DIALOG_MARKER))
        self.assertLess(text.find("记忆抽取器"), text.find("别抽没说过的事"))

    def test_skill_does_not_land_inside_the_instruction_examples(self):
        """第一版用 find('对话：') 定位，会把 skill 插进提示词的例子中间。"""
        text = build_obs_text(self.messages, skill="SKILL-BLOCK")
        self.assertLess(text.find("SKILL-BLOCK"), text.find("我是插画师"))
        self.assertGreater(text.find("SKILL-BLOCK"), text.find("规则："))


class AnchorTextTest(unittest.TestCase):
    def test_penalty_parts_are_printed_as_negative(self):
        text = build_anchor_text(
            turn_index=2,
            user="我周五面试",
            previous={"index": 1, "reward": -0.2, "parts": {"junk": 1.0, "empty_correct": 0.0}, "written": ["用户的名字未知"]},
        )
        self.assertIn("junk=-1.00", text)
        self.assertNotIn("junk=+1.00", text)
        self.assertIn("用户的名字未知", text)

    def test_legend_only_when_asked(self):
        self.assertIn(ANALYZER_LEGEND, build_anchor_text(turn_index=1, user="x", legend=True))
        self.assertNotIn(ANALYZER_LEGEND, build_anchor_text(turn_index=1, user="x"))

    def test_terminal_step_carries_the_episode_ending(self):
        text = build_anchor_text(
            turn_index=9,
            user="",
            terminal=True,
            previous={"index": 8, "reward": 0.3, "parts": {"guard_drop": 1.0}, "written": ["周五面试"]},
            episode={"memory": ["周五面试"], "ungrounded": ["用户养了狗"], "total_reward": 2.45},
        )
        self.assertIn("会话结束", text)
        self.assertIn("未落地的记忆条目", text)
        self.assertIn("用户养了狗", text)
        self.assertIn("+2.45", text)


class RichManagerTest(unittest.TestCase):
    def setUp(self):
        self.sessions = [session_from_longhorizon(limit=3)]
        self.manager = StDirectorEnvManager(
            self.sessions,
            today="2026-01-01",
            marker=True,
            rich_anchor=True,
            terminal_turn=True,
            max_steps=2,
        )

    def test_max_steps_truncates_and_terminal_turn_is_appended(self):
        _, infos = self.manager.reset(kwargs=[{"session": 0}])
        self.assertEqual(infos[0]["turns"], 3)  # 2 轮真实对话 + 1 收尾轮

    def test_policy_prompt_has_no_reward_information(self):
        observations, _ = self.manager.reset(kwargs=[{"session": 0}])
        self.assertIn(DIALOG_MARKER, observations["text"][0])
        self.assertNotIn("奖励", observations["text"][0])
        self.assertIn("今天是 2026-01-01", observations["text"][0])

    def test_anchor_shows_previous_outcome_and_legend_on_first_step(self):
        observations, _ = self.manager.reset(kwargs=[{"session": 0}])
        self.assertIn(ANALYZER_LEGEND, observations["anchor"][0])
        observations, _, _, infos = self.manager.step([EMPTY])
        anchor = observations["anchor"][0]
        self.assertIn("上一轮（第 1 轮）的结果", anchor)
        self.assertNotIn(ANALYZER_LEGEND, anchor)
        self.assertTrue(infos[0]["is_action_valid"])

    def test_terminal_observation_carries_the_episode_ending(self):
        """收尾轮的 anchor 在** acted 之前**就要能看到期末未落地条目。"""
        self.manager.reset(kwargs=[{"session": 0}])
        self.manager.step([EMPTY])
        observations, _, dones, _ = self.manager.step([EMPTY])
        self.assertFalse(bool(dones[0]))
        anchor = observations["anchor"][0]
        self.assertIn("会话结束", anchor)
        self.assertIn("未落地", anchor)
        self.assertIn("上一轮（第 2 轮）的结果", anchor)

    def test_episode_ends_after_the_terminal_step(self):
        self.manager.reset(kwargs=[{"session": 0}])
        self.manager.step([EMPTY])
        self.manager.step([EMPTY])
        observations, _, dones, infos = self.manager.step([EMPTY])
        self.assertTrue(bool(dones[0]))
        self.assertTrue(infos[0]["terminal"])
        self.assertIn("episode", infos[0])
        self.assertEqual(observations["text"][0], "")  # 结束后不再给 prompt

    def test_terminal_turn_does_not_score_or_write(self):
        self.manager.reset(kwargs=[{"session": 0}])
        self.manager.step([EMPTY])
        self.manager.step([EMPTY])
        before = len(self.manager.envs[0].memory)
        _, rewards, _, infos = self.manager.step(['{"facts":[{"statement":"用户是宇航员"}],"episodes":[],"open_loops":[]}'])
        self.assertEqual(len(self.manager.envs[0].memory), before)
        self.assertEqual(infos[0]["written"], [])
        # 收尾轮只可能因为「期末未落地」被罚
        self.assertLessEqual(float(rewards[0]), 0.0)


class ResetShapeTest(unittest.TestCase):
    """verl 传进来的 env_kwargs 是 numpy object 数组，不是 list。"""

    def setUp(self):
        self.sessions = [session_from_longhorizon(limit=2), session_from_longhorizon(limit=2)]
        self.manager = StDirectorEnvManager(self.sessions)

    @unittest.skipUnless(HAS_NUMPY, "CI 零依赖环境未安装 numpy")
    def test_numpy_object_array_of_dicts(self):
        import numpy as np

        rows = np.array([{"session": 1}, {"session": 0}, {"session": 1}], dtype=object)
        observations, infos = self.manager.reset(kwargs=rows)
        self.assertEqual(len(observations["text"]), 3)  # 行数决定环境数
        self.assertEqual([info["session"] for info in infos], [1, 0, 1])

    def test_non_list_iterable_of_dicts(self):
        """无 numpy 时同样守住：非 list 可迭代对象（如 verl 的 object ndarray）按行数建环境。"""
        rows = ({"session": 1}, {"session": 0}, {"session": 1})
        observations, infos = self.manager.reset(kwargs=rows)
        self.assertEqual(len(observations["text"]), 3)
        self.assertEqual([info["session"] for info in infos], [1, 0, 1])

    def test_missing_env_kwargs_falls_back_to_num_envs(self):
        observations, infos = self.manager.reset(kwargs=None, num_envs=4)
        self.assertEqual(len(observations["text"]), 4)
        self.assertEqual([info["session"] for info in infos], [0, 1, 0, 1])

    def test_dict_kwargs_is_repeated(self):
        observations, _ = self.manager.reset(kwargs={"session": 1})
        self.assertEqual(len(observations["text"]), 1)


class SeedExportTest(unittest.TestCase):
    def test_sessions_are_fixed_length(self):
        sessions = seed_export.build_rl_sessions(turns_per_session=8, stride=4)
        self.assertGreaterEqual(len(sessions), 4)
        self.assertEqual({len(session) for session in sessions}, {8})

    def test_split_keeps_at_least_one_train_session(self):
        sessions = seed_export.build_rl_sessions(turns_per_session=8, stride=4)
        train, val = seed_export.split_sessions(sessions, val_size=2)
        self.assertEqual(len(val), 2)
        self.assertEqual(len(train), len(sessions) - 2)

    def test_rl_rows_carry_env_kwargs(self):
        sessions = seed_export.build_rl_sessions(turns_per_session=8, stride=4)[:2]
        rows = seed_export.rl_rows(sessions)
        self.assertEqual([row["env_kwargs"] for row in rows], [{"session": 0}, {"session": 1}])
        self.assertEqual(rows[0]["data_source"], "st_director")

    def test_step_records_are_zero_based_with_terminal_step(self):
        trajectory = {
            "session": 0,
            "rollout": 0,
            "total_reward": 1.0,
            "memory": ["用户是插画师"],
            "ungrounded": [],
            "steps": [
                {"index": 1, "user": "我是插画师", "assistant": "", "action": EMPTY, "reward": 0.5, "parts": {}, "written": []},
                {"index": 2, "user": "今天天气不错", "assistant": "", "action": "不是 JSON", "reward": -1.0, "parts": {"parse_error": 1.0}, "written": []},
            ],
        }
        records = seed_export.step_records_from_trajectory(trajectory, today="2026-01-01")
        self.assertEqual([record["step_index"] for record in records], [0, 1, 2])
        self.assertIn(ANALYZER_LEGEND, records[0]["observation"])
        # 第 1 轮的结果出现在第 2 步的 anchor 里（动作的结果要到下一步才存在）
        self.assertIn("上一轮（第 1 轮）的结果", records[1]["observation"])
        self.assertFalse(records[1]["action_valid"])
        self.assertIn("上一轮（第 2 轮）的结果", records[2]["observation"])
        self.assertIn("parse_error=-1.00", records[2]["observation"])
        self.assertIn("会话结束", records[2]["observation"])
        self.assertIn("未落地", records[2]["observation"])
        # 策略 prompt 里不能有奖励信息
        self.assertNotIn("奖励", records[0]["observation_prompt"])

    def test_skill_keys_become_zero_based_step_indices(self):
        raw = json.dumps(
            {
                "episode_skill": "别把瞬时状态写进记忆库",
                "step_skills": {"第4轮": "这一轮别写天气", "6": "这一轮别写名字", "99": "越界"},
            },
            ensure_ascii=False,
        )
        payload, note = seed_export.to_seed_skill_payload(raw, turns=8)
        self.assertEqual(sorted(payload["step_skills"]), ["3", "5"])
        self.assertEqual(payload["episode_skill"], "别把瞬时状态写进记忆库")
        self.assertIn("丢掉", note)

    def test_non_numeric_step_key_is_dropped(self):
        raw = json.dumps({"episode_skill": "x", "step_skills": {"abc": "y"}}, ensure_ascii=False)
        payload, note = seed_export.to_seed_skill_payload(raw, turns=8)
        self.assertEqual(payload["step_skills"], {})
        self.assertIn("丢掉", note)

    def test_too_many_step_skills_is_rejected_by_our_gate(self):
        """闸门最多 3 条——SEED 那边也是 `analysis_max_step_skills_per_traj` 截断。"""
        raw = json.dumps(
            {"episode_skill": "x", "step_skills": {"1": "a", "2": "b", "3": "c", "4": "d"}},
            ensure_ascii=False,
        )
        payload, reason = seed_export.to_seed_skill_payload(raw, turns=8)
        self.assertIsNone(payload)
        self.assertIn("太多", reason)

    def test_invalid_skill_is_rejected(self):
        payload, reason = seed_export.to_seed_skill_payload("不是 JSON", turns=8)
        self.assertIsNone(payload)
        self.assertTrue(reason)

    def test_match_sft_export_round_trips(self):
        trajectory = {
            "session": 3,
            "rollout": 1,
            "turns": 2,
            "total_reward": 0.5,
            "memory": [],
            "ungrounded": [],
            "steps": [
                {"index": 1, "user": "我是插画师", "assistant": "", "action": EMPTY, "reward": 0.5, "parts": {}, "written": []},
                {"index": 2, "user": "今天天气不错", "assistant": "", "action": EMPTY, "reward": 0.0, "parts": {}, "written": []},
            ],
        }
        export = [{"prompt": build_analyzer_messages(trajectory), "response": json.dumps({"episode_skill": "x", "step_skills": {"2": "y"}}, ensure_ascii=False)}]
        matched, unmatched = seed_export.match_sft_export([trajectory], export)
        self.assertEqual(unmatched, [])
        self.assertEqual((matched[0]["session"], matched[0]["rollout"]), (3, 1))
        rows, skipped = seed_export.sft_rows([trajectory], matched, prompt_builder=lambda records, success: f"{len(records)}|{success}")
        self.assertEqual(skipped, [])
        self.assertEqual(rows[0]["prompt"], "3|None")
        self.assertEqual(json.loads(rows[0]["response"])["step_skills"], {"1": "y"})

    def test_sft_rows_dedupes_repeated_raw_records(self):
        trajectory = {
            "session": 0,
            "rollout": 0,
            "total_reward": 0.0,
            "memory": [],
            "ungrounded": [],
            "steps": [{"index": 1, "user": "x", "assistant": "", "action": EMPTY, "reward": 0.0, "parts": {}, "written": []}],
        }
        skills = [
            {"session": 0, "rollout": 0, "ok": True, "raw": json.dumps({"episode_skill": "旧的"}, ensure_ascii=False)},
            {"session": 0, "rollout": 0, "ok": True, "raw": json.dumps({"episode_skill": "新的"}, ensure_ascii=False)},
        ]
        rows, _ = seed_export.sft_rows([trajectory], skills, prompt_builder=lambda records, success: "p")
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0]["response"])["episode_skill"], "新的")


def _install_agent_system_stub() -> None:
    """按 SEED `agent_system/environments/base.py` 的形状造桩。"""
    if "agent_system.environments.base" in sys.modules:
        return
    try:
        import numpy as np
    except ImportError:
        np = None

    package = types.ModuleType("agent_system")
    environments = types.ModuleType("agent_system.environments")
    base = types.ModuleType("agent_system.environments.base")

    def to_numpy(data):
        if np is None:
            return list(data)
        if isinstance(data, np.ndarray):
            return data
        return np.array(data)

    class EnvironmentManagerBase:
        def __init__(self, envs, projection_f, config):
            self.envs = envs
            self.projection_f = projection_f
            self.config = config
            self._seed_use_with_memory = False

        def set_seed_use_with_memory(self, enabled: bool) -> None:
            self._seed_use_with_memory = bool(enabled)

    base.to_numpy = to_numpy
    base.EnvironmentManagerBase = EnvironmentManagerBase
    environments.base = base
    package.environments = environments
    sys.modules["agent_system"] = package
    sys.modules["agent_system.environments"] = environments
    sys.modules["agent_system.environments.base"] = base


class _Config:
    """够 `_select` 用的假 config（OmegaConf 不在的时候走 getattr 链）。"""

    class _Env:
        max_steps = 2
        st_director = None

    env = _Env()


class SeedShellTest(unittest.TestCase):
    def setUp(self):
        _install_agent_system_stub()
        from st_director_seed_ext import env_manager

        self.env_manager = env_manager
        self.sessions = [session_from_longhorizon(limit=3)]

    def _manager(self):
        return self.env_manager.StDirectorSEEDEnvManager(self.sessions, lambda actions: (actions, [1] * len(actions)), _Config())

    def test_package_import_does_not_pull_agent_system(self):
        import st_director_seed_ext

        self.assertTrue(hasattr(st_director_seed_ext, "build_st_director_envs"))

    def test_reset_and_step_shapes(self):
        manager = self._manager()
        observations, infos = manager.reset(kwargs=[{"session": 0}])
        self.assertEqual(len(observations["text"]), 1)
        self.assertIn("text_base", observations)
        self.assertIn("anchor", observations)
        self.assertIsNone(observations["image"])
        next_observations, rewards, dones, infos = manager.step([EMPTY])
        self.assertEqual(len(rewards), 1)
        self.assertEqual(len(dones), 1)
        self.assertIn("is_action_valid", infos[0])
        self.assertTrue(infos[0]["is_action_valid"])
        self.assertIsNotNone(next_observations["text"][0])

    def test_invalid_action_is_marked(self):
        manager = self._manager()
        manager.reset(kwargs=[{"session": 0}])
        _, _, _, infos = manager.step(["不是 JSON"])
        self.assertFalse(infos[0]["is_action_valid"])

    def test_success_evaluator_uses_ungrounded_and_mean_reward(self):
        manager = self._manager()
        manager.reset(kwargs=[{"session": 0}])
        total_infos = [[{"episode": {"ungrounded": []}}]]
        result = manager.success_evaluator(
            total_infos=total_infos,
            total_batch_list=[[{}]],
            episode_rewards=[3.0],
            episode_lengths=[3],
        )
        self.assertEqual(float(result["success_rate"][0]), 1.0)
        result = manager.success_evaluator(
            total_infos=[[{"episode": {"ungrounded": ["用户养了狗"]}}]],
            total_batch_list=[[{}]],
            episode_rewards=[3.0],
            episode_lengths=[3],
        )
        self.assertEqual(float(result["success_rate"][0]), 0.0)

    def test_close_is_safe(self):
        self._manager().close()


if __name__ == "__main__":
    unittest.main()
