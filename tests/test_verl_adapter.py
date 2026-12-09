"""verl / SEED 适配层的单元测试：不 import verl、不联网。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director.memory.extract import build_messages
from st_director.rl.env import session_from_longhorizon
from st_director.rl.verl_adapter import (
    StDirectorEnvManager,
    build_obs_text,
    dry_run,
    export_verl_parquet,
    projection,
)

EMPTY = json.dumps({"facts": [], "episodes": [], "open_loops": []}, ensure_ascii=False)


class ObsTextTest(unittest.TestCase):
    def setUp(self):
        self.messages = build_messages("我是插画师", "记住了", include_assistant=False)

    def test_flattens_system_and_user_into_one_string(self):
        text = build_obs_text(self.messages)
        self.assertIsInstance(text, str)
        self.assertIn("记忆抽取器", text)
        self.assertIn("我是插画师", text)

    def test_skill_is_injected_before_the_turn(self):
        """teacher 分支：skill 要在「本轮对话」之前，不能贴到生成位置后面。"""
        text = build_obs_text(self.messages, skill="不要抽用户没说过的事")
        self.assertLess(text.find("不要抽用户没说过的事"), text.find("我是插画师"))

    def test_no_skill_means_no_skill_block(self):
        self.assertNotIn("hindsight skill", build_obs_text(self.messages))


class ProjectionTest(unittest.TestCase):
    def test_text_is_passed_through_unchanged(self):
        """SEED 的 OPD 要重打分同一批 sampled tokens，projection 改写文本就会错位。"""
        raw = ['{"facts": []}', "```json\n{\"facts\": []}\n```", "  "]
        actions, valids = projection(raw)
        self.assertEqual(actions, raw)
        self.assertEqual(valids, [1, 1, 0])

    def test_invalid_json_is_marked_invalid(self):
        _, valids = projection(["不是 JSON", "", None])
        self.assertEqual(valids, [0, 0, 0])


class EnvManagerTest(unittest.TestCase):
    def setUp(self):
        self.sessions = [session_from_longhorizon(limit=3), session_from_longhorizon(limit=2)]
        self.manager = StDirectorEnvManager(self.sessions)

    def test_reset_returns_observation_dict_and_infos(self):
        observations, infos = self.manager.reset(kwargs=[{"session": 0}, {"session": 1}])
        self.assertEqual(len(observations["text"]), 2)
        self.assertIn("text_base", observations)
        self.assertIn("anchor", observations)
        self.assertIsNone(observations["image"])
        self.assertEqual([info["session"] for info in infos], [0, 1])
        self.assertEqual(self.manager.num_envs, 2)

    def test_env_kwargs_selects_session(self):
        _, infos = self.manager.reset(kwargs=[{"session": 1}, {"session": 1}])
        self.assertEqual([info["turns"] for info in infos], [2, 2])

    def test_step_shapes_and_dones(self):
        self.manager.reset(kwargs=[{"session": 0}, {"session": 1}])
        _, rewards, dones, infos = self.manager.step([EMPTY, EMPTY])
        self.assertEqual(len(rewards), 2)
        self.assertEqual(len(dones), 2)
        self.assertTrue(all("action_valid" in info for info in infos))
        self.assertEqual([bool(d) for d in dones], [False, False])
        _, _, dones, _ = self.manager.step([EMPTY, EMPTY])
        self.assertEqual([bool(d) for d in dones], [False, True])  # 短的先结束
        _, _, dones, infos = self.manager.step([EMPTY, EMPTY])
        self.assertEqual([bool(d) for d in dones], [True, True])
        self.assertIn("episode", infos[0])

    def test_stepping_a_done_env_is_a_noop(self):
        self.manager.reset(kwargs=[{"session": 1}])
        self.manager.step([EMPTY])
        _, rewards, dones, infos = self.manager.step([EMPTY])
        self.assertEqual(float(rewards[0]), 0.0)
        self.assertTrue(bool(dones[0]))
        self.assertIn("episode", infos[0])

    def test_action_count_mismatch_raises(self):
        self.manager.reset(kwargs=[{"session": 0}, {"session": 1}])
        with self.assertRaises(ValueError):
            self.manager.step([EMPTY])

    def test_observation_is_empty_after_done(self):
        self.manager.reset(kwargs=[{"session": 1}])  # 2 轮的会话
        self.manager.step([EMPTY])
        observations, _, dones, _ = self.manager.step([EMPTY])
        self.assertTrue(bool(dones[0]))
        # 结束后的 env 给空 observation，rollout 不会再用它生成
        self.assertEqual(observations["text"][0], "")


class DryRunTest(unittest.TestCase):
    def test_dry_run_walks_like_verl(self):
        sessions = [session_from_longhorizon(limit=3), session_from_longhorizon(limit=2)]
        result = dry_run(sessions, lambda obs: EMPTY)
        self.assertEqual(result["envs"], 2)
        self.assertEqual(result["steps"], 3)  # 长的那个决定步数
        self.assertEqual(len(result["trace"]), 3)
        self.assertEqual(len(result["episode_rewards"]), 2)

    def test_dry_run_respects_max_steps(self):
        sessions = [session_from_longhorizon(limit=8)]
        result = dry_run(sessions, lambda obs: EMPTY, max_steps=2)
        self.assertEqual(result["steps"], 2)

    def test_policy_receives_the_flattened_prompt(self):
        seen: list[str] = []

        def policy(obs: str) -> str:
            seen.append(obs)
            return EMPTY

        dry_run([session_from_longhorizon(limit=1)], policy)
        self.assertTrue(seen)
        self.assertIn("记忆抽取器", seen[0])


class ParquetExportTest(unittest.TestCase):
    def test_export_or_clear_error(self):
        sessions = [session_from_longhorizon(limit=2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.parquet"
            try:
                import pandas  # noqa: F401
            except ImportError:
                with self.assertRaises(RuntimeError) as ctx:
                    export_verl_parquet(sessions, path)
                self.assertIn("pandas", str(ctx.exception))
                return
            count = export_verl_parquet(sessions, path)
            self.assertEqual(count, 1)
            import pandas as pd

            frame = pd.read_parquet(path)
            for column in ("data_source", "prompt", "extra_info", "env_kwargs"):
                self.assertIn(column, frame.columns)
            self.assertEqual(frame.iloc[0]["env_kwargs"], {"session": 0})


if __name__ == "__main__":
    unittest.main()
