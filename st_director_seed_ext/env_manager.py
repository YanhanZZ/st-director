"""把 `StDirectorEnvManager` 包成 SEED 的 `EnvironmentManagerBase`。

SEED 侧对环境的全部要求（读源码确认的）：

| 调用 | 我们怎么接 |
|---|---|
| `envs.reset(kwargs=env_kwargs 列表)` | 每行的 `{"session": i}` 选会话；同一会话会被 `rollout.n` 复制成多条并行轨迹 |
| `envs.step(text_actions)` | 动作原文直接进 `ExtractionSessionEnv.step`（projection 只标有效性，不改文本） |
| `observations['text' / 'text_base']` | 压平后的抽取提示词（带 `【本轮对话】` 锚点，策略看不到任何奖励信息） |
| `observations['anchor']` | 给 analyzer 看的裸 observation：当前轮对话 + 上一轮的结果 + 收尾轮的期末未落地条目 |
| `infos[i]['is_action_valid']` | rollout 用它算无效动作惩罚 |
| `envs.success_evaluator(...)` | 基类默认读 `info['won']`，我们没有这个 key，必须自己实现 |

**为什么是打补丁而不是 monkeypatch**：`verl/trainer/main_ppo.py` 里的 `TaskRunner` 是
Ray actor，它在自己进程里 `from agent_system.environments import make_envs`——
在 driver 进程里替换 `make_envs` 影响不到它。所以用 `seed_ext.patch` 给 SEED 的
`make_envs` 加一个分支（见 `scripts/seed/install_seed_ext.sh`）。
"""

from __future__ import annotations

import os

try:
    import numpy as np
except ImportError:  # CI 零依赖单测时无 numpy；GPU 训练环境里一定有
    np = None
from agent_system.environments.base import EnvironmentManagerBase, to_numpy

from st_director.rl.seed_export import build_rl_sessions, load_sessions
from st_director.rl.verl_adapter import StDirectorEnvManager, projection

# 抽取提示词里带「今天是 X」。不钉住的话，同一份数据隔天跑 prompt 就不一样了
# （奖励和护栏都不看日期，钉住只是为了可复现）。
DEFAULT_TODAY = "2026-01-01"

# 「成功」= 期末没有未落地记忆，且平均每轮奖励不低于这个值。
# 0.3 是按本地 rollout 的奖励分布估的：oracle 12 轮 +6.00（0.50/轮）、躺平 +2.50（0.21/轮）、
# 幻觉 −12.00。**没有系统标定过**，先当占位用。
DEFAULT_SUCCESS_REWARD_PER_TURN = 0.3


def _select(config, key: str, default=None):
    try:
        from omegaconf import OmegaConf

        value = OmegaConf.select(config, key)
    except Exception:
        value = None
    if value is None:
        current = config
        for part in key.split("."):
            if isinstance(current, dict):
                if part not in current:
                    return default
                current = current[part]
                continue
            if not hasattr(current, part):
                return default
            current = getattr(current, part)
        value = current
    return default if value is None else value


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


class StDirectorSEEDEnvManager(EnvironmentManagerBase):
    def __init__(self, sessions, projection_f, config, *, split: str = "train"):
        super().__init__(envs=None, projection_f=projection_f, config=config)
        self.split = split
        self.inner = StDirectorEnvManager(
            sessions,
            today=str(_select(config, "env.st_director.today", os.environ.get("ST_DIRECTOR_TODAY", DEFAULT_TODAY))),
            max_steps=int(_select(config, "env.max_steps", 0) or 0),
            # 锚点 + 裸 observation + 收尾轮：都是 stage-2 analyzer 需要的
            marker=True,
            rich_anchor=True,
            terminal_turn=bool(
                _select(config, "env.st_director.terminal_turn", _env_flag("ST_DIRECTOR_TERMINAL_TURN", True))
            ),
        )
        self.success_reward_per_turn = float(
            _select(
                config,
                "env.st_director.success_reward_per_turn",
                os.environ.get("ST_DIRECTOR_SUCCESS_REWARD_PER_TURN", DEFAULT_SUCCESS_REWARD_PER_TURN),
            )
        )

    # ---------- 生命周期 ----------

    def reset(self, kwargs):
        # env_kwargs 缺失时按 batch 大小建环境（rollout 的 step 是按 batch 大小调的）
        return self.inner.reset(kwargs, num_envs=self._batch_size)

    @property
    def _batch_size(self) -> int:
        if self.split == "val":
            return max(int(_select(self.config, "data.val_batch_size", 0) or 0), 1)
        group = max(int(_select(self.config, "env.rollout.n", 1) or 1), 1)
        return max(int(_select(self.config, "data.train_batch_size", 0) or 0) * group, 1)

    def step(self, text_actions):
        observations, rewards, dones, infos = self.inner.step(text_actions)
        for info in infos:
            info.setdefault("is_action_valid", bool(info.get("action_valid", True)))
        return observations, to_numpy(rewards), to_numpy(dones), infos

    def close(self) -> None:
        # 我们的环境是进程内的纯 Python，没有 ray env worker 要关
        return None

    # ---------- 成功判定 ----------

    def success_evaluator(self, *, total_infos, total_batch_list, episode_rewards, episode_lengths, **kwargs):
        """基类默认读 `info['won']`，我们没有这个 key。

        注意 SEED 自己判「轨迹失败」（`failed_only` 过滤、analyzer 的 success/failure 标签）
        用的是 `episode_rewards >= algorithm.seed.failure_success_threshold`，**不是**这里的返回值——
        这里的值只进 `success_rate` 指标。所以启动脚本里的 `SEED_FAILURE_SUCCESS_THRESHOLD`
        要和这个 per-turn 阈值对齐（见 `prepare_data rl` 打印的建议值）。
        """
        success: list[float] = []
        for index in range(len(total_batch_list)):
            episode = None
            for info in reversed(total_infos[index]):
                if isinstance(info, dict) and info.get("episode"):
                    episode = info["episode"]
                    break
            ungrounded = len((episode or {}).get("ungrounded") or [])
            length = float(episode_lengths[index]) or 1.0
            mean_reward = float(episode_rewards[index]) / length
            success.append(1.0 if ungrounded == 0 and mean_reward >= self.success_reward_per_turn else 0.0)
        values = np.asarray(success, dtype=np.float32) if np is not None else success
        return {"success_rate": values}


def _load_sessions(config, key: str, env_name: str):
    path = _select(config, key, os.environ.get(env_name))
    if path:
        return load_sessions(str(path)), str(path)
    print(
        f"[st-director] 没给 {key} / {env_name}，退回用仓库里的长程场景现造会话（只适合 smoke test）",
        flush=True,
    )
    return build_rl_sessions(), "<built-in>"


def build_st_director_envs(config):
    """`make_envs` 的 st_director 分支（由 `seed_ext.patch` 接进 SEED）。"""
    train_sessions, train_path = _load_sessions(config, "env.st_director.train_sessions", "ST_DIRECTOR_TRAIN_SESSIONS")
    val_sessions, val_path = _load_sessions(config, "env.st_director.val_sessions", "ST_DIRECTOR_VAL_SESSIONS")
    print(
        f"[st-director] train {len(train_sessions)} 个会话（{train_path}），"
        f"val {len(val_sessions)} 个会话（{val_path}）",
        flush=True,
    )
    envs = StDirectorSEEDEnvManager(train_sessions, projection, config, split="train")
    val_envs = StDirectorSEEDEnvManager(val_sessions or train_sessions, projection, config, split="val")
    return envs, val_envs
