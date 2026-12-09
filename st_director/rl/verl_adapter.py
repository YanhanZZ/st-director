"""把我们的抽取环境接到 verl / SEED。

SEED（verl-agent）的多轮 rollout 对环境有三个硬要求，都是读了它源码才确定的：

1. **observation 是单个字符串**。`rollout_loop.build_prompt_sample` 会把 `obs['text']`
   包成一条 `{"role": "user", "content": obs_content}` 再套 chat template。
   我们的抽取提示词是 system + user 两条，所以必须**压平成一条 user 消息**。
2. **`projection_f` 返回 `(actions, valids)`**，而且**不能改写动作文本**——
   SEED 的 OPD 要对「同一批 sampled action tokens」在普通 / skill 增强两种上下文下重打分，
   文本被改写就错位了。所以我们的 projection 只做校验，文本原样透传。
3. **数据集每行带 `env_kwargs`**，rollout 时 `envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs'))`
   把它交给环境——我们的行用它来选会话。

本模块**不 import verl / torch**（本项目零依赖），而是按同样的接口形状写，
这样本地能单测、能干跑；真正训练时在 SEED 里用一个薄壳把它包成
`EnvironmentManagerBase` 的子类即可（见 `docs/rl.md`）。
"""

from __future__ import annotations

import json
from pathlib import Path

from .env import ExtractionSessionEnv, Turn
from .reward import DEFAULT_GUARDS, DEFAULT_WEIGHTS, RewardWeights

SKILL_HEADER = "**事后复盘（hindsight skill）**\n以下是这条轨迹复盘出来的做法，请在这一轮遵守:"


def build_obs_text(messages: list[dict], *, skill: str = "") -> str:
    """把抽取提示词压平成一条 user 消息。

    `skill` 非空时插在「本轮对话」之前——对应 SEED 的 teacher 分支
    （skill 只在训练时作为 privileged supervision 存在，推理时没有）。
    """
    system = ""
    user = ""
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "")
        if role == "system":
            system = content
        elif role == "user":
            user = content
    parts = [part for part in (system, user) if part]
    text = "\n\n".join(parts)
    if skill.strip():
        # 放在末尾（本轮对话之后）会离生成位置太近；放中间更接近 SEED 的「插在 action 区域前」
        marker = "对话："
        index = text.find(marker)
        block = f"{SKILL_HEADER}\n[{skill.strip()}]"
        if index > 0:
            text = f"{text[:index].rstrip()}\n\n{block}\n\n{text[index:]}"
        else:
            text = f"{text}\n\n{block}"
    return text


def projection(text_actions: list[str]) -> tuple[list[str], list[int]]:
    """文本动作 -> (动作, 是否有效)。

    **动作原样透传**：SEED 的 OPD 要重打分同一批 sampled tokens，
    这里只要做了「去掉代码围栏」之类的改写，teacher / student 的 token 就对不上了。
    有效性只做标注：非空、且能解析出 JSON 就算有效（解析失败由奖励函数罚 `parse_error`）。
    """
    actions: list[str] = []
    valids: list[int] = []
    for text in text_actions:
        raw = text if isinstance(text, str) else ""
        actions.append(raw)
        if not raw.strip():
            valids.append(0)
            continue
        start, end = raw.find("{"), raw.rfind("}")
        ok = False
        if 0 <= start < end:
            try:
                json.loads(raw[start : end + 1])
                ok = True
            except json.JSONDecodeError:
                ok = False
        valids.append(1 if ok else 0)
    return actions, valids


def _to_numpy(values: list):
    try:
        import numpy as np

        return np.asarray(values)
    except Exception:  # 本地没装 numpy 时退回 list，训练环境里一定有
        return values


class StDirectorEnvManager:
    """按 SEED 的 `EnvironmentManagerBase` 形状写的环境管理器（不 import verl）。

    - `reset(kwargs)` -> `(observations, infos)`，`observations` 带 `text` / `text_base` / `anchor`
    - `step(text_actions)` -> `(next_observations, rewards, dones, infos)`
    - 每一步的 observation 是**压平后的抽取提示词**；动作是抽取 JSON 原文
    """

    def __init__(
        self,
        sessions: list[list[Turn]],
        *,
        weights: RewardWeights = DEFAULT_WEIGHTS,
        guards: dict | None = None,
        include_assistant: bool = False,
        ungrounded_penalty: float = 1.0,
        capture_bonus: float = 0.5,
    ):
        self.sessions = sessions
        self.weights = weights
        self.guards = dict(DEFAULT_GUARDS if guards is None else guards)
        self.include_assistant = include_assistant
        self.ungrounded_penalty = ungrounded_penalty
        self.capture_bonus = capture_bonus
        self.envs: list[ExtractionSessionEnv] = []
        self.session_of_env: list[int] = []

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    # ---------- 生命周期 ----------

    def reset(self, kwargs=None) -> tuple[dict, list[dict]]:
        """kwargs 是数据集每行的 `env_kwargs`（list[dict] 或 dict）。

        支持 `{"session": i}` 选会话；没给就按顺序分配。
        """
        self.envs = []
        self.session_of_env = []
        rows = kwargs if isinstance(kwargs, list) else [kwargs or {}] * len(self.sessions)
        for index in range(len(rows)):
            row = rows[index] if index < len(rows) and isinstance(rows[index], dict) else {}
            session_index = int(row.get("session", index)) % len(self.sessions)
            self.session_of_env.append(session_index)
            env = ExtractionSessionEnv(
                self.sessions[session_index],
                weights=self.weights,
                guards=self.guards,
                ungrounded_penalty=self.ungrounded_penalty,
                capture_bonus=self.capture_bonus,
                include_assistant=self.include_assistant,
            )
            env.reset()
            self.envs.append(env)
        infos = [
            {"session": self.session_of_env[i], "turn": 0, "turns": len(self.sessions[self.session_of_env[i]])}
            for i in range(len(self.envs))
        ]
        return self._observations(), infos

    def step(self, text_actions: list[str]) -> tuple[dict, object, object, list[dict]]:
        if len(text_actions) != len(self.envs):
            raise ValueError(f"动作数 {len(text_actions)} 和环境数 {len(self.envs)} 不一致")
        actions, valids = projection(text_actions)
        rewards: list[float] = []
        dones: list[bool] = []
        infos: list[dict] = []
        for index, env in enumerate(self.envs):
            if env.done:
                # 已经结束的 env 不再推进（verl 的 rollout 用 active_mask 跳过，这里兜底）
                rewards.append(0.0)
                dones.append(True)
                infos.append({"action_valid": valids[index], "turn": env.index, "episode": env.summary()})
                continue
            result = env.step(actions[index])
            rewards.append(float(result["reward"]))
            dones.append(bool(result["done"]))
            info = {
                "action_valid": valids[index],
                "turn": env.index,
                "reward_parts": result["info"].get("parts"),
                "written": result["info"].get("written"),
                "capture": result["info"].get("capture"),
            }
            if result["done"]:
                info["episode"] = result["info"].get("episode")
            infos.append(info)
        return self._observations(), _to_numpy(rewards), _to_numpy(dones), infos

    # ---------- 内部 ----------

    def _observations(self) -> dict:
        texts: list[str] = []
        anchors: list[str] = []
        for env in self.envs:
            messages = env.observation()
            if messages is None:  # episode 结束了：给一条空 observation，rollout 不会再用它
                texts.append("")
                anchors.append("")
                continue
            text = build_obs_text(messages)
            texts.append(text)
            # anchor 是「不带历史 / 额外信息」的裸 observation（GiGPO 用）
            anchors.append(text)
        return {"text": texts, "text_base": texts, "image": None, "anchor": anchors}


def export_verl_parquet(sessions: list[list[Turn]], path: Path | str, *, data_source: str = "st_director") -> int:
    """导出 verl 约定的 parquet。

    列：`data_source` / `prompt` / `extra_info` / `env_kwargs`。
    `prompt` 只是占位（真正的 prompt 由环境在 rollout 时给出），但 verl 的 dataloader 要这一列。
    """
    try:
        import pandas as pd
    except ImportError as err:  # 本项目零依赖，parquet 需要 pandas / pyarrow
        raise RuntimeError(
            "导出 parquet 需要 pandas + pyarrow。先用 JSONL 导出，再转换：\n"
            "  python -m st_director rl export --kind rl --out data/rl_prompts.jsonl\n"
            "  python -c \"import pandas as pd, json; "
            "pd.DataFrame([json.loads(l) for l in open('data/rl_prompts.jsonl')])"
            ".to_parquet('data/rl_prompts.parquet')\""
        ) from err

    rows = []
    for index, session in enumerate(sessions):
        rows.append(
            {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": "（占位：真正的 prompt 由环境在 rollout 时给出）"}],
                "extra_info": {"session": index, "turns": len(session)},
                "env_kwargs": {"session": index},
            }
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)
    return len(rows)


def dry_run(sessions: list[list[Turn]], policy, *, max_steps: int = 0) -> dict:
    """按 verl 的调用方式把一条轨迹走一遍，验证接口对得上（不训练、不需要 GPU）。

    `policy` 是 `obs_text -> 动作文本` 的可调用对象（真实训练里是 actor rollout）。
    """
    manager = StDirectorEnvManager(sessions)
    observations, infos = manager.reset(kwargs=[{"session": i} for i in range(len(sessions))])
    trace: list[dict] = []
    steps = 0
    while True:
        texts = observations["text"]
        actions = [policy(text) if text else "" for text in texts]
        next_observations, rewards, dones, infos = manager.step(actions)
        trace.append(
            {
                "step": steps,
                "obs_chars": [len(t) for t in texts],
                "rewards": [float(r) for r in rewards],
                "dones": [bool(d) for d in dones],
                "action_valid": [info.get("action_valid") for info in infos],
            }
        )
        steps += 1
        observations = next_observations
        if all(bool(d) for d in dones) or (max_steps and steps >= max_steps):
            break
    return {
        "steps": steps,
        "envs": len(sessions),
        "trace": trace,
        "episode_rewards": [float(sum(step["rewards"][i] for step in trace)) for i in range(len(sessions))],
        "episode_lengths": [
            sum(1 for step in trace if not step["dones"][i] or step is trace[-1]) for i in range(len(sessions))
        ],
    }
