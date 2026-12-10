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

# SEED 往 prompt 里插 skill 时按**锚点**找位置（`seed/prompting.py` 的
# `_insert_before_anchor` / `_insert_after_task_description`），认识的都是英文锚点
# （`Your task is to:` / `Now it's your turn to`）。我们的提示词是中文，一个都命中不了，
# skill 会被追加到 prompt 末尾（紧贴生成位置）。所以压平时自己放一个标记行，
# 启动脚本用 `SEED_EXTRA_PROMPT_ANCHORS=【本轮对话】` 告诉 SEED 插在这里。
DIALOG_MARKER = "【本轮对话】"


def _split_messages(messages: list[dict]) -> tuple[str, str]:
    system = ""
    user = ""
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "")
        if role == "system" and not system:
            system = content
        elif role == "user" and not user:
            user = content
    return system, user


def build_obs_text(messages: list[dict], *, skill: str = "", marker: bool = False) -> str:
    """把抽取提示词压平成一条 user 消息。

    `skill` 非空时插在 system 和「本轮对话」之间——对应 SEED 的 teacher 分支
    （skill 只在训练时作为 privileged supervision 存在，推理时没有）。

    不能靠 `text.find("对话：")` 找位置：抽取提示词的**例子里**就有「对话：」，
    第一版会把 skill 插进例子中间。直接按消息边界拼就不会错。
    """
    system, user = _split_messages(messages)
    if marker and user:
        user = f"{DIALOG_MARKER}\n{user}"
    parts = [part for part in (system, user) if part]
    if not skill.strip():
        return "\n\n".join(parts)
    block = f"{SKILL_HEADER}\n[{skill.strip()}]"
    head = parts[0] if parts else ""
    tail = "\n\n".join(parts[1:])
    if not head:
        return f"{block}\n\n{tail}" if tail else block
    return f"{head}\n\n{block}" + (f"\n\n{tail}" if tail else "")


# `reward.turn_reward` 的 parts 是**绝对值**，扣分项在求和时才带负号。
# 直接按原样打印会得到「奖励 -0.20（junk=+1.00）」这种读起来像加分的句子，所以这里补上符号。
PENALTY_PARTS = frozenset({"forbidden", "guard_drop", "parse_error", "junk", "ungrounded_step"})

# SEED 的 analyzer 提示词是通用的（只有 Observation / Response / Action valid），
# 不认识我们的奖励分项。anchor 只有 analyzer 看得到，所以把说明写在第 0 步的 anchor 里。
ANALYZER_LEGEND = (
    "（复盘说明：每一步的 Observation 末尾会带「上一轮的结果」。"
    "「奖励」后面的分项是上一轮的打分明细——recall / precision / empty_correct 是加分，"
    "forbidden / guard_drop / parse_error / junk / ungrounded_step 是扣分（已写成负数）；"
    "guard_drop 表示写出来的东西被护栏拦掉了，等于白写；"
    "「写进记忆库」是护栏之后真正落库的内容；最后一步会给出整条轨迹未落地的记忆条目——"
    "那是用户没说过、只在助手回复里出现的内容，最严重。）"
)


def _format_parts(parts: dict | None) -> str:
    items: list[str] = []
    for key, value in (parts or {}).items():
        magnitude = float(value)
        if abs(magnitude) <= 1e-9:
            continue
        signed = -abs(magnitude) if key in PENALTY_PARTS else magnitude
        items.append(f"{key}={signed:+.2f}")
    return "，".join(items) or "全 0"


def build_anchor_text(
    *,
    turn_index: int,
    user: str,
    assistant: str = "",
    previous: dict | None = None,
    episode: dict | None = None,
    terminal: bool = False,
    legend: bool = False,
) -> str:
    """analyzer 看的「裸 observation」（SEED 的 `anchor`）。

    SEED 的 analyzer 只拿到每一步的 `observation`（= anchor）和 `response`（= 动作原文），
    拿不到 `infos`——所以奖励分项、写进记忆库的内容、期末的未落地条目必须由我们
    **写进 anchor**。anchor 不进策略的 prompt（策略看的是 `text` / `text_base`），
    所以这里放奖励信息不会泄题。

    动作的结果在**下一步**才存在，所以每一步的 anchor 带上「上一轮的结果」；
    最后一轮的结果和期末未落地条目由收尾轮（`env.terminal_turn`）带出来。
    """
    lines: list[str] = []
    if legend:
        lines.append(ANALYZER_LEGEND)
        lines.append("")
    if terminal:
        lines.append("会话结束（这一轮没有新的对话）")
    else:
        lines.append(f"第 {turn_index} 轮")
        lines.append(f"用户：{user}")
        if assistant:
            lines.append(f"助手：{assistant}")
    if previous:
        lines.append("")
        lines.append(f"上一轮（第 {previous.get('index')} 轮）的结果：")
        parts_text = _format_parts(previous.get("parts"))
        reward = float(previous.get("reward", 0.0))
        if parts_text == "全 0" and abs(reward) > 1e-9:
            # 分项全 0 但奖励不是 0：差额来自 capture（该记住的关键词有没有进记忆库）。
            # 不把 capture 的数值写进来，是因为本地存的轨迹里没有这一项，写了 stage-1 和 stage-2 的 prompt 就不一样了。
            parts_text = "分项全 0；差额是「该记住的关键词命中记忆库」的加分"
        lines.append(f"奖励 {reward:+.2f}（{parts_text}）")
        written = previous.get("written") or []
        lines.append("写进记忆库：" + ("；".join(str(item) for item in written) if written else "（无）"))
    if episode:
        lines.append("")
        lines.append("轨迹末尾：")
        lines.append(
            f"总奖励 {float(episode.get('total_reward', 0.0)):+.2f}，"
            f"期末记忆库 {len(episode.get('memory') or [])} 条"
        )
        ungrounded = episode.get("ungrounded") or []
        if ungrounded:
            lines.append("未落地的记忆条目（用户没说过、只在助手回复里出现）：")
            lines.extend(f"- {item}" for item in ungrounded)
        else:
            lines.append("未落地的记忆条目：（无）")
    return "\n".join(lines)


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
        today: str | None = None,
        max_steps: int = 0,
        marker: bool = False,
        rich_anchor: bool = False,
        terminal_turn: bool = False,
    ):
        self.sessions = sessions
        self.weights = weights
        self.guards = dict(DEFAULT_GUARDS if guards is None else guards)
        self.include_assistant = include_assistant
        self.ungrounded_penalty = ungrounded_penalty
        self.capture_bonus = capture_bonus
        # 抽取提示词里带「今天是 X」——不钉住的话，同一份数据隔天跑出来的 prompt 就不一样了
        self.today = today
        self.max_steps = int(max_steps or 0)
        self.marker = bool(marker)
        self.rich_anchor = bool(rich_anchor)
        self.terminal_turn = bool(terminal_turn)
        self.envs: list[ExtractionSessionEnv] = []
        self.session_of_env: list[int] = []

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    # ---------- 生命周期 ----------

    def reset(self, kwargs=None, *, num_envs: int = 0) -> tuple[dict, list[dict]]:
        """kwargs 是数据集每行的 `env_kwargs`。

        支持 `{"session": i}` 选会话；没给就按顺序分配。**行数决定环境数**——
        SEED 的 rollout 按 batch 大小调 `step(text_actions)`，两边必须一致。

        `kwargs` 在 verl 里是 `non_tensor_batch.pop('env_kwargs')`，也就是 **numpy object 数组**
        （不是 list），所以这里不能写 `isinstance(kwargs, list)`——那样会退化成「按会话数建环境」，
        和 batch 大小对不上。`num_envs` 是没有 `env_kwargs` 列时的兜底。
        """
        self.envs = []
        self.session_of_env = []
        if kwargs is None:
            rows: list = []
        elif isinstance(kwargs, dict):
            rows = [kwargs]
        else:
            rows = list(kwargs)
        if not rows:
            rows = [{}] * max(1, int(num_envs) or len(self.sessions))
        for index in range(len(rows)):
            row = rows[index] if index < len(rows) and isinstance(rows[index], dict) else {}
            session_index = int(row.get("session", index)) % len(self.sessions)
            self.session_of_env.append(session_index)
            turns = self.sessions[session_index]
            if self.max_steps > 0:
                turns = turns[: self.max_steps]
            env = ExtractionSessionEnv(
                turns,
                weights=self.weights,
                guards=self.guards,
                ungrounded_penalty=self.ungrounded_penalty,
                capture_bonus=self.capture_bonus,
                include_assistant=self.include_assistant,
                today=self.today,
                terminal_turn=self.terminal_turn,
            )
            env.reset()
            self.envs.append(env)
        infos = [
            {"session": self.session_of_env[i], "turn": 0, "turns": len(self.envs[i].turns)}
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
                infos.append(
                    {
                        "action_valid": valids[index],
                        "is_action_valid": bool(valids[index]),
                        "turn": env.index,
                        "episode": env.summary(),
                    }
                )
                continue
            result = env.step(actions[index])
            rewards.append(float(result["reward"]))
            dones.append(bool(result["done"]))
            info = {
                "action_valid": valids[index],
                # SEED 的 rollout 读 `is_action_valid`（base.py 的 step 会补这个 key）
                "is_action_valid": bool(valids[index]),
                "turn": env.index,
                "reward_parts": result["info"].get("parts"),
                "written": result["info"].get("written"),
                "capture": result["info"].get("capture"),
                "terminal": bool(result["info"].get("terminal", False)),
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
            text = build_obs_text(messages, marker=self.marker)
            texts.append(text)
            anchors.append(self._anchor(env, text))
        return {"text": texts, "text_base": texts, "image": None, "anchor": anchors}

    def _anchor(self, env: ExtractionSessionEnv, text: str) -> str:
        """`rich_anchor=False` 时 anchor 就是策略 prompt（本地干跑用）。

        `rich_anchor=True` 时换成给 analyzer 看的裸 observation：当前轮的用户 / 助手
        + 上一轮的结果（奖励分项、写进记忆库的内容）+ 收尾轮的期末未落地条目。
        SEED 的 step_advantage_w 必须为 0（`ray_trainer.py` 里有断言），
        所以 anchor 只进 analyzer，不参与优势计算。
        """
        if not self.rich_anchor:
            return text
        turn = env.turns[env.index]
        previous = env.history[-1] if env.history else None
        episode = None
        if turn.terminal:
            # 收尾轮的 anchor 顺手把整条轨迹的结局带出来（未落地罚分在这一步结算）
            ungrounded = env.ungrounded()
            episode = {
                "memory": list(env.memory),
                "ungrounded": ungrounded,
                "total_reward": sum(float(item["reward"]) for item in env.history),
            }
        return build_anchor_text(
            turn_index=env.index + 1,
            user=turn.user,
            assistant=turn.assistant,
            previous=previous,
            episode=episode,
            terminal=turn.terminal,
            legend=env.index == 0,
        )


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
