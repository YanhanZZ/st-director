"""把我们的会话 / 轨迹 / skill 转成 SEED 要的形状。

这个模块**不 import SEED、不 import pandas**——纯函数，本地能单测。
真正依赖 SEED（analyzer 提示词）和 pandas（parquet）的部分在仓库根目录的
`st_director_seed_ext/prepare_data.py`。

三件事：

1. **RL 数据集**：一行一个会话（`env_kwargs={"session": i}`），rollout 时环境按它选会话。
2. **stage-1 SFT 数据集**：`prompt`（SEED analyzer 提示词的**字符串**）→ `response`
   （`{"episode_skill": ..., "step_skills": {"<0-based step>": ...}}`）。
   SEED 的 SFT trainer 把 prompt 当成**一条 user 消息**套 chat template
   （`verl/utils/dataset/sft_dataset.py`），stage-2 的 analyzer 也是一条 user 消息，
   两边格式必须一致——所以我们不能把自己那套 system+user 的 analyzer 提示词直接喂进去。
3. **step 记录**：SEED 的 `build_episode_records` 形状（`step_index` 0-based、
   `observation` = anchor、`response` = 动作原文），本地轨迹按同样的形状重建，
   这样 stage-1 的 prompt 和 stage-2 rollout 出来的 prompt 是同一个函数生成的。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..memory.extract import build_messages
from .env import TERMINAL_INSTRUCTION, Turn, session_from_longhorizon, sessions_from_eval_cases
from .skills import normalize_turn_key, validate_skill
from .verl_adapter import build_anchor_text, build_obs_text, projection

DATA_SOURCE = "st_director"
PLACEHOLDER_PROMPT = "（占位：真正的 prompt 由环境在 rollout 时给出）"
EMPTY_ACTION = json.dumps({"facts": [], "episodes": [], "open_loops": []}, ensure_ascii=False)


# ---------- 会话 <-> JSON ----------


def turn_to_dict(turn: Turn) -> dict:
    return {
        "user": turn.user,
        "assistant": turn.assistant,
        "facts": turn.facts,
        "loops": turn.loops,
        "forbidden": turn.forbidden,
        "forbidden_loops": turn.forbidden_loops,
        "expect_memory": turn.expect_memory,
        "probe": turn.probe,
    }


def turn_from_dict(row: dict) -> Turn:
    return Turn(
        user=str(row.get("user") or ""),
        assistant=str(row.get("assistant") or ""),
        facts=list(row.get("facts") or []),
        loops=list(row.get("loops") or []),
        forbidden=list(row.get("forbidden") or []),
        forbidden_loops=list(row.get("forbidden_loops") or []),
        expect_memory=list(row.get("expect_memory") or []),
        probe=row.get("probe"),
    )


def save_sessions(sessions: list[list[Turn]], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sessions": [[turn_to_dict(turn) for turn in session] for session in sessions]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return len(sessions)


def load_sessions(path: Path | str) -> list[list[Turn]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["sessions"] if isinstance(payload, dict) else payload
    return [[turn_from_dict(row) for row in session] for session in rows]


# ---------- RL 会话 ----------


def build_rl_sessions(
    *,
    turns_per_session: int = 8,
    stride: int = 4,
    include_eval_cases: bool = True,
    longhorizon_limit: int = 0,
) -> list[list[Turn]]:
    """定长会话：长程场景按滑动窗口切 + 评估用例按组拼。

    **为什么要定长**：SEED 用 `episode_rewards >= failure_success_threshold` 判断一条轨迹
    成功还是失败（`ray_trainer._build_seed_traj_success_map`），而 `episode_rewards`
    是整条轨迹的**和**。会话长度不一样，同一个阈值就没有可比性。
    """
    sessions: list[list[Turn]] = []
    turns = session_from_longhorizon(limit=longhorizon_limit or 0)
    step = max(1, stride)
    for start in range(0, max(0, len(turns) - turns_per_session + 1), step):
        chunk = turns[start : start + turns_per_session]
        if len(chunk) == turns_per_session:
            sessions.append(chunk)
    if include_eval_cases:
        from ..eval.report import load_all_cases

        cases = [
            {
                "user": case.user,
                "assistant": case.assistant,
                "facts": case.facts,
                "loops": case.loops,
                "forbidden": case.forbidden,
                "forbidden_loops": case.forbidden_loops,
            }
            for case in load_all_cases()
        ]
        for session in sessions_from_eval_cases(cases, group_size=turns_per_session):
            if len(session) == turns_per_session:
                sessions.append(session)
    return sessions


def split_sessions(
    sessions: list[list[Turn]], *, val_size: int = 2
) -> tuple[list[list[Turn]], list[list[Turn]]]:
    """验证集取最后 `val_size` 个会话（按顺序切，不打乱——会话之间本来也不共享状态）。"""
    val_size = max(0, min(int(val_size), max(0, len(sessions) - 1)))
    return sessions[: len(sessions) - val_size], sessions[len(sessions) - val_size :]


def rl_rows(sessions: list[list[Turn]], *, data_source: str = DATA_SOURCE) -> list[dict]:
    """verl 数据集的行。`prompt` 只是占位，真正的 prompt 由环境在 rollout 时给。"""
    return [
        {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": PLACEHOLDER_PROMPT}],
            "extra_info": {"session": index, "turns": len(session)},
            "env_kwargs": {"session": index},
        }
        for index, session in enumerate(sessions)
    ]


# ---------- stage-1 SFT ----------


def step_records_from_trajectory(
    trajectory: dict,
    *,
    today: str | None = None,
    terminal: bool = True,
) -> list[dict]:
    """把 `collect` 存下来的轨迹重建成 SEED `build_episode_records` 的形状。

    `observation` 是给 analyzer 看的 anchor（含上一轮的结果），`observation_prompt`
    是策略 prompt（只留作调试）。收尾轮是补出来的——本地采集时环境还没有收尾轮，
    但 stage-2 的 rollout 里会有，两边 step 数必须对得上。
    """
    steps = list(trajectory.get("steps") or [])
    records: list[dict] = []
    previous: dict | None = None
    for position, step in enumerate(steps):
        user = str(step.get("user") or "")
        assistant = str(step.get("assistant") or "")
        action = str(step.get("action") or "")
        records.append(
            {
                "step_index": position,
                "observation": build_anchor_text(
                    turn_index=int(step.get("index", position + 1)),
                    user=user,
                    assistant=assistant,
                    previous=previous,
                    legend=position == 0,
                ),
                "observation_prompt": build_obs_text(
                    build_messages(user, assistant, today=today, include_assistant=False),
                    marker=True,
                ),
                "response": action,
                "action_valid": bool(projection([action])[1][0]),
            }
        )
        previous = step
    if terminal:
        records.append(
            {
                "step_index": len(steps),
                "observation": build_anchor_text(
                    turn_index=len(steps) + 1,
                    user="",
                    assistant="",
                    previous=previous,
                    episode={
                        "memory": list(trajectory.get("memory") or []),
                        "ungrounded": list(trajectory.get("ungrounded") or []),
                        "total_reward": float(trajectory.get("total_reward") or 0.0),
                    },
                    terminal=True,
                ),
                "observation_prompt": build_obs_text(
                    [{"role": "system", "content": TERMINAL_INSTRUCTION}],
                    marker=True,
                ),
                "response": EMPTY_ACTION,
                "action_valid": True,
            }
        )
    return records


def to_seed_skill_payload(raw_skill: str, *, turns: int) -> tuple[dict | None, str]:
    """我们的 skill（轮次 1-based）→ SEED 的 schema（step 0-based）。

    SEED 用 `analysis["step_skills"].get(step_idx)` 取当前步的 skill（`ray_trainer.py`），
    `step_idx` 是 0-based 的 step index，而且 `_parse_analysis_response` 只认能 `int()` 的 key——
    「第4轮」这种 key 会被直接丢掉。所以这里必须换算成 0-based 的纯数字。
    """
    ok, payload, reason = validate_skill(raw_skill)
    if not ok or not payload:
        return None, reason
    episode_skill = str(payload.get("episode_skill") or "").strip()
    step_skills: dict[str, str] = {}
    dropped: list[str] = []
    raw_steps = payload.get("step_skills")
    if isinstance(raw_steps, dict):
        for key, value in raw_steps.items():
            text = str(value).strip()
            if not text:
                continue
            try:
                turn = int(normalize_turn_key(key))
            except (TypeError, ValueError):
                dropped.append(str(key))
                continue
            index = turn - 1  # 我们的轮次从 1 开始，SEED 的 step 从 0 开始
            if 0 <= index < turns:
                step_skills[str(index)] = text
            else:
                dropped.append(str(key))
    if not episode_skill and not step_skills:
        return None, "episode_skill 和 step_skills 都是空的"
    result = {"episode_skill": episode_skill, "step_skills": step_skills}
    note = "ok" if not dropped else f"丢掉越界 / 非数字的 step key：{sorted(dropped)[:3]}"
    return result, note


def match_sft_export(
    trajectories: list[dict], export_rows: list[dict]
) -> tuple[list[dict], list[dict]]:
    """把 `rl export --kind sft` 的行（`prompt` / `response`）对回轨迹。

    为什么需要：`data/rl_skills_raw_*.jsonl` 是边算边写的增量日志，可能有写坏的行
    （`data/rl_skills_raw_4b.jsonl` 第 11 行就有一个坏字节），也可能重跑留下重复记录；
    而 `rl_sft_*.jsonl` 是最后一次性导出的，只含通过闸门的样本，更可信——但它没带
    `session` / `rollout`。两边的 prompt 都是 `build_analyzer_messages(summary)`，
    而存下来的轨迹本身就是 `env.summary()`，所以按 prompt 精确匹配是确定的。
    """
    from .skills import build_analyzer_messages

    index: dict[str, dict] = {}
    for trajectory in trajectories:
        key = json.dumps(build_analyzer_messages(trajectory), ensure_ascii=False, sort_keys=True)
        index[key] = trajectory
    matched: list[dict] = []
    unmatched: list[dict] = []
    for row in export_rows:
        key = json.dumps(row.get("prompt"), ensure_ascii=False, sort_keys=True)
        trajectory = index.get(key)
        if trajectory is None:
            unmatched.append({"reason": "prompt 对不上任何轨迹", "response": str(row.get("response"))[:80]})
            continue
        matched.append(
            {
                "session": int(trajectory.get("session", -1)),
                "rollout": int(trajectory.get("rollout", -1)),
                "raw": str(row.get("response") or ""),
                "ok": True,
                "reason": "ok",
            }
        )
    return matched, unmatched


def sft_rows(
    trajectories: list[dict],
    skills: list[dict],
    *,
    prompt_builder,
    success_threshold: float | None = None,
    today: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """stage-1 SFT 的行。`prompt_builder(records, episode_success) -> str` 由调用方注入
    （它要用 SEED 自己的 analyzer 提示词，见 `st_director_seed_ext.prepare_data`）。

    返回 `(rows, skipped)`；`skipped` 里是没能转成 SEED schema 的样本和原因。
    """
    by_key = {(int(item.get("session", -1)), int(item.get("rollout", -1))): item for item in trajectories}
    rows: list[dict] = []
    skipped: list[dict] = []
    # 原始 skill 日志是增量追加的，重跑会留下同一个 (session, rollout) 的多条记录——保留最后一条
    latest: dict[tuple[int, int], dict] = {}
    for skill in skills:
        latest[(int(skill.get("session", -1)), int(skill.get("rollout", -1)))] = skill
    for skill in latest.values():
        if not skill.get("ok"):
            skipped.append({"session": skill.get("session"), "rollout": skill.get("rollout"), "reason": skill.get("reason", "闸门没过")})
            continue
        key = (int(skill.get("session", -1)), int(skill.get("rollout", -1)))
        trajectory = by_key.get(key)
        if trajectory is None:
            skipped.append({"session": key[0], "rollout": key[1], "reason": "找不到对应轨迹"})
            continue
        steps = list(trajectory.get("steps") or [])
        payload, note = to_seed_skill_payload(str(skill.get("raw") or ""), turns=len(steps))
        if payload is None:
            skipped.append({"session": key[0], "rollout": key[1], "reason": note})
            continue
        records = step_records_from_trajectory(trajectory, today=today)
        total_reward = float(trajectory.get("total_reward") or 0.0)
        success = None if success_threshold is None else float(total_reward >= float(success_threshold))
        rows.append(
            {
                "prompt": prompt_builder(records, success),
                "response": json.dumps(payload, ensure_ascii=False),
                "session": key[0],
                "rollout": key[1],
                "turns": len(steps),
                "total_reward": round(total_reward, 3),
                "note": note,
            }
        )
    return rows, skipped
