"""采轨迹 + 起草 hindsight skill，产出真实的 stage-1 SFT 数据集。

SEED 的 stage-1：base policy 采一批轨迹 → analyzer 对每条**完成**轨迹写 hindsight skill →
只保留格式校验通过的样本 → SFT。

这里照做，两点不同：

1. **actor 和 analyzer 都用本机 1.7B**（SEED 论文用外部大模型当 analyzer 做 stage-1，
   stage-2 才让策略自己当 analyzer）。本地没有更大的模型，但 1.7B 起草的 skill
   质量如何**是可测的**——`validate_skill` 过的比例、以及后面 SFT 完跑评估看涨不涨。
2. **采样要有多样性**：线上抽取器 temperature=0（可复现），采集时用 0.7，
   否则每个任务 K 条轨迹全都一样，SFT 数据集就退化成一条。

会话来源：`build_sessions()` 把 40 轮长程切成小段 + 把评估用例按组拼起来。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Config
from ..memory.extract import call_llm
from ..upstream import resolve_model
from .env import Turn, rollout, session_from_longhorizon, sessions_from_eval_cases
from .skills import build_analyzer_messages, skill_reward, validate_skill

DEFAULT_TEMPERATURE = 0.7


def make_actor(config: Config, *, model: str = "", temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = 600):
    """抽取器策略：messages -> 抽取 JSON。"""
    resolved = resolve_model(config, model or config.memory_model or (config.model_ids[0] if config.model_ids else None))

    def actor(messages: list[dict]) -> str:
        return call_llm(config, messages, model=resolved, max_tokens=max_tokens, temperature=temperature)

    return actor


def make_analyzer(
    config: Config, *, model: str = "", temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = 2048
):
    """analyzer 的 max_tokens 给到 2048：4B 的思考会吃掉上千 token，给少了正文直接空。"""
    """analyzer：完整轨迹 -> hindsight skill（JSON）。"""
    resolved = resolve_model(config, model or (config.model_ids[0] if config.model_ids else None))

    def analyzer(messages: list[dict]) -> str:
        return call_llm(config, messages, model=resolved, max_tokens=max_tokens, temperature=temperature)

    return analyzer


def build_sessions(
    *,
    longhorizon_chunk: int = 8,
    longhorizon_limit: int = 0,
    include_eval_cases: bool = True,
    group_size: int = 8,
    eval_cases: list[dict] | None = None,
) -> list[list[Turn]]:
    """长程切段 + 评估用例分组。"""
    sessions: list[list[Turn]] = []
    turns = session_from_longhorizon(limit=longhorizon_limit or 0)
    for start in range(0, len(turns), longhorizon_chunk):
        chunk = turns[start : start + longhorizon_chunk]
        if len(chunk) >= 2:  # 单轮不成轨迹
            sessions.append(chunk)
    if include_eval_cases:
        if eval_cases is None:
            from ..eval.report import load_all_cases

            eval_cases = [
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
        sessions.extend(sessions_from_eval_cases(eval_cases, group_size=group_size))
    return sessions


def draft_skill(analyzer, summary: dict, *, retries: int = 2) -> tuple[str, bool, str, int]:
    """让 analyzer 写 hindsight skill，被质量闸门拒了就带着原因让它重写。

    返回 (原始输出, 是否通过, 原因, 尝试次数)。1.7B 第一遍经常把同一条建议抄到每一轮，
    直接丢掉会让产出率掉到 0；带反馈重试是 SEED 之外我们自己加的一步，
    因为本地的 analyzer 比论文里的外部大模型弱得多。
    """
    messages = build_analyzer_messages(summary)
    raw = ""
    reason = "analyzer 没跑起来"
    ok = False
    attempts = 0
    while attempts <= retries:
        attempts += 1
        try:
            raw = analyzer(messages)
        except Exception as err:  # 上游超时 / 空正文：当成一次失败重试，不能让整批采集崩掉
            reason = f"analyzer 出错：{type(err).__name__}: {err}"
            messages = [
                *build_analyzer_messages(summary),
                {"role": "user", "content": "上一次调用失败了，请重新输出完整的 JSON。"},
            ]
            continue
        ok, _payload, reason = validate_skill(raw, summary=summary)
        if ok:
            break
        messages = [
            *messages,
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": f"上面这份输出被拒了，原因：{reason}。请只根据轨迹重写一份，"
                "注意 step_skills 只写确实扣了分的轮次、每条只针对一个具体问题、不要重复。",
            },
        ]
    return raw, ok, reason, attempts


def collect(
    config: Config,
    *,
    sessions: list[list[Turn]],
    rollouts: int = 2,
    actor=None,
    analyzer=None,
    on_progress=None,
    retries: int = 2,
) -> dict:
    """对每个会话采 `rollouts` 条轨迹，每条让 analyzer 写 hindsight skill。

    返回 `{"samples": [...], "trajectories": [...], "stats": {...}}`。
    samples 可以直接喂给 `export.export_sft`；trajectories 留给 stage-2 和事后分析。

    `retries` 是被质量闸门拒掉后带反馈重写的次数（0 = 不重试）。
    """
    actor = actor or make_actor(config)
    analyzer = analyzer or make_analyzer(config)

    samples: list[dict] = []
    trajectories: list[dict] = []
    invalid: list[dict] = []
    skills: list[dict] = []  # 每次尝试的原始输出，存盘后可以离线重校验
    rewards: list[float] = []
    total_attempts = 0

    total = len(sessions) * rollouts
    done = 0
    for session_index, session in enumerate(sessions):
        for k in range(rollouts):
            done += 1
            result = rollout(actor, session)
            summary = result["summary"]
            rewards.append(summary["total_reward"])
            trajectories.append({"session": session_index, "rollout": k, **summary})

            raw_skill, ok, reason, attempts = draft_skill(analyzer, summary, retries=retries)
            payload = validate_skill(raw_skill, summary=summary)[1]
            scored = skill_reward(raw_skill)
            total_attempts += attempts
            skills.append(
                {
                    "session": session_index,
                    "rollout": k,
                    "raw": raw_skill,
                    "ok": ok,
                    "reason": reason,
                    "attempts": attempts,
                }
            )
            if ok:
                samples.append({"summary": summary, "skill": raw_skill, "payload": payload})
            else:
                invalid.append({"session": session_index, "rollout": k, "reason": reason, "raw": raw_skill[:400]})

            if on_progress:
                on_progress(
                    {
                        "done": done,
                        "total": total,
                        "session": session_index,
                        "rollout": k,
                        "reward": summary["total_reward"],
                        "skill_ok": ok,
                        "reason": reason,
                        "attempts": attempts,
                        "skill_reward": scored["reward"],
                    }
                )

    stats = {
        "sessions": len(sessions),
        "rollouts": rollouts,
        "trajectories": len(trajectories),
        "skills_valid": len(samples),
        "skills_invalid": len(invalid),
        "analyzer_attempts": total_attempts,
        "reward_mean": sum(rewards) / len(rewards) if rewards else None,
        "reward_min": min(rewards) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
        "invalid_reasons": _count_reasons(invalid),
    }
    return {
        "samples": samples,
        "trajectories": trajectories,
        "invalid": invalid,
        "skills": skills,
        "stats": stats,
    }


def revalidate(trajectories: list[dict], skills: list[dict]) -> dict:
    """离线重校验：不调模型，只拿存下来的原始 skill 和轨迹重新过一遍闸门。

    改闸门（比如这次修 key 归一化）之后不用重跑 1.7B，直接重算。
    """
    summaries = {(item["session"], item["rollout"]): item for item in trajectories}
    samples: list[dict] = []
    invalid: list[dict] = []
    for record in skills:
        key = (record.get("session"), record.get("rollout"))
        summary = summaries.get(key)
        if summary is None:
            invalid.append({**record, "reason": "找不到对应的轨迹"})
            continue
        ok, payload, reason = validate_skill(record.get("raw", ""), summary=summary)
        if ok:
            samples.append({"summary": summary, "skill": record["raw"], "payload": payload})
        else:
            invalid.append({**record, "reason": reason})
    return {
        "samples": samples,
        "invalid": invalid,
        "stats": {
            "trajectories": len(trajectories),
            "skills_valid": len(samples),
            "skills_invalid": len(invalid),
            "invalid_reasons": _count_reasons(invalid),
        },
    }


def redraft(
    config: Config,
    trajectories: list[dict],
    *,
    analyzer=None,
    retries: int = 2,
    on_progress=None,
    skills_path: Path | str | None = None,
) -> dict:
    """只重跑 analyzer（轨迹用存下来的），省掉 actor 的开销。

    `skills_path` 给了就**每条算完立刻追加写盘**——4B 一条要 30-50 秒，
    整批跑十几分钟，中途被打断就全丢了（第一次就是这么丢的）。
    """
    analyzer = analyzer or make_analyzer(config)
    skills: list[dict] = []
    handle = None
    if skills_path is not None:
        path = Path(skills_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("w", encoding="utf-8")
    try:
        for index, summary in enumerate(trajectories, start=1):
            raw, ok, reason, attempts = draft_skill(analyzer, summary, retries=retries)
            record = {
                "session": summary.get("session", index - 1),
                "rollout": summary.get("rollout", 0),
                "raw": raw,
                "ok": ok,
                "reason": reason,
                "attempts": attempts,
            }
            skills.append(record)
            if handle is not None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            if on_progress:
                on_progress(
                    {"done": index, "total": len(trajectories), "ok": ok, "reason": reason, "attempts": attempts}
                )
    finally:
        if handle is not None:
            handle.close()
    result = revalidate(trajectories, skills)
    result["skills"] = skills  # 原始输出全留着，改闸门后可以离线 revalidate
    return result


def write_skills(skills: list[dict], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in skills:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(skills)


def read_jsonl(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _count_reasons(invalid: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in invalid:
        key = item["reason"].split("（")[0]
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_trajectories(trajectories: list[dict], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in trajectories:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(trajectories)
