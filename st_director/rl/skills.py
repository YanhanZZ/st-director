"""Hindsight skill：从**完整轨迹**里提炼「下次该怎么做」。

对应 SEED 的两个角色：同一个 checkpoint 既当策略（采样轨迹），又当 analyzer
（对完成后的轨迹生成 hindsight skill）。skill 只在训练时作为 privileged supervision 存在，
推理时不需要 skill bank、不需要检索、也不需要在 prompt 里挂 skill。

这里提供本地能做的部分：

- `build_analysis_input` —— 把一条轨迹序列化成 analyzer 的输入
- `build_analyzer_messages` —— analyzer 的提示词（要求输出 JSON：episode_skill + step_skills）
- `validate_skill` —— 格式校验（SEED 只保留校验通过的样本进 SFT 数据集）
- `skill_reward` —— analyzer 自己的奖励（格式项；`downstream_gain` 上 GPU 后才有）

**为什么这个项目的 hindsight skill 特别好写**：我们已经有一串被评估抓出来的失败模式
（瞬时状态被当长期事实、言语行为当事实、第三方信息写成用户事实、照抄提示词例子、
习惯当待办、编造 due、kind 标错）。它们本来就是「看完整个会话才说得出来」的修正规则。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

MAX_SKILL_CHARS = 1200

SKILL_INSTRUCTION = """你在复盘一条**已经完成**的抽取轨迹。轨迹里每一轮都有：用户说了什么、
策略抽出了什么、这一轮得了多少分（各分项）、写进记忆库的是什么。

## 奖励分项的含义（判断「哪里做错了」要靠它）

- `recall` / `precision`：金标准事实 / 待办有没有抽到、抽的有没有多余的（越高越好）
- `empty_correct`：这一轮本来就不该抽，抽空了是对的
- `forbidden`：抽到了违禁内容（瞬时状态这类），扣分
- `guard_drop`：**写出来的东西被护栏拦掉了**——等于做了无用功，扣分
- `parse_error`：输出不是合法 JSON，扣分
- 轨迹末尾的「未落地记忆条目」：用户没说过、只在助手回复里出现过，却被写进了记忆库——
  这是最严重的错误，会自我强化（下一轮被注入，角色当成真的再用一次）

## 你要输出什么

只输出 JSON，不要任何解释：
{"episode_skill": "一到三句话，整条轨迹层面下次该怎么做",
 "step_skills": {"<轮次>": "这一轮具体该改什么"}}

规则：
1. **只根据这条轨迹写**。轨迹里没出现的问题不要写（不要写通用建议）。
2. 成功的地方写「为什么这样有效」，失败的地方写「下次该避开什么」——要能迁移到别的会话。
3. 写**做法**，不写事实：不要写「用户喜欢咖啡」，要写「用户表达偏好时用 user_preference，谓词写喜欢/讨厌」。
4. `step_skills` **只写这一轮确实扣了分的轮次**（分项里有 `forbidden` / `guard_drop` /
   `parse_error`，或者该记住的关键词没进记忆库）。全对的轮次不要写。
5. **同一条建议不要抄到多个轮次**——最多 3 条，每条针对一个具体问题。
6. 如果有未落地记忆条目，必须指出它是怎么混进去的。
7. 总长度不超过 1200 字。"""

MAX_STEP_SKILLS = 3


def build_analysis_input(summary: dict) -> str:
    """把 `env.summary()` 的结果序列化成 analyzer 的输入。"""
    lines = [f"轨迹共 {summary.get('turns', 0)} 轮，总奖励 {summary.get('total_reward', 0):.2f}", ""]
    for step in summary.get("steps") or []:
        parts = step.get("parts") or {}
        nonzero = "，".join(f"{k}={v:+.2f}" for k, v in parts.items() if abs(float(v)) > 1e-9) or "全 0"
        lines.append(f"## 第 {step.get('index')} 轮")
        lines.append(f"用户：{step.get('user', '')}")
        if step.get("assistant"):
            lines.append(f"助手：{step['assistant']}")
        lines.append(f"策略输出：{step.get('action', '')}")
        lines.append(f"奖励：{step.get('reward', 0):+.2f}（{nonzero}）")
        written = step.get("written") or []
        lines.append("写进记忆库：" + ("；".join(written) if written else "（无）"))
        lines.append("")
    memory = summary.get("memory") or []
    lines.append("## 期末记忆库")
    lines.extend(f"- {item}" for item in memory) if memory else lines.append("（空）")
    ungrounded = summary.get("ungrounded") or []
    if ungrounded:
        lines.append("")
        lines.append("## 未落地的记忆条目（用户没说过、只在助手回复里出现）")
        lines.extend(f"- {item}" for item in ungrounded)
    return "\n".join(lines)


def build_analyzer_messages(summary: dict) -> list[dict]:
    """analyzer 的输入消息。stage-1 SFT 和 stage-2 的同步 analyzer 都用它。"""
    return [
        {"role": "system", "content": SKILL_INSTRUCTION},
        {"role": "user", "content": build_analysis_input(summary)},
    ]


def _parse_json(raw: str) -> dict | None:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def skill_text(payload: dict) -> str:
    """把 episode_skill + step_skills 拼成一段文本（teacher 分支要注入的就是它）。"""
    parts = [str(payload.get("episode_skill") or "").strip()]
    step_skills = payload.get("step_skills")
    if isinstance(step_skills, dict):
        parts.extend(str(v).strip() for _, v in sorted(step_skills.items(), key=lambda kv: str(kv[0])))
    return "\n".join(p for p in parts if p)


def normalize_turn_key(key) -> str:
    """把 step_skills 的 key 归一化成纯轮次号。

    analyzer 会写成 `"4"`、`"第4轮"`、`"第 4 轮"`、`"4.0"` 各种形式。
    第一版直接拿字符串比，结果 28 条里 22 条被**假拒绝**——闸门把 key 格式当成了
    「指向没问题的轮次」。
    """
    import re

    match = re.search(r"\d+", str(key))
    return match.group(0) if match else str(key).strip()


def turns_with_issues(summary: dict) -> set[str]:
    """哪些轮次确实有问题（值得写 step_skill）。"""
    bad: set[str] = set()
    for step in summary.get("steps") or []:
        parts = step.get("parts") or {}
        # 分项要和奖励函数一致：analyzer 会指出「把『用户的名字未知』写进记忆」，
        # 奖励不罚这一轮的话，闸门就会把正确的 skill 拒掉。
        if any(
            float(parts.get(key, 0.0)) > 0
            for key in ("forbidden", "guard_drop", "parse_error", "junk", "ungrounded_step")
        ):
            bad.add(str(step.get("index")))
    return bad


# 允许 analyzer 指出最多这么多条「奖励没测到」的问题。
# 奖励是词法判定（二元组），analyzer 会看到语义问题——
# 比如「用户记得家猫的名称」这种未落地条目，二元组判据因为「家猫」在用户话里出现过而漏掉。
# 完全不允许的话，好 skill 会被误杀；完全放开的话，1.7B 又会把建议抄到每一轮。
MAX_UNVERIFIED_STEP_SKILLS = 1


def validate_skill(
    raw: str,
    *,
    max_chars: int = MAX_SKILL_CHARS,
    summary: dict | None = None,
    max_step_skills: int = MAX_STEP_SKILLS,
    max_unverified: int = MAX_UNVERIFIED_STEP_SKILLS,
) -> tuple[bool, dict, str]:
    """校验。返回 (是否通过, 解析结果, 原因)。SEED 只把通过的样本留进 SFT 数据集。

    给了 `summary` 就额外做**质量闸门**（第一版只查格式，结果 1.7B 把同一条建议抄了 8 遍、
    还写了轨迹里根本不存在的通用建议）：

    - step_skills 不能有重复文本
    - step_skills 最多 `max_step_skills` 条（逼它挑重点）
    - step_skills 只能指向**确实有问题**的轮次
    """
    payload = _parse_json(raw)
    if payload is None:
        return False, {}, "输出不是合法 JSON"
    text = skill_text(payload)
    if not text.strip():
        return False, payload, "episode_skill 和 step_skills 都是空的"
    if len(text) > max_chars:
        return False, payload, f"skill 太长（{len(text)} > {max_chars} 字）"

    step_skills = payload.get("step_skills")
    if isinstance(step_skills, dict) and step_skills:
        values = [str(v).strip() for v in step_skills.values()]
        if len(set(values)) < len(values):
            return False, payload, "step_skills 里有重复的建议（同一句抄了多轮）"
        if len(step_skills) > max_step_skills:
            return False, payload, f"step_skills 太多（{len(step_skills)} > {max_step_skills}），没挑重点"
        if summary is not None:
            # 轨迹里没有任何有问题的轮次时，任何 step_skill 都是无中生有——
            # 所以这里不能写 `if bad:`（那会让「全对轨迹 + 乱写 step_skill」漏过去）。
            bad = {normalize_turn_key(k) for k in turns_with_issues(summary)}
            unknown = [k for k in step_skills if normalize_turn_key(k) not in bad]
            if len(unknown) > max_unverified:
                return (
                    False,
                    payload,
                    f"step_skills 有 {len(unknown)} 条指向了没测到问题的轮次：{sorted(unknown)[:3]}",
                )
    return True, payload, "ok"


@dataclass(frozen=True)
class SkillRewardConfig:
    valid_json_bonus: float = 0.2
    non_empty_bonus: float = 0.2
    too_long_penalty: float = 0.2
    downstream_gain_coef: float = 1.0
    max_chars: int = MAX_SKILL_CHARS


def skill_reward(
    raw: str,
    *,
    downstream_gain: float | None = None,
    config: SkillRewardConfig = SkillRewardConfig(),
) -> dict:
    """analyzer 自己这一步的奖励。

    `downstream_gain` 是 SEED 的核心项：注入 skill 后同一批动作 token 的 log-prob 提升了多少。
    本地算不出来（要两次前向 + 梯度），所以留成可选——没有它就只给格式项，
    上 GPU 之后接 SEED 的 `compute_skill_gen_reward`。
    """
    ok, payload, reason = validate_skill(raw, max_chars=config.max_chars)
    parts = {
        "valid_json": config.valid_json_bonus if payload else 0.0,
        "non_empty": config.non_empty_bonus if (payload and skill_text(payload).strip()) else 0.0,
        "too_long": -config.too_long_penalty if "太长" in reason else 0.0,
        "downstream_gain": 0.0,
    }
    if downstream_gain is not None:
        parts["downstream_gain"] = config.downstream_gain_coef * float(downstream_gain)
    return {"reward": sum(parts.values()), "parts": parts, "ok": ok, "reason": reason, "payload": payload}
