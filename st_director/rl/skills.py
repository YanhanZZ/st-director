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

请只根据这条轨迹，总结出**可复用的行为指导**（hindsight skill），不要复述轨迹内容。

只输出 JSON，不要任何解释：
{"episode_skill": "一到三句话，整条轨迹层面下次该怎么做",
 "step_skills": {"<轮次>": "这一轮具体该改什么"}}

规则：
1. 成功的地方写「为什么这样有效」，失败的地方写「下次该避开什么」——要能迁移到别的会话。
2. 不要写「用户喜欢咖啡」这种事实，要写「用户表达偏好时用 user_preference，谓词写喜欢/讨厌」这种**做法**。
3. 如果轨迹里有记忆条目在用户话里找不到依据（未落地），必须指出是怎么混进去的。
4. step_skills 只写真正需要改的轮次，没有就留空对象。
5. 总长度不超过 1200 字。"""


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


def validate_skill(raw: str, *, max_chars: int = MAX_SKILL_CHARS) -> tuple[bool, dict, str]:
    """格式校验。返回 (是否通过, 解析结果, 原因)。SEED 只把通过的样本留进 SFT 数据集。"""
    payload = _parse_json(raw)
    if payload is None:
        return False, {}, "输出不是合法 JSON"
    text = skill_text(payload)
    if not text.strip():
        return False, payload, "episode_skill 和 step_skills 都是空的"
    if len(text) > max_chars:
        return False, payload, f"skill 太长（{len(text)} > {max_chars} 字）"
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
