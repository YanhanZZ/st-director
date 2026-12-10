"""把轨迹和会话导出成训练数据集。

两种数据集，对应 SEED 的两个阶段：

- **stage-1 SFT**（`export_sft`）：`(轨迹分析输入 -> hindsight skill)`，
  训练目标是让模型学会「看完整条轨迹后提炼可复用指导」。
- **stage-2 RL**（`export_rl_prompts`）：每一轮一个 prompt（和线上抽取器同一个提示词），
  附带 `extra_info`（金标准、违禁词、expect_memory），verl 用它做 rollout 和奖励计算。

格式用 JSONL（标准库能写能读）。verl 训练脚本要 parquet，本地没装 pandas，
所以在 `docs/rl.md` 里给了转换命令。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..memory.extract import build_messages
from .env import Turn
from .skills import build_analyzer_messages, skill_text


def _write_jsonl(path: Path | str, rows: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def export_sft(samples: list[dict], path: Path | str) -> int:
    """samples: `[{"summary": env.summary(), "skill": analyzer 原始输出}, ...]`。

    只导出**格式校验通过**的样本——SEED 也是这么做的（无效标注会污染 SFT）。
    """
    from .skills import validate_skill

    rows: list[dict] = []
    skipped = 0
    for sample in samples:
        ok, payload, _reason = validate_skill(sample.get("skill", ""))
        if not ok:
            skipped += 1
            continue
        rows.append(
            {
                "prompt": build_analyzer_messages(sample["summary"]),
                "response": json.dumps(payload, ensure_ascii=False),
                "skill_text": skill_text(payload),
            }
        )
    written = _write_jsonl(path, rows)
    if skipped:
        print(f"[rl] SFT 导出跳过 {skipped} 条格式不合法的样本")
    return written


def export_rl_prompts(
    sessions: list[list[Turn]],
    path: Path | str,
    *,
    include_assistant: bool = False,
) -> int:
    """每一轮导出一条 prompt。`extra_info` 里带上奖励函数要用的金标准。"""
    rows: list[dict] = []
    for session_index, session in enumerate(sessions):
        for turn_index, turn in enumerate(session, start=1):
            rows.append(
                {
                    "prompt": build_messages(turn.user, turn.assistant, include_assistant=include_assistant),
                    "extra_info": {
                        "session": session_index,
                        "turn": turn_index,
                        "user": turn.user,
                        "assistant": turn.assistant,
                        "facts": turn.facts,
                        "loops": turn.loops,
                        "forbidden": turn.forbidden,
                        "forbidden_loops": turn.forbidden_loops,
                        "expect_memory": turn.expect_memory,
                        "probe": turn.probe,
                    },
                }
            )
    return _write_jsonl(path, rows)
