"""把我们的数据转成 SEED 训练要的文件。

```bash
# stage-2 RL：会话文件 + verl 数据集
python -m st_director_seed_ext.prepare_data rl --out-dir data/seed

# stage-1 SFT：轨迹 + 已导出的 skill -> SEED analyzer 提示词的 prompt/response
python -m st_director_seed_ext.prepare_data sft --out-dir data/seed \
    --trajectories data/rl_trajectories.jsonl --sft-export data/rl_sft_4b.jsonl \
    --seed-root /path/to/SEED
```

需要 pandas + pyarrow（parquet）。`sft` 还需要 SEED 在 `--seed-root`（要用它自己的
analyzer 提示词——stage-2 的 analyzer 就是用这个提示词问 policy 的，两边必须一字不差）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as err:  # 本项目本体零依赖，parquet 只能在训练机上生成
        raise SystemExit("需要 pandas + pyarrow：pip install pandas pyarrow") from err
    return pd


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _token_lengths(texts: list[str], tokenizer_path: str) -> list[int] | None:
    if not tokenizer_path:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[prepare] 没装 transformers，跳过 token 长度检查")
        return None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    return [len(tokenizer(text)["input_ids"]) for text in texts]


def _report_lengths(name: str, texts: list[str], *, limit: int, tokenizer_path: str) -> None:
    chars = [len(text) for text in texts]
    if not chars:
        return
    print(f"[prepare] {name}：{len(texts)} 条，字符长度 max {max(chars)} / mean {sum(chars) / len(chars):.0f}")
    lengths = _token_lengths(texts, tokenizer_path)
    if lengths is None:
        print(f"[prepare]   （没给 --tokenizer，没法确认是否超过 {limit} token——先在训练机上跑一次）")
        return
    print(f"[prepare]   token 长度 max {max(lengths)} / mean {sum(lengths) / len(lengths):.0f}（上限 {limit}）")
    if max(lengths) > limit:
        print(f"[prepare]   ⚠️ 有 prompt 超过 {limit} token，会被截断（rollout 是左截断，会切掉指令开头）")


# ---------- stage-2 RL ----------


def cmd_rl(args) -> int:
    pd = _require_pandas()
    from st_director.memory.extract import build_messages
    from st_director.rl.seed_export import build_rl_sessions, rl_rows, save_sessions, split_sessions
    from st_director.rl.verl_adapter import build_obs_text

    sessions = build_rl_sessions(
        turns_per_session=args.turns_per_session,
        stride=args.stride,
        include_eval_cases=not args.no_eval_cases,
    )
    if len(sessions) < 2:
        raise SystemExit(f"只造出 {len(sessions)} 个会话，至少要 2 个（1 训练 + 1 验证）")
    train, val = split_sessions(sessions, val_size=args.val_sessions)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_sessions(train, out / "train_sessions.json")
    save_sessions(val, out / "val_sessions.json")
    pd.DataFrame(rl_rows(train)).to_parquet(out / "train.parquet")
    pd.DataFrame(rl_rows(val)).to_parquet(out / "val.parquet")

    print(f"[prepare] train {len(train)} 个会话 / val {len(val)} 个会话，每个 {args.turns_per_session} 轮")
    print(f"[prepare]   -> {out / 'train.parquet'} / {out / 'val.parquet'}")
    print(f"[prepare]   -> {out / 'train_sessions.json'} / {out / 'val_sessions.json'}")

    # 策略 prompt 的长度（数据集里的 prompt 是占位，真正的 prompt 是 rollout 时环境给的）
    prompts = [
        build_obs_text(
            build_messages(turn.user, turn.assistant, today=args.today, include_assistant=False),
            marker=True,
        )
        for session in train
        for turn in session
    ]
    _report_lengths("策略 prompt", prompts, limit=args.max_prompt_length, tokenizer_path=args.tokenizer)

    steps_per_episode = args.turns_per_session + (0 if args.no_terminal_turn else 1)
    threshold = round(steps_per_episode * args.success_reward_per_turn, 2)
    print()
    print("[prepare] 启动脚本要用的环境变量：")
    print(f"  export ST_DIRECTOR_TRAIN_SESSIONS={out / 'train_sessions.json'}")
    print(f"  export ST_DIRECTOR_VAL_SESSIONS={out / 'val_sessions.json'}")
    print(f"  export ST_DIRECTOR_TODAY={args.today}")
    print(f"  export SEED_EXTRA_PROMPT_ANCHORS=【本轮对话】")
    print(f"  # 每个 episode {steps_per_episode} 步（{args.turns_per_session} 轮"
          f"{'' if args.no_terminal_turn else ' + 1 收尾轮'}），"
          f"SEED 用「episode 奖励和 >= 阈值」判失败：")
    print(f"  export SEED_FAILURE_SUCCESS_THRESHOLD={threshold}   # = {steps_per_episode} × {args.success_reward_per_turn}（每轮均值）")
    return 0


# ---------- stage-1 SFT ----------


def cmd_sft(args) -> int:
    pd = _require_pandas()
    from st_director.rl.seed_export import match_sft_export, sft_rows

    seed_root = Path(args.seed_root)
    if not (seed_root / "seed" / "analysis.py").is_file():
        raise SystemExit(f"--seed-root 不像 SEED 仓库（找不到 seed/analysis.py）：{seed_root}")
    sys.path.insert(0, str(seed_root))
    from seed.analysis import SEEDEpisodeAnalyzer

    trajectories = _read_jsonl(Path(args.trajectories))
    export_rows = _read_jsonl(Path(args.sft_export))
    matched, unmatched = match_sft_export(trajectories, export_rows)
    print(f"[prepare] 轨迹 {len(trajectories)} 条，导出 {len(export_rows)} 条，对上 {len(matched)} 条，对不上 {len(unmatched)} 条")
    for item in unmatched[:3]:
        print(f"  对不上：{item}")

    analyzer = SEEDEpisodeAnalyzer(
        backend="openai",  # 只用它的提示词构造函数，不会真的发请求
        max_completion_tokens=args.max_completion_tokens,
        max_step_skills_per_traj=args.max_step_skills,
        skill_mode=args.skill_mode,
        analysis_prompt_version="seed",
        include_episode_summary=False,
    )

    def prompt_builder(records: list[dict], episode_success) -> str:
        prompt = analyzer._build_episode_analysis_prompt(
            steps=records,
            candidate_step_indices=[int(record["step_index"]) for record in records],
            analysis_mode="teacher_bootstrap",
            episode_success=episode_success,
            task_description=None,
        )
        messages = prompt["messages"]
        if len(messages) != 1 or messages[0].get("role") != "user":
            raise RuntimeError("SEED 的 analyzer 提示词不是单条 user 消息，stage-1 的 prompt 格式对不上")
        return str(messages[0]["content"])

    rows, skipped = sft_rows(
        trajectories,
        matched,
        prompt_builder=prompt_builder,
        success_threshold=args.success_threshold,
        today=args.today,
    )
    if not rows:
        raise SystemExit("没有可用的 SFT 样本")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_all.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    rng = random.Random(args.seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    val_size = int(round(len(shuffled) * args.val_ratio))
    if len(shuffled) > 1:
        val_size = max(1, min(val_size, len(shuffled) - 1))
    val_rows, train_rows = shuffled[:val_size], shuffled[val_size:]
    pd.DataFrame(train_rows).to_parquet(out / "sft_train.parquet")
    pd.DataFrame(val_rows).to_parquet(out / "sft_val.parquet")

    print(f"[prepare] SFT 样本 {len(rows)} 条（train {len(train_rows)} / val {len(val_rows)}），跳过 {len(skipped)} 条")
    for item in skipped[:5]:
        print(f"  跳过 session={item.get('session')} rollout={item.get('rollout')}：{item.get('reason')}")
    dropped = [row for row in rows if row.get("note") != "ok"]
    if dropped:
        print(f"[prepare] {len(dropped)} 条的 step key 越界 / 非数字，已丢掉那些 step_skill（episode_skill 保留）")
    _report_lengths(
        "analyzer prompt",
        [row["prompt"] for row in rows],
        limit=args.analysis_context_length,
        tokenizer_path=args.tokenizer,
    )
    print(f"[prepare]   -> {out / 'sft_train.parquet'} / {out / 'sft_val.parquet'} / {out / 'sft_all.jsonl'}")
    print()
    print("[prepare] stage-2 要和这里对齐的配置：")
    print(f"  SEED_SKILL_MODE={args.skill_mode}")
    print(f"  SEED_ANALYSIS_MAX_STEP_SKILLS_PER_TRAJ={args.max_step_skills}")
    print("  SEED_ANALYSIS_INCLUDE_EPISODE_SUMMARY=False")
    print(f"  SEED_ANALYSIS_PROMPT_VERSION=seed")
    if args.success_threshold is None:
        print("  ⚠️ 没给 --success-threshold，prompt 里 episode_success 是 unknown；"
              "stage-2 会按 SEED_FAILURE_SUCCESS_THRESHOLD 标 success/failure，两边分布会不一致")
    else:
        print(f"  SEED_FAILURE_SUCCESS_THRESHOLD={args.success_threshold}（和这里的 --success-threshold 一致）")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prepare_data", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    rl = sub.add_parser("rl", help="stage-2 RL：会话文件 + verl 数据集")
    rl.add_argument("--out-dir", default="data/seed")
    rl.add_argument("--turns-per-session", type=int, default=8)
    rl.add_argument("--stride", type=int, default=4, help="长程场景滑动窗口的步长")
    rl.add_argument("--val-sessions", type=int, default=2)
    rl.add_argument("--no-eval-cases", action="store_true", help="只用长程场景，不用评估用例拼的会话")
    rl.add_argument("--no-terminal-turn", action="store_true", help="不要收尾轮（analyzer 会看不到期末未落地条目）")
    rl.add_argument("--today", default="2026-01-01", help="钉住提示词里的日期")
    rl.add_argument("--success-reward-per-turn", type=float, default=0.3)
    rl.add_argument("--tokenizer", default="", help="模型目录，用来检查 prompt token 长度")
    rl.add_argument("--max-prompt-length", type=int, default=4096)
    rl.set_defaults(func=cmd_rl)

    sft = sub.add_parser("sft", help="stage-1 SFT：轨迹 + skill -> SEED analyzer 提示词格式")
    sft.add_argument("--out-dir", default="data/seed")
    sft.add_argument("--trajectories", required=True)
    sft.add_argument("--sft-export", required=True, help="`rl export --kind sft` 的输出（rl_sft*.jsonl）")
    sft.add_argument("--seed-root", required=True, help="SEED 仓库根目录")
    sft.add_argument("--skill-mode", default="episode_step", choices=["episode_step", "episode_only", "step_only"])
    sft.add_argument("--max-step-skills", type=int, default=3)
    sft.add_argument("--max-completion-tokens", type=int, default=4096)
    sft.add_argument("--success-threshold", type=float, default=None, help="episode 奖励和 >= 它算 success")
    sft.add_argument("--today", default="2026-01-01")
    sft.add_argument("--val-ratio", type=float, default=0.1)
    sft.add_argument("--seed", type=int, default=0)
    sft.add_argument("--tokenizer", default="")
    sft.add_argument("--analysis-context-length", type=int, default=16384)
    sft.set_defaults(func=cmd_sft)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
