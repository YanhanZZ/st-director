# SEED 接线（GPU 侧）

把我们的记忆抽取环境接到 SEED（verl-agent）上跑两阶段训练。**这一层没有在 GPU 上实测过**——
本地的验证只到「形状对得上、parquet 能生成、补丁能干净打上」。

## 目录

| 文件 | 作用 |
|---|---|
| `env_manager.py` | 薄壳：`StDirectorEnvManager` → `EnvironmentManagerBase`；`build_st_director_envs(config)` |
| `prepare_data.py` | 生成会话文件 + stage-2 RL parquet + stage-1 SFT parquet |
| `seed_ext.patch` | 给 SEED 的两处小补丁（`make_envs` 分支、skill 插入锚点） |

本地能单测的纯函数都在 `st_director/rl/`（`verl_adapter.py`、`seed_export.py`），
测试在 `tests/test_seed_ext.py` / `tests/test_verl_adapter.py`。

## 顺序

```bash
# 0. 环境：SEED 仓库 + 打过补丁
export SEED_ROOT=/path/to/SEED
bash scripts/seed/install_seed_ext.sh
export PYTHONPATH=/path/to/st-director:$PYTHONPATH
export SEED_EXTRA_PROMPT_ANCHORS=【本轮对话】

# 1. 数据（需要 pandas + pyarrow；sft 还要 SEED 在 --seed-root）
python -m st_director_seed_ext.prepare_data rl  --out-dir data/seed --tokenizer $MODEL_PATH
python -m st_director_seed_ext.prepare_data sft --out-dir data/seed \
    --trajectories data/rl_trajectories.jsonl --sft-export data/rl_sft_4b.jsonl \
    --seed-root $SEED_ROOT --success-threshold 2.7 --tokenizer $MODEL_PATH

# 2. stage-1 SFT：轨迹 -> hindsight skill
SEED_ROOT=$SEED_ROOT MODEL_PATH=$MODELS_ROOT/Qwen3-1.7B bash scripts/seed/run_stage1_sft.sh

# 3. stage-2 RL：先 smoke，再正式
SEED_ROOT=$SEED_ROOT MODEL_PATH=<stage-1 checkpoint> SMOKE=true bash scripts/seed/run_stage2_rl.sh
SEED_ROOT=$SEED_ROOT MODEL_PATH=<stage-1 checkpoint> bash scripts/seed/run_stage2_rl.sh

# 4. 闭环：checkpoint 用我们自己的评估回放测，不要只看 verl 的 loss
```

`prepare_data` 会打印启动脚本要用的环境变量（含建议的 `SEED_FAILURE_SUCCESS_THRESHOLD`）。

## 读源码确认的接线点

| SEED 的要求 | 我们的做法 |
|---|---|
| `main_ppo` 的 `TaskRunner` 是 Ray actor，在自己进程里 `from agent_system.environments import make_envs` | 只能打补丁（`seed_ext.patch`），driver 里 monkeypatch 改不到它 |
| `make_envs` 按 `config.env.env_name` 分发 | `env.env_name=st_director` 走我们的分支 |
| observation 必须是**单个字符串**（`rollout_loop.preprocess_single_sample` 包成一条 user 消息） | `build_obs_text()` 压平 system+user，并加一行 `【本轮对话】` 作锚点 |
| skill 插入按**英文锚点**找位置（`seed/prompting.py`） | 补丁让 `_insert_before_anchor` 额外读 `SEED_EXTRA_PROMPT_ANCHORS`；不设就会追加到 prompt 末尾 |
| analyzer 只拿到每步的 `observation`（= `anchor`）和 `response`，拿不到 `infos` | 奖励分项 / 写进记忆库 / 期末未落地条目**写进 anchor**（策略看不到 anchor）；动作的结果要到下一步才存在，所以每步带「上一轮的结果」，最后加一个**收尾轮**带出轨迹结局 |
| `anchor` 参与 GiGPO 的 step 分组 | SEED 断言 `algorithm.seed.step_advantage_w=0.0`，anchor 只进 analyzer，不参与优势 |
| `infos[i]['is_action_valid']` | 薄壳补上（基类 `step` 也会补，我们自己实现了 `step`） |
| `success_evaluator` 默认读 `info['won']` | 我们没有 `won`，自己实现：期末无未落地 + 每轮平均奖励 ≥ 阈值 |
| SEED 判轨迹失败用 `episode_rewards >= failure_success_threshold`（**和**，不是均值） | 会话做成**定长**（8 轮 + 1 收尾轮），阈值 = 9 × 0.3 = 2.7 |
| stage-1 SFT 的 `prompt` 是**字符串**，trainer 当一条 user 消息套 chat template（`sft_dataset.py`） | 用 SEED 自己的 analyzer 提示词生成 prompt；response 的 `step_skills` key 换成 **0-based 纯数字**（SEED 用 `int()` 解析，`第4轮` 会被丢） |
| stage-2 的 analyzer 也是一条 user 消息（`_seed_prompt_dict_to_text`） | 和 stage-1 同一个函数生成，格式一致 |

## 已知不足 / TODO

- **stage-1 数据是 26 条**，SFT 偏少；要么加 `--rollouts` 重采，要么多切几种会话。
- `data/rl_skills_raw_4b.jsonl` 第 11 行有一个坏字节（增量日志写坏的），所以转换走
  `rl_sft_4b.jsonl` 按 prompt 精确对回轨迹（`match_sft_export`），26/26 对上。
- **成功阈值 0.3/轮是估的**（oracle 0.50、躺平 0.21），没标定；`failed_only` 默认关着。
- analyzer 提示词里 `Task description: (not available)`——SEED 用英文正则从 observation 里找任务描述，
  我们的中文 anchor 命不中。不影响，内容都在 trajectory 里。
- `anchor` 不带 `capture`（该记住的关键词命中）的数值：本地存的轨迹里没这一项，
  写进去 stage-1 和 stage-2 的 prompt 就不一样了。分项全 0 但奖励非 0 时只写一句说明。
- 策略 prompt 实测最长 1884 字符（本地），analyzer prompt 最长 4820 字符；
  真正的 token 数要在训练机上用 `--tokenizer` 确认（`max_prompt_length=4096`、
  SFT `max_length=12288`）。
- 抽取提示词里的日期钉在 `2026-01-01`（`ST_DIRECTOR_TODAY`），否则隔天跑 prompt 会变。
- **没做的事**：角色 as policy 的环境、语义级未落地检测、真实会话做 RL 数据集。
