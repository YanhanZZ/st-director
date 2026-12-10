#!/usr/bin/env bash
# stage-2 RL：SEED（GRPO + hindsight skill teacher + OPD）跑我们的记忆抽取环境。
#
#   SEED_ROOT=... MODEL_PATH=... bash scripts/seed/run_stage2_rl.sh
#   SMOKE=true   ... bash scripts/seed/run_stage2_rl.sh     # 最小规模，先确认能跑通
#   DRY_RUN=true ... bash scripts/seed/run_stage2_rl.sh     # 只打印命令
#
# 薄壳：main_ppo 的参数骨架照抄 SEED 的 examples/seed_trainer/_common/alfworld.sh，
# 换掉 env / 数据路径 / 几个必须为 0 或必须对齐的 SEED 开关。**没有实测过**——
# 第一次先 SMOKE=true。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SEED_ROOT="${SEED_ROOT:?请设置 SEED_ROOT}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/seed}"
TRAIN_PARQUET="${TRAIN_PARQUET:-$DATA_DIR/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-$DATA_DIR/val.parquet}"
MODEL_PATH="${MODEL_PATH:?请设置 MODEL_PATH（stage-1 SFT 的 checkpoint 或基座模型）}"

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export ST_DIRECTOR_TRAIN_SESSIONS="${ST_DIRECTOR_TRAIN_SESSIONS:-$DATA_DIR/train_sessions.json}"
export ST_DIRECTOR_VAL_SESSIONS="${ST_DIRECTOR_VAL_SESSIONS:-$DATA_DIR/val_sessions.json}"
export ST_DIRECTOR_TODAY="${ST_DIRECTOR_TODAY:-2026-01-01}"
# 我们的 prompt 是中文，SEED 找 skill 插入位置时只认英文锚点；没有这个就会追加到末尾
export SEED_EXTRA_PROMPT_ANCHORS="${SEED_EXTRA_PROMPT_ANCHORS:-【本轮对话】}"

# vLLM 的 CuMemAllocator 不兼容 expandable_segments（vllm/device_allocator/cumem.py 里有断言）。
# stage-1 为了躲 OOM 会设这个，stage-2 必须去掉。
if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *expandable_segments* ]]; then
    echo "去掉 PYTORCH_CUDA_ALLOC_CONF 里的 expandable_segments（vLLM 的 memory pool 不兼容）"
    unset PYTORCH_CUDA_ALLOC_CONF
fi
# SEED 的 recipe 也设了这个：容器内存紧张时 ray 的 memory monitor 会把 worker 杀掉
export RAY_DISABLE_MEMORY_MONITOR="${RAY_DISABLE_MEMORY_MONITOR:-1}"

for path in "$TRAIN_PARQUET" "$VAL_PARQUET" "$ST_DIRECTOR_TRAIN_SESSIONS" "$ST_DIRECTOR_VAL_SESSIONS"; do
    [[ -f "$path" ]] || { echo "找不到 $path，先跑 python -m st_director_seed_ext.prepare_data rl" >&2; exit 1; }
done

# ---------- 规模 ----------
SMOKE="${SMOKE:-false}"
if [[ "$SMOKE" == "true" ]]; then
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2}"
    GROUP_SIZE="${GROUP_SIZE:-2}"
    TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
    # smoke 不存 checkpoint：一个 1.7B 的 FSDP ckpt（fp32 权重 + Adam 状态）约 20GB，
    # 很容易把数据盘写满（torch.save 会报 "PytorchStreamWriter failed writing file"）。
    # save_freq=0 时 verl 完全跳过保存（`save_freq > 0` 才存）。
    SAVE_FREQ="${SAVE_FREQ:-0}"
    TEST_FREQ="${TEST_FREQ:-1}"
    VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
else
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4}"
    GROUP_SIZE="${GROUP_SIZE:-8}"
    TOTAL_EPOCHS="${TOTAL_EPOCHS:-40}"
    SAVE_FREQ="${SAVE_FREQ:-5}"
    # 只保留最近 1 个 actor checkpoint（每个约 20GB）；要留着对比就调大
    MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-1}"
    TEST_FREQ="${TEST_FREQ:-5}"
    VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
fi

# train_batch_size 不能超过数据集行数（一行一个会话）
train_rows="$(python3 -c "import pandas as pd, sys; print(len(pd.read_parquet(sys.argv[1])))" "$TRAIN_PARQUET")"
val_rows="$(python3 -c "import pandas as pd, sys; print(len(pd.read_parquet(sys.argv[1])))" "$VAL_PARQUET")"
if (( TRAIN_BATCH_SIZE > train_rows )); then
    echo "TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE 超过数据集行数 $train_rows，夹到 $train_rows"
    TRAIN_BATCH_SIZE="$train_rows"
fi
if (( VAL_BATCH_SIZE > val_rows )); then
    VAL_BATCH_SIZE="$val_rows"
fi

MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-1}"

N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}"

# ---------- 我们环境的形状 ----------
# 每个会话 8 轮 + 1 个收尾轮 = 9 步。
# 注意 rollout 循环是 `for _step in range(config.env.max_steps)`（rollout_loop.py:758），
# 是**硬上限**：设 8 会把收尾轮切掉，analyzer 就看不到最后一轮的结果和期末未落地条目
# （smoke 实测 episode/length=8、teacher_batch_size=4×8 就是这个症状）。
MAX_STEPS="${MAX_STEPS:-9}"
# 策略 prompt = 抽取指令 + 本轮对话。指令本身就有 1500+ 字，左截断会切掉指令开头，
# 所以给宽一点；prepare_data rl --tokenizer 会打印真实长度。
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"
ENABLE_THINKING="${ENABLE_THINKING:-False}"

# ---------- SEED 开关 ----------
SEED_MODE="${SEED_MODE:-mean_std_norm}"
SEED_SKILL_MODE="${SEED_SKILL_MODE:-episode_step}"        # stage-1 数据里有 step_skills
SEED_SKILL_TEACHER_MODE="${SEED_SKILL_TEACHER_MODE:-step_priority}"
SEED_STEP_ADV_W="${SEED_STEP_ADV_W:-0.0}"                 # ray_trainer 断言 episode-level OPD 必须为 0
SEED_EPISODE_SKILL_TEACHER_ADV_W="${SEED_EPISODE_SKILL_TEACHER_ADV_W:-0.0}"
SEED_STEP_SKILL_TEACHER_ADV_W="${SEED_STEP_SKILL_TEACHER_ADV_W:-0.0}"
SEED_OPD_LOSS_COEF="${SEED_OPD_LOSS_COEF:-0.01}"
SEED_OPD_GATE_BETA="${SEED_OPD_GATE_BETA:-5.0}"
SEED_OPD_START_AFTER_STEPS="${SEED_OPD_START_AFTER_STEPS:-null}"
SEED_OPD_STOP_AFTER_STEPS="${SEED_OPD_STOP_AFTER_STEPS:-null}"
SEED_ENABLE_ANALYSIS="${SEED_ENABLE_ANALYSIS:-True}"
SEED_ANALYSIS_BACKEND="${SEED_ANALYSIS_BACKEND:-policy_vllm}"
SEED_ANALYSIS_NUM_WORKERS="${SEED_ANALYSIS_NUM_WORKERS:-1}"
SEED_ANALYSIS_CONTEXT_LENGTH="${SEED_ANALYSIS_CONTEXT_LENGTH:-16384}"
SEED_ANALYSIS_MAX_COMPLETION_TOKENS="${SEED_ANALYSIS_MAX_COMPLETION_TOKENS:-2048}"
SEED_ANALYSIS_MAX_STEP_SKILLS_PER_TRAJ="${SEED_ANALYSIS_MAX_STEP_SKILLS_PER_TRAJ:-3}"
# 必须和 prepare_data sft 一致：我们的 skill 没有 episode_summary 字段
SEED_ANALYSIS_INCLUDE_EPISODE_SUMMARY="${SEED_ANALYSIS_INCLUDE_EPISODE_SUMMARY:-False}"
SEED_ANALYSIS_PROMPT_VERSION="${SEED_ANALYSIS_PROMPT_VERSION:-seed}"
SEED_FAILED_ONLY="${SEED_FAILED_ONLY:-False}"
SEED_FAILED_ONLY_AFTER_STEPS="${SEED_FAILED_ONLY_AFTER_STEPS:-null}"
# SEED 用「episode 奖励和 >= 阈值」判一条轨迹成功/失败。prepare_data rl 会打印建议值
# （= 每 episode 步数 × 每轮均值阈值 0.3）。TODO：按真实 reward 分布标定。
SEED_FAILURE_SUCCESS_THRESHOLD="${SEED_FAILURE_SUCCESS_THRESHOLD:-2.7}"
SEED_SKILL_GEN_MAX_SAMPLES="${SEED_SKILL_GEN_MAX_SAMPLES:-all}"
SEED_SKILL_GEN_MICRO_BATCH_SIZE_PER_GPU="${SEED_SKILL_GEN_MICRO_BATCH_SIZE_PER_GPU:-1}"
SEED_SKILL_GEN_VALID_JSON_BONUS="${SEED_SKILL_GEN_VALID_JSON_BONUS:-0.0}"
SEED_SKILL_GEN_NON_EMPTY_SKILL_BONUS="${SEED_SKILL_GEN_NON_EMPTY_SKILL_BONUS:-0.0}"
SEED_SKILL_GEN_TOO_LONG_PENALTY="${SEED_SKILL_GEN_TOO_LONG_PENALTY:-0.0}"
SEED_SKILL_GEN_MAX_OUTPUT_CHARS="${SEED_SKILL_GEN_MAX_OUTPUT_CHARS:-1200}"
SEED_SKILL_GEN_REWARD_CLIP="${SEED_SKILL_GEN_REWARD_CLIP:-2.0}"
SEED_SKILL_GEN_FAILED_REWARD_MODE="${SEED_SKILL_GEN_FAILED_REWARD_MODE:-zero}"

# 云卡上没配 wandb key 的话，用 TRAINER_LOGGER="['console']"（stage-1 脚本同理）
TRAINER_LOGGER="${TRAINER_LOGGER:-['console','wandb']}"

PROJECT_NAME="${PROJECT_NAME:-st-director-seed}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-seed_qwen3_1.7b_st_director}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$SEED_ROOT/outputs/rl/$EXPERIMENT_NAME}"

cd "$SEED_ROOT"

args=(
    algorithm.adv_estimator=seed
    "data.train_files=$TRAIN_PARQUET"
    "data.val_files=$VAL_PARQUET"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.val_batch_size=$VAL_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.truncation=left
    data.return_raw_chat=True
    "+data.apply_chat_template_kwargs.enable_thinking=$ENABLE_THINKING"
    "actor_rollout_ref.model.path=$MODEL_PATH"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.model.use_remove_padding=True
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    "actor_rollout_ref.actor.opd_loss_coef=$SEED_OPD_LOSS_COEF"
    "actor_rollout_ref.actor.opd_gate_beta=$SEED_OPD_GATE_BETA"
    "actor_rollout_ref.actor.skill_gen_micro_batch_size_per_gpu=$SEED_SKILL_GEN_MICRO_BATCH_SIZE_PER_GPU"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=False
    "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN"
    "actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN"
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.actor.use_invalid_action_penalty=True
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
    algorithm.use_kl_in_reward=False
    algorithm.gamma=0.95
    "algorithm.seed.step_advantage_w=$SEED_STEP_ADV_W"
    "algorithm.seed.episode_skill_teacher_advantage_w=$SEED_EPISODE_SKILL_TEACHER_ADV_W"
    "algorithm.seed.step_skill_teacher_advantage_w=$SEED_STEP_SKILL_TEACHER_ADV_W"
    "algorithm.seed.skill_mode=$SEED_SKILL_MODE"
    "algorithm.seed.skill_teacher_mode=$SEED_SKILL_TEACHER_MODE"
    "algorithm.seed.opd_start_after_steps=$SEED_OPD_START_AFTER_STEPS"
    "algorithm.seed.opd_stop_after_steps=$SEED_OPD_STOP_AFTER_STEPS"
    "algorithm.seed.failed_only=$SEED_FAILED_ONLY"
    "algorithm.seed.failed_only_after_steps=$SEED_FAILED_ONLY_AFTER_STEPS"
    "algorithm.seed.failure_success_threshold=$SEED_FAILURE_SUCCESS_THRESHOLD"
    "algorithm.seed.mode=$SEED_MODE"
    "algorithm.seed.enable_analysis=$SEED_ENABLE_ANALYSIS"
    algorithm.seed.selector=llm
    "algorithm.seed.analysis_backend=$SEED_ANALYSIS_BACKEND"
    "algorithm.seed.analysis_num_workers=$SEED_ANALYSIS_NUM_WORKERS"
    "algorithm.seed.analysis_context_length=$SEED_ANALYSIS_CONTEXT_LENGTH"
    "algorithm.seed.analysis_max_completion_tokens=$SEED_ANALYSIS_MAX_COMPLETION_TOKENS"
    "algorithm.seed.analysis_max_step_skills_per_traj=$SEED_ANALYSIS_MAX_STEP_SKILLS_PER_TRAJ"
    "algorithm.seed.analysis_prompt_version=$SEED_ANALYSIS_PROMPT_VERSION"
    "algorithm.seed.analysis_include_episode_summary=$SEED_ANALYSIS_INCLUDE_EPISODE_SUMMARY"
    "algorithm.seed.skill_gen.max_samples=$SEED_SKILL_GEN_MAX_SAMPLES"
    "algorithm.seed.skill_gen.valid_json_bonus=$SEED_SKILL_GEN_VALID_JSON_BONUS"
    "algorithm.seed.skill_gen.non_empty_skill_bonus=$SEED_SKILL_GEN_NON_EMPTY_SKILL_BONUS"
    "algorithm.seed.skill_gen.too_long_penalty=$SEED_SKILL_GEN_TOO_LONG_PENALTY"
    "algorithm.seed.skill_gen.max_output_chars=$SEED_SKILL_GEN_MAX_OUTPUT_CHARS"
    "algorithm.seed.skill_gen.reward_clip=$SEED_SKILL_GEN_REWARD_CLIP"
    "algorithm.seed.skill_gen.failed_reward_mode=$SEED_SKILL_GEN_FAILED_REWARD_MODE"
    algorithm.seed.normalize_teacher_adv=False   # 这个键在 yaml 里是 algorithm.seed 下面，不是 algorithm
    env.history_length=0
    env.env_name=st_director
    env.seed=0
    "env.max_steps=$MAX_STEPS"
    "env.rollout.n=$GROUP_SIZE"
    env.resources_per_worker.num_cpus=0.1
    trainer.critic_warmup=0
    "trainer.logger=$TRAINER_LOGGER"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
    trainer.nnodes=1
    "trainer.save_freq=$SAVE_FREQ"
    "trainer.max_actor_ckpt_to_keep=$MAX_ACTOR_CKPT_TO_KEEP"
    "trainer.test_freq=$TEST_FREQ"
    "trainer.total_epochs=$TOTAL_EPOCHS"
    "trainer.val_before_train=$VAL_BEFORE_TRAIN"
    "trainer.default_local_dir=$DEFAULT_LOCAL_DIR"
    "trainer.rollout_data_dir=$DEFAULT_LOCAL_DIR"
)

echo "stage-2 RL（SMOKE=$SMOKE）"
echo "  model:        $MODEL_PATH"
echo "  data:         $TRAIN_PARQUET（$train_rows 行）/ $VAL_PARQUET（$val_rows 行）"
echo "  batch:        train $TRAIN_BATCH_SIZE × group $GROUP_SIZE，val $VAL_BATCH_SIZE"
echo "  episode:      $MAX_STEPS 轮 + 1 收尾轮"
echo "  prompt/resp:  $MAX_PROMPT_LENGTH / $MAX_RESPONSE_LENGTH（thinking=$ENABLE_THINKING）"
echo "  skill_mode:   $SEED_SKILL_MODE，failed_only=$SEED_FAILED_ONLY，threshold=$SEED_FAILURE_SUCCESS_THRESHOLD"
echo "  logger:       $TRAINER_LOGGER"
echo "  save_freq:    $SAVE_FREQ（keep $MAX_ACTOR_CKPT_TO_KEEP）"
echo "  output:       $DEFAULT_LOCAL_DIR"

if [[ "${DRY_RUN:-false}" == "true" ]]; then
    printf 'python3 -m verl.trainer.main_ppo %s\n' "${args[*]}"
    exit 0
fi

# TODO(实测)：
#  1. 第一次先 SMOKE=true：确认 make_envs 分支能进、anchor/收尾轮形状对、reward 有值
#  2. 看 wandb 的 episode/reward、episode/valid_action_ratio、seed/* 指标
#  3. checkpoint 出来后用我们自己的评估回放测（`python -m st_director eval ...`），
#     不要只看 verl 的 loss——这是闭环的关键
python3 -m verl.trainer.main_ppo "${args[@]}" "$@"
