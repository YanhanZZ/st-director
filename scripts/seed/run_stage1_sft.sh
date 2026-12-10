#!/usr/bin/env bash
# stage-1 SFT：教模型「看完整条轨迹 -> 写 hindsight skill」。
#
#   bash scripts/seed/run_stage1_sft.sh            # 真跑
#   DRY_RUN=true bash scripts/seed/run_stage1_sft.sh
#
# 薄壳：参数照抄 SEED 的 scripts/sft/_common/trainer.sh（verl.fsdp_sft_trainer），
# 只把数据路径换成我们 prepare_data 生成的 parquet。
#
# 数据格式（prepare_data sft 产出）：
#   prompt   = SEED analyzer 提示词的字符串（trainer 会把它当**一条 user 消息**套 chat template）
#   response = {"episode_skill": ..., "step_skills": {"<0-based step>": ...}}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SEED_ROOT="${SEED_ROOT:?请设置 SEED_ROOT}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/seed}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_DIR/sft_train.parquet}"
VAL_DATA="${VAL_DATA:-$DATA_DIR/sft_val.parquet}"
MODEL_PATH="${MODEL_PATH:-${MODELS_ROOT:+$MODELS_ROOT/Qwen3-1.7B}}"
: "${MODEL_PATH:?请设置 MODEL_PATH（或 MODELS_ROOT）}"

# 我们的 analyzer prompt 比 ALFWorld 的长（每步带奖励分项 + 写进记忆库的内容 + 收尾轮），
# 8192 可能不够；超长时 truncation=error 会直接崩，所以先跑
#   python -m st_director_seed_ext.prepare_data sft ... --tokenizer $MODEL_PATH
# 看它打印的 token 长度。
MAX_LENGTH="${MAX_LENGTH:-12288}"
TRUNCATION="${TRUNCATION:-error}"
LR="${LR:-5e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
TRAINER_LOGGER="${TRAINER_LOGGER:-['console','wandb']}"
# Qwen3 的思考模式会先写上千 token 推理再吐 JSON；stage-1 / stage-2 必须用同一个设置，
# 否则 SFT 学的格式和 RL 时 policy 实际看到的 chat template 对不上。
ENABLE_THINKING="${ENABLE_THINKING:-False}"

PROJECT_NAME="${PROJECT_NAME:-st-director-skill-sft}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3-1.7b-st-director-episode-skill-sft}"
OUTPUT_DIR="${OUTPUT_DIR:-$SEED_ROOT/outputs/sft/$EXPERIMENT_NAME}"

for path in "$TRAIN_DATA" "$VAL_DATA"; do
    [[ -f "$path" ]] || { echo "找不到 $path，先跑 prepare_data sft" >&2; exit 1; }
done

cd "$SEED_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

args=(
    "data.train_files=$TRAIN_DATA"
    "data.val_files=$VAL_DATA"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.micro_batch_size_per_gpu=$MICRO_BATCH_SIZE_PER_GPU"
    "data.prompt_key=prompt"
    "data.response_key=response"
    "data.prompt_dict_keys=[]"
    "data.response_dict_keys=[]"
    "data.max_length=$MAX_LENGTH"
    "data.truncation=$TRUNCATION"
    # yaml 里是 `apply_chat_template_kwargs: {}`，往空 dict 里加 key 必须带 + 前缀，否则 hydra 报 struct 错
    "+data.apply_chat_template_kwargs.enable_thinking=$ENABLE_THINKING"
    "model.partial_pretrain=$MODEL_PATH"
    "model.enable_gradient_checkpointing=True"
    "optim.lr=$LR"
    "trainer.default_local_dir=$OUTPUT_DIR"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.logger=$TRAINER_LOGGER"
    "trainer.total_epochs=$TOTAL_EPOCHS"
    "trainer.default_hdfs_dir=null"
    "ulysses_sequence_parallel_size=1"
    "use_remove_padding=true"
)

echo "stage-1 SFT"
echo "  model:      $MODEL_PATH"
echo "  train/val:  $TRAIN_DATA / $VAL_DATA"
echo "  max_length: $MAX_LENGTH ($TRUNCATION)"
echo "  thinking:   $ENABLE_THINKING"
echo "  output:     $OUTPUT_DIR"

if [[ "${DRY_RUN:-false}" == "true" ]]; then
    printf 'torchrun --standalone --nnodes=1 --nproc_per_node=%s -m verl.trainer.fsdp_sft_trainer %s\n' \
        "$NPROC_PER_NODE" "${args[*]}"
    exit 0
fi

# TODO(实测)：SEED 的 SFT 脚本会在训练后把最后一个 global_step_* 导出成 HF 目录，
# 我们的 stage-2 直接吃 $OUTPUT_DIR/global_step_N；第一次跑完确认一下 checkpoint 布局。
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    -m verl.trainer.fsdp_sft_trainer \
    "${args[@]}" \
    "$@"
