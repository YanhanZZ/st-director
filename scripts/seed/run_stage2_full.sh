#!/usr/bin/env bash
# 正式跑 stage-2 RL → 合并 checkpoint → 用我们自己的评估对比 SFT 起点。
#
#   bash scripts/seed/run_stage2_full.sh                  # 三步都跑
#   STAGES="eval" bash scripts/seed/run_stage2_full.sh    # 只重跑评估（比如换个 checkpoint）
#   STAGES="merge eval" bash scripts/seed/run_stage2_full.sh
#
# 三步：
#   train  跑 SEED（GRPO + hindsight skill teacher + OPD），存 checkpoint
#   merge  FSDP 分片 .pt -> HF 格式（vLLM / 我们的评估都只吃 HF 格式）
#   eval   分别把「stage-1 SFT 起点」和「RL 后的模型」起成 OpenAI 端点，
#          跑 `python -m st_director eval extract`，然后打印两份指标对比
#
# 这一步是验收标准里最关键的「闭环」：RL 训完的东西必须用我们自己那套评估量
# （抽取 P/R/F1、违禁命中、空抽取正确、解析失败）来测，而不是看 verl 的 loss。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SEED_ROOT="${SEED_ROOT:?请设置 SEED_ROOT}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/seed}"
SFT_CKPT="${SFT_CKPT:-$SEED_ROOT/outputs/sft/qwen3-1.7b-st-director-episode-skill-sft/global_step_6}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-seed_qwen3_1.7b_st_director}"
RL_DIR="${RL_DIR:-$SEED_ROOT/outputs/rl/$EXPERIMENT_NAME}"
MERGED_DIR="${MERGED_DIR:-${MODELS_ROOT:-/root/autodl-tmp/models}/st-director-rl-merged}"
EVAL_OUT="${EVAL_OUT:-$REPO_ROOT/data/seed/eval}"
STAGES="${STAGES:-train merge eval}"

# ---------- 训练超参（单卡 A800 80GB 调过的） ----------
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-1}"
MAX_STEPS="${MAX_STEPS:-9}"                     # 8 轮 + 1 收尾轮；rollout 按它硬截断
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-15}"      # 15 个会话全用上 -> 1 步/epoch
GROUP_SIZE="${GROUP_SIZE:-4}"                    # 显存贴着 80GB，group 8 会 OOM
TOTAL_EPOCHS="${TOTAL_EPOCHS:-40}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-60}" # 15×4×9=540 个 step 样本，60 能整除
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-1}"   # 一个 ckpt ~20GB
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.5}"

# ---------- 评估 ----------
EVAL_PORT="${EVAL_PORT:-8001}"
SERVE_MAX_LEN="${SERVE_MAX_LEN:-4096}"
SERVE_GPU_UTIL="${SERVE_GPU_UTIL:-0.5}"
EVAL_WHAT="${EVAL_WHAT:-extract}"                # extract = 只测抽取器（和 RL 优化的东西一致）
EVAL_TIMEOUT_S="${EVAL_TIMEOUT_S:-600}"

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export SEED_ROOT
export SEED_EXTRA_PROMPT_ANCHORS="${SEED_EXTRA_PROMPT_ANCHORS:-【本轮对话】}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# vLLM 的 CuMemAllocator 不兼容 expandable_segments
if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *expandable_segments* ]]; then
    unset PYTORCH_CUDA_ALLOC_CONF
fi

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log() { printf '\n=== %s ===\n' "$*"; }

# ---------- 0. 前置检查 ----------
log "前置检查"
for path in "$DATA_DIR/train.parquet" "$DATA_DIR/val.parquet" \
            "$DATA_DIR/train_sessions.json" "$DATA_DIR/val_sessions.json"; do
    [[ -f "$path" ]] || { echo "缺 $path，先跑 python -m st_director_seed_ext.prepare_data rl" >&2; exit 1; }
done
[[ -d "$SFT_CKPT" ]] || { echo "找不到 stage-1 checkpoint：$SFT_CKPT（用 SFT_CKPT=... 指定）" >&2; exit 1; }
if ! grep -q st_director_seed_ext "$SEED_ROOT/agent_system/environments/env_manager.py"; then
    echo "SEED 还没打补丁，先跑：SEED_ROOT=$SEED_ROOT bash scripts/seed/install_seed_ext.sh" >&2
    exit 1
fi
avail_kb="$(df -Pk "$(dirname "$RL_DIR")" | awk 'NR==2 {print $4}')"
avail_gb=$(( avail_kb / 1024 / 1024 ))
echo "数据盘空闲 ${avail_gb}G（一个 ckpt ~20G，建议 ≥30G）"
if (( avail_gb < 25 )); then
    echo "⚠️ 空闲不足 25G，checkpoint 可能写一半就满（上次就是这么挂的）" >&2
fi

# ---------- 1. 训练 ----------
if has_stage train; then
    log "stage-2 RL"
    SEED_ROOT="$SEED_ROOT" \
    MODEL_PATH="$SFT_CKPT" \
    N_GPUS_PER_NODE="$N_GPUS_PER_NODE" \
    MAX_STEPS="$MAX_STEPS" \
    TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE" \
    GROUP_SIZE="$GROUP_SIZE" \
    TOTAL_EPOCHS="$TOTAL_EPOCHS" \
    PPO_MINI_BATCH_SIZE="$PPO_MINI_BATCH_SIZE" \
    PPO_MICRO_BATCH_SIZE_PER_GPU="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
    SAVE_FREQ="$SAVE_FREQ" \
    MAX_ACTOR_CKPT_TO_KEEP="$MAX_ACTOR_CKPT_TO_KEEP" \
    TRAINER_LOGGER="${TRAINER_LOGGER:-['console']}" \
        bash "$REPO_ROOT/scripts/seed/run_stage2_rl.sh" \
            "trainer.save_freq=$SAVE_FREQ" \
            "trainer.max_actor_ckpt_to_keep=$MAX_ACTOR_CKPT_TO_KEEP" \
            "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_UTIL" \
        2>&1 | tee /root/autodl-tmp/stage2_rl.log
fi

# ---------- 2. 合并 checkpoint ----------
latest_ckpt() {
    ls -d "$RL_DIR"/global_step_* 2>/dev/null | sort -V | tail -1
}

if has_stage merge; then
    log "合并 checkpoint -> HF"
    ckpt="$(latest_ckpt)"
    [[ -n "$ckpt" ]] || { echo "找不到 $RL_DIR/global_step_*，先跑 STAGES=train" >&2; exit 1; }
    echo "用 $ckpt"
    rm -rf "$MERGED_DIR"
    ( cd "$SEED_ROOT" && python scripts/model_merger.py merge \
        --backend fsdp \
        --local_dir "$ckpt/actor" \
        --target_dir "$MERGED_DIR" )
    ls "$MERGED_DIR" | head
fi

# ---------- 3. 评估 ----------
serve_and_eval() {  # $1=模型目录 $2=served-model-name $3=输出 json $4=vLLM 日志
    local model_dir="$1" name="$2" out_json="$3" log_file="$4"
    log "评估 $name（$model_dir）"
    vllm serve "$model_dir" \
        --port "$EVAL_PORT" \
        --served-model-name "$name" \
        --max-model-len "$SERVE_MAX_LEN" \
        --gpu-memory-utilization "$SERVE_GPU_UTIL" \
        > "$log_file" 2>&1 &
    local pid=$!
    # shellcheck disable=SC2064
    trap "kill $pid 2>/dev/null || true" RETURN

    local ready=0
    for _ in $(seq 1 $(( EVAL_TIMEOUT_S / 5 ))); do
        if curl -sf "http://127.0.0.1:$EVAL_PORT/v1/models" >/dev/null 2>&1; then
            ready=1
            break
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "vLLM 起来就挂了，日志：$log_file" >&2
            tail -30 "$log_file" >&2
            return 1
        fi
        sleep 5
    done
    (( ready )) || { echo "等 vLLM 超时（${EVAL_TIMEOUT_S}s），日志：$log_file" >&2; return 1; }

    ( cd "$REPO_ROOT" && \
      UPSTREAM_BASE_URL="http://127.0.0.1:$EVAL_PORT/v1" \
      UPSTREAM_API_KEY="${UPSTREAM_API_KEY:-dummy}" \
      UPSTREAM_MODEL="" \
      MEMORY_MODEL="$name" \
      MEMORY_JSON_MODE="${MEMORY_JSON_MODE:-true}" \
      MEMORY_REASONING_EFFORT="${MEMORY_REASONING_EFFORT:-none}" \
      MEMORY_EXTRACT_ASSISTANT=false \
        python -m st_director eval "$EVAL_WHAT" --json "$out_json" )
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - RETURN
}

if has_stage eval; then
    mkdir -p "$EVAL_OUT"
    [[ -d "$MERGED_DIR" ]] || { echo "找不到合并后的模型 $MERGED_DIR，先跑 STAGES=merge" >&2; exit 1; }

    if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
        serve_and_eval "$SFT_CKPT" "st-director-sft" "$EVAL_OUT/sft.json" /root/autodl-tmp/vllm_sft.log
    fi
    serve_and_eval "$MERGED_DIR" "st-director-rl" "$EVAL_OUT/rl.json" /root/autodl-tmp/vllm_rl.log

    log "对比（SFT 起点 vs RL 之后）"
    python - "$EVAL_OUT/sft.json" "$EVAL_OUT/rl.json" <<'PY'
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as handle:
        report = json.load(handle)
    return report.get("extraction", report)


def row(name, getter):
    values = []
    for path in sys.argv[1:3]:
        try:
            values.append(getter(load(path)))
        except (KeyError, TypeError):
            values.append(None)
    return name, values


rows = [
    row("事实 P", lambda r: r["facts"]["precision"]),
    row("事实 R", lambda r: r["facts"]["recall"]),
    row("事实 F1", lambda r: r["facts"]["f1"]),
    row("未闭合事件 P", lambda r: r["loops"]["precision"]),
    row("未闭合事件 R", lambda r: r["loops"]["recall"]),
    row("未闭合事件 F1", lambda r: r["loops"]["f1"]),
    row("类型准确率", lambda r: r["kind_accuracy"]),
    row("违禁命中（事实）", lambda r: r["forbidden_hits"]),
    row("违禁命中（未闭合）", lambda r: r["forbidden_loop_hits"]),
    row("空抽取正确", lambda r: f"{r['empty_correct']}/{r['empty_cases']}"),
    row("解析失败", lambda r: r["parse_errors"]),
]


def fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


print(f"{'指标':<18}{'SFT':>10}{'RL':>10}{'Δ':>10}")
for name, (base, new) in rows:
    delta = "-"
    if isinstance(base, (int, float)) and isinstance(new, (int, float)) and not isinstance(base, bool):
        delta = f"{new - base:+.3f}"
    print(f"{name:<18}{fmt(base):>10}{fmt(new):>10}{delta:>10}")
print()
print("完整报告：")
for path in sys.argv[1:3]:
    print("  ", path)
PY
fi

log "完成"
