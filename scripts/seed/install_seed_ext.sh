#!/usr/bin/env bash
# 把我们的环境接进 SEED：给 SEED 打一个 2 处的小补丁（make_envs 分支 + skill 插入锚点）。
#
#   SEED_ROOT=/path/to/SEED bash scripts/seed/install_seed_ext.sh
#
# 为什么必须改 SEED 源码：verl 的 TaskRunner 是 Ray actor，它在自己进程里
# `from agent_system.environments import make_envs`，driver 里 monkeypatch 改不到它。
set -euo pipefail

SEED_ROOT="${SEED_ROOT:?请设置 SEED_ROOT（SEED 仓库根目录）}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PATCH_FILE="$REPO_ROOT/st_director_seed_ext/seed_ext.patch"

if [[ ! -f "$SEED_ROOT/agent_system/environments/env_manager.py" ]]; then
    echo "SEED_ROOT 不像 SEED 仓库：$SEED_ROOT" >&2
    exit 1
fi

if grep -q "st_director_seed_ext" "$SEED_ROOT/agent_system/environments/env_manager.py"; then
    echo "补丁已经打过了，跳过。"
else
    git -C "$SEED_ROOT" apply --check "$PATCH_FILE"
    git -C "$SEED_ROOT" apply "$PATCH_FILE"
    echo "已打补丁：$PATCH_FILE"
fi

cat <<EOF

接下来每个跑 SEED 的 shell 都要有：

  export PYTHONPATH=$REPO_ROOT:\$PYTHONPATH          # st_director + st_director_seed_ext
  export SEED_EXTRA_PROMPT_ANCHORS=【本轮对话】        # 让 hindsight skill 插在「本轮对话」之前

（补丁只加了一个 make_envs 分支和一个环境变量锚点；不改动 SEED 的任何默认行为。）
EOF
