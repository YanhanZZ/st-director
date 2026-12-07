#!/usr/bin/env bash
# 把扩展装进 SillyTavern。用法：./st-extension/install.sh /path/to/SillyTavern
set -euo pipefail

ST_ROOT="${1:-}"
if [ -z "$ST_ROOT" ] || [ ! -d "$ST_ROOT/public/scripts/extensions/third-party" ]; then
    echo "用法：$0 /path/to/SillyTavern" >&2
    echo "（需要存在 public/scripts/extensions/third-party 目录）" >&2
    exit 1
fi

TARGET="$ST_ROOT/public/scripts/extensions/third-party/st-director"
mkdir -p "$TARGET"
cp "$(dirname "$0")"/{index.js,style.css,manifest.json} "$TARGET/"
echo "已安装到 $TARGET"
echo "重启 SillyTavern 或刷新页面，然后在「扩展」设置里找「st-director 记忆面板」"
