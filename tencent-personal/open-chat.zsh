#!/bin/zsh
# 启动仓库专用 OpenCode 交互会话，通过隐藏输入向当前进程提供个人套餐凭证。
# Open a human-operated OpenCode TUI with a project-local Tencent profile.
set -eu
repo_root=${0:A:h:h}
opencode_bin=$repo_root/.cache/opencode-cli/node_modules/.bin/opencode
if [[ ! -x "$opencode_bin" ]]; then
  print -u2 "请先按 README 安装仓库使用的 OpenCode 1.19.6。"
  exit 1
fi
if [[ -z "${TENCENT_TOKEN_PLAN_API_KEY:-}" ]]; then
  read -rs 'TENCENT_TOKEN_PLAN_API_KEY?腾讯云个人 Token Plan Key（输入时隐藏）：'
  print
fi
[[ -n "$TENCENT_TOKEN_PLAN_API_KEY" ]] || { print -u2 "Key 为空。"; exit 1; }
export TENCENT_TOKEN_PLAN_API_KEY
export OPENCODE_CONFIG="$repo_root/tencent-personal/opencode.json"
export XDG_CONFIG_HOME="$repo_root/.cache/opencode-xdg/config"
export XDG_DATA_HOME="$repo_root/.cache/opencode-xdg/data"
export XDG_STATE_HOME="$repo_root/.cache/opencode-xdg/state"
export XDG_CACHE_HOME="$repo_root/.cache/opencode-xdg/cache"
workspace="$repo_root/.cache/opencode-xdg/workspace"
mkdir -p "$workspace"
cd "$workspace"
exec "$opencode_bin" --agent halumem --model tencent/hy4-flash
