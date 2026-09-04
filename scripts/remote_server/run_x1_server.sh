#!/bin/bash
# run_x1_server.sh — Start the X1 (turtle2) robot server
#
# 前置（手动，与原生流程一致）：先在 x1 主系统 UI 把机器人切到从模式；
# 本脚本不常驻，每次部署手动运行。原生的 socket2ros_async.py 不能与
# 本 server 同时运行（都发布 /follow_pos_cmd_*）。
#
# SSHes to RB_ROBOT_SSH，在 host 侧 tmux 会话（rb_robot）里通过
# `docker exec` 进入 turtle2 容器启动 server（_x1_in_container.sh）。
# tmux 在 host 上：ssh 断开不杀进程，重跑本脚本 reattach；
# `docker exec -it` 分配 tty，Ctrl-C 能送达容器内的 python。
#
# Env vars (on the target machine, ~/.profile):
#   RB_ROBOT_PORT     — TCP listen port (default: 9000)
#   RB_X1_CONTAINER   — docker 容器名（default: turtle2_release）
#   RB_X1_REPO        — 仓库在容器内的路径
#                       (default: /home/arm/diversity/robot-bridge；
#                       host 上 ~/Projects/robot-bridge 是指向它的软链接)
#
# Env vars (locally, for SSH):
#   RB_ROBOT_SSH  — SSH target (required, e.g. arm@192.168.31.206)
#   RB_SSH_OPTS   — extra ssh options, space separated
#   RB_TMUX_DETACHED — see _tmux_run.sh
#
# Usage:
#   bash run_x1_server.sh

set -uo pipefail

: "${RB_ROBOT_SSH:?RB_ROBOT_SSH is required (e.g. arm@192.168.31.206)}"

tty_opt=(-T)
[ -t 0 ] && tty_opt=(-t)

# 变量分两层：\${...} 由远端 host 的 bash -lc 展开（读 ~/.profile 的
# RB_* 配置），再经 _tmux_run.sh 冻结进 tmux 会话命令。
# RB_ROBOT_PORT / RB_X1_REPO 用 -e 传进容器。
# shellcheck disable=SC2086  # RB_SSH_OPTS is a list of options on purpose
exec ssh "${tty_opt[@]}" ${RB_SSH_OPTS:-} "$RB_ROBOT_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && export RB_TMUX_DETACHED=${RB_TMUX_DETACHED:-}; exec bash scripts/remote_server/_tmux_run.sh rb_robot docker exec -it -e RB_ROBOT_PORT=\${RB_ROBOT_PORT:-9000} -e RB_X1_REPO=\${RB_X1_REPO:-/home/arm/diversity/robot-bridge} \${RB_X1_CONTAINER:-turtle2_release} bash \${RB_X1_REPO:-/home/arm/diversity/robot-bridge}/scripts/remote_server/_x1_in_container.sh'"
