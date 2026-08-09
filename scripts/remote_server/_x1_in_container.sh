#!/bin/bash
# _x1_in_container.sh — 在 x1 机器人的 turtle2 docker 容器内启动 robot server。
#
# 由 run_x1_server.sh 通过 `docker exec` 调用；也可以手动进容器
# （enter_env）后直接 bash 本脚本。
#
# 做三件事（等价于原生 socket2ros_async 的启动前置）：
#   1. source turtle2 工作区（连带 /opt/ros/noetic → rospy / cv_bridge /
#      arm_control.msg 进 PYTHONPATH）
#   2. 把 robot-bridge 仓库加进 PYTHONPATH（仓库在容器内经
#      /home/arm/diversity 挂载可见，未 pip install）
#   3. 用 model2robot venv 的 python 启动 run_robot_server.py
#
# Env vars:
#   RB_X1_REPO   — 仓库在容器内的路径（默认 /home/arm/diversity/robot-bridge）
#   RB_ROBOT_PORT — TCP 监听端口（由 run_robot_server.py 读取，默认 9000）

# 注意：ROS 的 setup.bash 读未定义变量，source 完之前不能开 set -u。
set -o pipefail

REPO="${RB_X1_REPO:-/home/arm/diversity/robot-bridge}"
VENV_PY=/home/arm/prj/turtle2/modules/src/model2robot/venv/bin/python

# shellcheck disable=SC1091
source /home/arm/prj/turtle2/modules/devel/setup.bash
set -u
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

cd "$REPO"
exec "$VENV_PY" scripts/run_robot_server.py --config configs/robot_controllers/x1.yaml "$@"
