# wash-cup full 现场 TUI 调试手册

适用版本：robot-bridge `041405f0b35b2a173ac3461d297a43141d028026`，
Policy 主机 OpenPI `a869498f01a246752d7e5c6ed5ccd5dfdd9b3ff4`。

本手册使用 [`scripts/launch/x1pro_takeover.sh`](../../scripts/launch/x1pro_takeover.sh)
调试 full policy。`rb-launcher.service` 的 GUI 可以继续常驻；GUI 和 TUI 都能启动
主臂、从臂和 scheduler，所以同一时刻只能有一个入口拥有这组三项服务，避免重复启动。
本轮只验收已部署的 full；serial 在 full 现场通过后另行部署和切换。

## 前置确认

| 项目 | 现场应确认的状态 |
| --- | --- |
| Policy Manager | 保持运行；full 卡片为 running，使用卡片给出的 `RB_POLICY_URL`（当前 full child 为 `:8951`）。 |
| metadata | native `s2m`、14D、15 Hz、H50、K30，且有 Memory v1 `phase`。 |
| bridge | policy 主机、主臂和从臂最终都应为 `041405f0b35b2a173ac3461d297a43141d028026`。 |
| 私有环境 | 保留每台机器已有 SDK、venv、模型和 `~/.robot_bridge_env.sh`；不要使用 `git clean -fdx`。 |

`RB_POLICY_PORT` 是 policy 主机的本地监听端口基准；`RB_POLICY_URL` 是 scheduler
连接的 full policy 地址。两者不是同一个配置项，TUI 本机不需要把前者改成后者的端口。

## 先释放旧服务，再更新代码

若 `rb_master`、`rb_robot` 或 `rb_scheduler` 已存在，先使用 GUI 的“停止全部”或现场既有的
**正常停止**路径，使这三个已知服务都停止。GUI 常驻进程本身可以保留；不要在停止后点 GUI
的“一键启动”，因为后续由 TUI 启动同一组服务。不要 kill 未知 tmux、硬件 SDK 或控制进程。

在主臂和从臂各执行一次下面的同步。代码从已更新的 policy 主机 Git 工作树取得，不假设
GitHub 已有该 commit，也不需要推送到 GitHub。

主臂先加载已有环境；从臂的路径与解释器尚未核实，由现场填写变量，不能照抄主臂路径：

```bash
# 主臂
source ~/.robot_bridge_env.sh
BRIDGE_DIR="${RB_REPO:?RB_REPO is required on the master}"
: "${RB_PY:?RB_PY is required on the master}"
export RB_PY

# 从臂：填写该机实际值，不要猜测或复用主臂路径
# BRIDGE_DIR=/actual/path/to/robot-bridge
# RB_PY=/actual/path/to/python
```

```bash
BRIDGE_COMMIT=041405f0b35b2a173ac3461d297a43141d028026
POLICY_GIT_SOURCE='<现场可访问的 policy 主机 robot-bridge Git SSH URL>'

git -C "$BRIDGE_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
  echo "invalid BRIDGE_DIR: $BRIDGE_DIR"; exit 2;
}
policy_head=$(git ls-remote "$POLICY_GIT_SOURCE" HEAD | awk 'NR == 1 {print $1}')
test "$policy_head" = "$BRIDGE_COMMIT" || {
  echo "policy Git HEAD is not the reviewed bridge commit: $policy_head"; exit 1;
}
git -C "$BRIDGE_DIR" fetch --no-tags "$POLICY_GIT_SOURCE" HEAD
git -C "$BRIDGE_DIR" cat-file -e "$BRIDGE_COMMIT^{commit}"
git -C "$BRIDGE_DIR" reset --hard "$BRIDGE_COMMIT"
test "$(git -C "$BRIDGE_DIR" rev-parse HEAD)" = "$BRIDGE_COMMIT"
test -z "$(git -C "$BRIDGE_DIR" status --porcelain)" || {
  echo "working tree is not clean; stop and report it"; exit 1;
}
```

`reset --hard` 只处理 tracked 源码；上面的流程不做 `git clean`，不会删除 ignored 的
SDK、venv、模型或机器配置。

## CPU-only 依赖检查

主臂是 scheduler 所在机，需检查 Memory v1 的轻量 `openpi_client.memory_config`；这不会
加载模型、连接 policy 或占用 GPU：

```bash
cd "$BRIDGE_DIR"
CUDA_VISIBLE_DEVICES='' "$RB_PY" - <<'PY'
import yaml
import openpi_client.memory_config
import robot_bridge.scheduler.openpi
import robot_bridge.scheduler.openpi_takeover
print("scheduler CPU imports passed")
PY
```

从臂只需检查它自己的 robot-server 入口能导入，不需要安装模型、完整 OpenPI、JAX 或 Torch：

```bash
cd "$BRIDGE_DIR"
CUDA_VISIBLE_DEVICES='' "$RB_PY" scripts/run_robot_server.py --help >/dev/null
```

若主臂缺少 `openpi_client`，在 policy 主机从已经审核的 OpenPI 源树构建 wheel，再按现场已批准的
文件传输方式交给主臂：

```bash
# 在 policy 主机执行；OPENPI_ROOT 填该机实际 OpenPI Git 路径
OPENPI_ROOT='<policy OpenPI repo>'
OPENPI_COMMIT=a869498f01a246752d7e5c6ed5ccd5dfdd9b3ff4
test "$(git -C "$OPENPI_ROOT" rev-parse HEAD)" = "$OPENPI_COMMIT"
test -z "$(git -C "$OPENPI_ROOT" status --porcelain -- packages/openpi-client)"
uv build --wheel --out-dir /tmp/openpi-client-wheel "$OPENPI_ROOT/packages/openpi-client"
sha256sum /tmp/openpi-client-wheel/openpi_client-*.whl
```

在主臂安装收到的 wheel：

```bash
cd "$BRIDGE_DIR"
: "${RB_PY:?RB_PY must name the master scheduler interpreter}"
export RB_PY
bash scripts/deployment/install_openpi_client.sh \
  /path/to/openpi_client-0.1.0-py3-none-any.whl
```

安装脚本只安装审核 wheel 且使用 `--no-deps`；现有 scheduler venv 必须已经提供 NumPy 和
PyYAML。若 `import yaml` 或 `import numpy` 失败，停止并报告
`"$RB_PY" -m pip show numpy PyYAML openpi-client` 的输出；不要从公共索引安装同名
`openpi-client`，也不要在机器人上安装完整训练环境。

## TUI 启动与检查

在主臂的 TUI 终端加载现场环境，并只补齐本次 shell 所需的拓扑变量。不要把这些临时值写回
环境文件，除非现场负责人另行决定：

```bash
source ~/.robot_bridge_env.sh
# RB_POLICY_SSH / RB_MASTER_SSH / RB_SCHEDULER_SSH 由现场填写为实际 SSH target。
# RB_ROBOT_SSH、RB_POLICY_URL、RB_ROBOT_URL、RB_MASTER_URL 必须指向当前现场拓扑。
required_rb_vars=(
  RB_POLICY_SSH RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH
  RB_POLICY_URL RB_ROBOT_URL RB_MASTER_URL
)
for var in "${required_rb_vars[@]}"; do
  [[ -n "${!var:-}" ]] || { echo "missing $var"; exit 2; }
done
# source/手填变量都要 export；新 tmux server 才会继承它们。
export "${required_rb_vars[@]}"
# 旧 tmux server 不会自动刷新环境，先显式覆盖全局值。
if tmux list-sessions >/dev/null 2>&1; then
  for var in "${required_rb_vars[@]}"; do
    tmux set-environment -g "$var" "${!var}"
  done
fi

bash scripts/launch/x1pro_takeover.sh
```

默认路径会创建 `takeover_e2e` 的四个 pane。policy pane 通过 `RB_POLICY_SSH` 到 policy
主机，按该机的 `RB_POLICY_PORT` 做已有监听预检；正常 Manager 共存时应显示已有 policy
server 的 `[skip]` 信息。scheduler pane 则把本 shell 的 `RB_POLICY_URL` 单独作为
`--policy-url` 传入，所以它必须仍是 full 卡片的 URL。`--skip-policy` 是可选行为，不是
本流程的必需条件，也不要仅因使用 Policy Manager 就追加该选项。

若 policy pane 没有显示预期的已有监听 skip，先停在 pane 日志处核对 Manager 与端口状态，
不要重复启动 TUI 或自行替换 policy 进程。三项服务启动后，先确认 scheduler 为 `idle`、
metadata 为 14D / 15 Hz / H50 / K30、`memory` 有 `phase`，以及
`memory_diagnostics` 显示 `planned_k: 30`。完整 full chunk 的反馈才应出现
`actual_k: 30`、`model_index: 29`、`row_number: 30`。

只在现场操作员明确放行后，才从 idle 切换到 teleop 或 autonomous。启动服务、metadata
通过或 TUI 可连接都不代表真机动作验收；homing、execute、UDP action 与 autonomous 都由现场
安全流程单独决定。

## serial 切换

full 通过后，才在 Policy Manager 建立 serial 的独立实例。将 TUI shell 的 `RB_POLICY_URL`
改为该卡片的 URL，重新完成同一检查和启动流程；同一时刻 scheduler 只能连接一个 policy 实例。
