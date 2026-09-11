# wash-cup Memory v1 接管部署

> 适用源码：robot-bridge `a5caa5b`（包含 offline RPC 准入的
> `dd0914b170fe5d227f24d36b07d90c0e422b7e58`）和 OpenPI
> `a869498f01a246752d7e5c6ed5ccd5dfdd9b3ff4`。本文是现场操作说明；CPU
> 回归并不替代机械臂现场验收。

本次只使用既有 [`scripts/launch/x1pro_takeover.sh`](../../scripts/launch/x1pro_takeover.sh)
和现场 `~/.robot_bridge_env.sh`，不新增启动框架、不把机器 URL 写进仓库。先验收
**full**，再单独切换到 **serial**；同一时刻 scheduler 只连接一个 policy 实例。

## 固定模型与顺序

两份 checkpoint 已在 policy 机的 Policy Manager 本地库完整同步，当前都没有部署实例：

| 顺序 | 模型 | policy 机 checkpoint |
| --- | --- | --- |
| 1 | full，`phase_full_current_feedback` | `/home/xucuijie/Projects/openpi/checkpoints/wuwen-nx-aic/pi05_x1pro_wash_cup_s2m_full_current_feedback/memory20k_ad6bb77e_wash_full_s0/20000` |
| 2 | serial，`phase_serial_lag30` | `/home/xucuijie/Projects/openpi/checkpoints/wuwen-nx-aic/pi05_x1pro_wash_cup_s2m_serial_lag30/memory20k_ad6bb77e_wash_serial_s0/20000` |

两者的 metadata 都是 native `s2m`、15 Hz、H50、K30 和单个 Memory v1 `phase`
字段。full 的反馈在完整 K30 执行后取最后执行行；serial 的反馈取当前 query 的
预测。不要把旧 checkpoint 的 `query_stride` 当作 K30。

现场复查时，policy 机源码是 bridge `124049fb78d29db1d77d13a9fd4a4b698fcfe6e9` /
OpenPI `a869498f01a246752d7e5c6ed5ccd5dfdd9b3ff4`。在 Manager 接受本页所列 live
commit 后，才把 bridge 更新到 `a5caa5b`；更新源码不传输模型、不重启或停止已有
Policy Manager 实例。新部署的 wash child 才会读取更新后的源码。

## Policy Manager 与环境

在 policy 机的 Manager 页面选择上述 full checkpoint，使用一个空闲端口和经现场
负责人确认的 GPU 部署新实例；不要替换、停止或重启已有实例。等卡片显示“运行中”，
核对 metadata 摘要中的 `s2m`、H50、K30 和 memory schema，再复制该卡片提供的
WebSocket URL。

Manager 按整套部署 checkout 和既有 `RB_PY` 运行，不能为单一 wash 模型选择另一份
bridge/OpenPI/venv。因此源码同步必须先完成并通过验收；不需要为两个模型创建 venv
或再次同步权重。

在现场 WSL 的既有入口环境中加载机器配置，仅替换本次所选 policy 实例的 URL：

```bash
source ~/.robot_bridge_env.sh
export RB_POLICY_URL='<从 Policy Manager 的 full 实例卡片复制的 ws://…>'
# RB_POLICY_SSH / RB_ROBOT_SSH / RB_MASTER_SSH / RB_SCHEDULER_SSH
# 以及 RB_ROBOT_URL / RB_MASTER_URL 保持现场已有值。
bash scripts/launch/x1pro_takeover.sh --skip-policy
```

`RB_POLICY_SSH`、`RB_ROBOT_SSH`、`RB_MASTER_SSH` 和 `RB_SCHEDULER_SSH` 是现有
机器拓扑；`RB_POLICY_URL`、`RB_ROBOT_URL`、`RB_MASTER_URL` 是 scheduler 的连接
地址。它们属于 `~/.robot_bridge_env.sh`，不要提交或在本文中改成固定内网地址。

不要用 `RB_OPENPI_POLICY_DIR` 改写 Manager 已部署实例。确认 PM child 已显示“运行中”后，
必须以 `--skip-policy` 启动：policy pane 会明确显示使用外部 Manager policy，且不会调用
`run_policy_server.sh`、探测端口或启动/重启任何 policy 进程。这个路径不需要
`RB_OPENPI_POLICY_DIR` 或 `RB_POLICY_SSH`；已有值可保留但不会被使用。

`--skip-policy` 会把本次 `RB_POLICY_URL` 内联传给 scheduler 的启动命令，因此即使本机
还有其他 tmux session，scheduler 也使用刚从 PM card 复制的 child URL，不会继承旧 URL。
若 URL 为空、不是 `ws://` / `wss://`，或 PM child 尚未就绪，停止本次启动并先修正 PM
部署状态；不要退回默认路径去启动手工 policy server。

## full 现场检查

启动脚本创建 policy、slave、master 和 scheduler 四个 tmux pane。takeover scheduler
初始为 `idle` 和单步暂停；先只看控制 UI 的状态与日志。确认：

- `memory` 显示 Memory v1 的 `phase` 字段及 checkpoint 声明的初值；这是“任务记忆”
  面板，不是旧模型的 `key_state` Phase 按钮。
- `memory_diagnostics` 中 full trace 的 `planned_k` 为 30。预测被 robot 接受但
  `completed` 未到 30 时，phase cache 仍是旧值；队列完成后应出现 `actual_k: 30`，
  `model_index: 29`、`row_number: 30` 的反馈事件。
- `i` / `t` / `a`（或 UI 的 `set_mode`）分别是 idle、teleop、autonomous。切离
  autonomous 会清掉在途 chunk 和未完成 memory feedback；不要把遗留反馈带到接管后。
- `h` / UI homing 是任务重置：丢弃在途预测，把 Memory v1 field 恢复 metadata 初值，
  并在 idle、暂停状态等待下一次明确放行。它不是仅重置 UI 显示。
- Memory v1 的手动 phase 修正走 UI 的“任务记忆”字段（`set_memory`）；这同样丢弃
  旧上下文的 in-flight chunk。正常 full 运行不应以手动值掩盖反馈时序问题。

由现场操作员按既有机械臂安全流程决定何时从 idle/单步转入实际动作。本次 CPU
验证未发送真实动作，也不替代该检查。

## serial 切换与检查

full 完成现场检查后，在 Manager 部署 serial checkpoint 的新实例，确认其运行中，
将 `RB_POLICY_URL` 改为该卡片复制的 URL，再通过同一 `x1pro_takeover.sh` 启动入口。
不复用 full 的 policy URL，也不覆盖 full 的日志或模型文件。

serial 的 `memory_diagnostics` 应显示当前 query 的 selected phase 已用于下一次输入。
它没有 full 那种“末执行行”反馈，因此一次 chunk 被接受后 `actual_k` 可以仍为 0；
这与 full 的 `actual_k: 30` 是不同 schema 语义，不是漏执行。仍应检查 mode 切换和
homing 会丢弃 pending prediction 并恢复初值。

## 现场前置状态与边界

2026-09-11 只读核查得到：两份本地模型为 `complete=true`、`syncing=false`、无部署
实例；同步 jobs 已完成。Policy Manager 的既有实例保持运行，不能为本流程擅自重启。
远端 OpenPI venv 为 Python 3.11.15，`pip check` 通过，`openpi_client.memory_config`
和三个 scheduler 模块可导入；唯一目标新增依赖 PyYAML 已为 6.0.2。

CPU 回归覆盖真实 full/serial metadata、14 维 native S2M 状态、K30 动作切片、full
完成反馈、serial query 反馈、手动 reset 和 takeover 丢弃 pending feedback，以及已有
UDP takeover 测试。现场仍须分别确认网络连通、policy 实例 metadata、UI 状态、homing
和受控动作表现；本说明不授权从训练服务器或此处向机器人发送动作。
