# wash-cup full 现场 GUI 操作手册

适用版本：robot-bridge `041405f0b35b2a173ac3461d297a43141d028026`，
Policy 主机 OpenPI `a869498f01a246752d7e5c6ed5ccd5dfdd9b3ff4`。

本手册只描述主臂上的 **GUI launcher**。`scripts/launch/x1pro_takeover.sh` 是并列的
shell 入口；同一套主臂、从臂和 scheduler 服务只能选一个入口，不能与 GUI 同时使用。
本轮先验收已部署的 **full** policy；serial 在 full 通过现场验收后另行部署和切换。

## 当前目标与前置条件

| 项目 | 现场应确认的状态 |
| --- | --- |
| Policy Manager | 已运行；不要为本流程重启、停止或另起手工 policy server。 |
| full policy | Manager 卡片显示运行中；使用该卡片的 WebSocket URL（当前 full child 为 `:8951`）。 |
| metadata | native `s2m`、14D、15 Hz、H50、K30，且有 Memory v1 `phase`。 |
| bridge | policy 主机、主臂和从臂都应为 `041405f0b35b2a173ac3461d297a43141d028026`，再用各自既有 `RB_PY` 做 CPU-only import。 |
| 私有环境 | 保留机器已有 SDK、venv、模型和 `~/.robot_bridge_env.sh`；不要用 `git clean -fdx`。 |

主臂的 `~/.robot_bridge_env.sh` 是 GUI 的设置来源。它必须提供
`RB_ROBOT_SSH`、`RB_POLICY_URL`、`RB_ROBOT_URL` 和 `RB_MASTER_URL`。GUI 从该文件读取
`RB_POLICY_URL`，并在启动 scheduler 时显式传入该 URL；它不读取、不传递、也不需要把
`RB_POLICY_PORT` 改成 full child 的端口。`RB_POLICY_PORT` 是 policy 主机的端口基准，
不是 GUI scheduler 的目标地址。

## 正确入口

主臂上的常驻 GUI 是：

```text
rb-launcher.service
  └─ scripts/run_launcher.py --config configs/launcher.yaml
```

服务正常时访问：

```text
http://<主臂地址>:8200
```

它管理三个服务：主臂 server、从臂 server 和 scheduler。它**不会**调用
`run_policy_server.sh`，不会启动、停止或重启 Policy Manager child。不要在 GUI 流程中运行
`x1pro_takeover.sh`，也不需要向 GUI 流程加入 `--skip-policy`。

## GUI 操作顺序

1. 打开 `:8200`，先刷新状态。确认主臂、从臂、scheduler 都是预期的 idle 或已知状态；
   若有未知控制进程、已有 tmux session 或正在遥操，先由现场负责人处置，不覆盖它。
2. 查看设置页，确认 `RB_POLICY_URL` 是 full policy 的 Manager URL（当前端口 `8951`），
   从臂 SSH 目标和两个 robot/master URL 均为现场当前拓扑。地址正确时不要改写环境文件。
3. 点击“测试推理服务”，只做一次 metadata 检查；确认上表中的 14D / 15 Hz / H50 / K30 / Memory v1。
4. 现场完成机械臂安全确认后，使用 GUI 的“一键启动”。它先检查设置和 policy metadata，
   然后启动主臂与从臂，最后启动 scheduler；不会启动 policy server。
5. 三项服务均显示 running 后，打开 scheduler control UI（主臂 `:8088`），先确认它处于
   `idle`。检查 `memory` 中的 `phase` 初值，以及 `memory_diagnostics` 的 `planned_k: 30`。
6. full 的 prediction 完整执行后，才应看到 `actual_k: 30`、`model_index: 29`、
   `row_number: 30` 的反馈。未完成的 chunk 不应提前更新 phase。

只在现场操作员明确放行后，才从 idle 切换到 teleop 或 autonomous。不要把启动服务、
metadata 通过或 UI 可访问视为真机动作验收；homing、execute、UDP action 和 autonomous 都由现场
安全流程单独决定。

## serial 切换

full 通过后，再在 Policy Manager 为 serial 建立独立实例。确认新实例 running 和 metadata
正确后，把 GUI 设置中的 `RB_POLICY_URL` 改为该实例卡片提供的 URL，并按相同 GUI 流程重新检查和启动。
同一时刻 scheduler 只能连接一个 policy 实例；不要同时运行 full 和 serial 的 scheduler。
