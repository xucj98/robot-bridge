# 快速开始：从零跑通三端部署

> 目标：在 policy 机（GPU）、从臂机、主臂机上装好 robot-bridge，在本机
> 一条命令跑起端到端接管测试。机器人侧细节见 [x1pro.md](x1pro.md)。

约定：所有机器的 `RB_*` 环境变量写在各自的 `~/.robot_bridge_env.sh`
（由 `~/.bashrc` 和 `~/.profile` source）；`run_*.sh` 脚本从本机 ssh 到
目标机器、在远端 tmux 会话中启动服务。

## 1. Policy server（GPU 机器）

按 [policy-server.md](policy-server.md) 部署：装好 openpi 环境 →
robot-bridge `pip install -e .` 进同一 venv → 配 `RB_POLICY_PORT` 等变量。
启动方式二选一：

- **推荐**：按 [policy-manager.md](policy-manager.md) 起 policy manager，
  浏览器 `http://<policy-ip>:8100/` 同步/部署模型（支持开机自启，之后
  换模型不再碰 ssh 和环境变量）；
- 手工兜底：配 `RB_OPENPI_POLICY_DIR` 后本机
  `bash scripts/remote_server/run_policy_server.sh`（若 manager 已托管
  policy server，该脚本会探测到端口占用并跳过）。

policy-server.md 也包含不动真机的离线数据集验证方法。

## 2. 从臂与主臂（自动部署）

本机执行（细节与代理配置见 [x1pro.md](x1pro.md)）：

```bash
bash scripts/deployment/x1pro.sh <robot-ssh>            # 从臂，写 RB_ROBOT_PORT=9946
bash scripts/deployment/x1pro_master.sh <master-ssh>    # 主臂，写 RB_ROBOT_PORT=9948
# 机器不能直连 GitHub 时加 --proxy（本机需有 SOCKS 代理）
```

注意：**不要在主臂机上跑 x1pro.sh**——两个脚本写的 `RB_ROBOT_PORT` 不同
（master 也是 robot，每台机器一份 `RB_ROBOT_PORT`）。

## 3. 本机环境变量

```bash
export RB_POLICY_SSH=<policy-ssh>   RB_POLICY_URL=ws://<policy-ip>:8946
export RB_ROBOT_SSH=<robot-ssh>     RB_ROBOT_URL=ws://<robot-ip>:9946
export RB_MASTER_SSH=<master-ssh>   RB_MASTER_URL=ws://<master-ip>:9948
export RB_SCHEDULER_SSH=<scheduler-ssh>
```

之后代码改动用 `bash scripts/utils/push_code.sh auto` 同步到所有机器。

## 4. 端到端启动

```bash
bash scripts/launch/x1pro_takeover.sh
```

会在本机 tmux 里开 4 个 pane，分别拉起 policy / 从臂 / 主臂 / scheduler。
操作界面（数据采集员用）：浏览器打开 `http://<scheduler-ip>:8088/`，
功能与快捷键见 [scheduler-control-ui.md](../reference/scheduler-control-ui.md)。

停止：`tmux kill-session -t takeover_e2e`（远端服务在各自 tmux 会话里，
重跑 `run_*.sh` 即 reattach，Ctrl-C 停止）。
