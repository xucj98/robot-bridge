# 快速开始：从零跑通三端部署

> 目标：在 policy 机（GPU）、从臂机、主臂机上装好 robot-bridge，在本机
> 一条命令跑起端到端接管测试。机器人侧细节见 [x1pro.md](x1pro.md)。

约定：所有机器的 `RB_*` 环境变量写在各自的 `~/.robot_bridge_env.sh`
（由 `~/.bashrc` 和 `~/.profile` source）；`run_*.sh` 脚本从本机 ssh 到
目标机器、在远端 tmux 会话中启动服务。

## 1. Policy server（GPU 机器）

openpi 环境需要手工装一次（参考 openpi 仓库 README）：

```bash
ssh -A policy-server
mkdir -p ~/Projects && cd ~/Projects
git clone git@github.com:Physical-Intelligence/openpi.git
cd openpi && uv sync            # 详见 openpi README
uv pip install pip

# robot-bridge 装进 openpi 的 venv
cd ~/Projects
git clone git@github.com:xucj98/robot-bridge.git
cd robot-bridge
source ~/Projects/openpi/.venv/bin/activate
pip install -e .
```

配置环境变量（远端）：

```bash
grep -qxF 'source ~/.robot_bridge_env.sh' ~/.bashrc  || echo 'source ~/.robot_bridge_env.sh' >> ~/.bashrc
grep -qxF 'source ~/.robot_bridge_env.sh' ~/.profile || echo 'source ~/.robot_bridge_env.sh' >> ~/.profile

cat >> ~/.robot_bridge_env.sh <<'EOF'
export RB_REPO=$HOME/Projects/robot-bridge
export RB_OPENPI_POLICY_DIR=<checkpoint 目录>
export RB_POLICY_PORT=8946
EOF
# 老 checkpoint（无 metadata/ 目录）才需要：
# export RB_OPENPI_POLICY_CONFIG=<config-name>
```

启动（本机执行，服务跑在远端 tmux 会话 rb_policy 里）：

```bash
bash scripts/remote_server/run_policy_server.sh
# 首次运行会下载 paligemma tokenizer；看到
# "WebSocket server listening on 0.0.0.0:8946" 即就绪
```

## 2. 离线数据集验证（可选，不动真机）

在有数据集的机器上：

```bash
echo 'export RB_X2ROBOT_OFFLINE_DATASET_DIR=<数据集目录>' >> ~/.robot_bridge_env.sh
cd ~/Projects/robot-bridge
bash scripts/tests/openpi/test_pi0_offline_e2e.sh
# 评测结果写入 logs/
```

## 3. 从臂与主臂（自动部署）

本机执行（细节与代理配置见 [x1pro.md](x1pro.md)）：

```bash
bash scripts/deployment/x1pro.sh <robot-ssh>            # 从臂，写 RB_ROBOT_PORT=9946
bash scripts/deployment/x1pro_master.sh <master-ssh>    # 主臂，写 RB_ROBOT_PORT=9948
# 机器不能直连 GitHub 时加 --proxy（本机需有 SOCKS 代理）
```

注意：**不要在主臂机上跑 x1pro.sh**——两个脚本写的 `RB_ROBOT_PORT` 不同
（master 也是 robot，每台机器一份 `RB_ROBOT_PORT`）。

## 4. 本机环境变量

```bash
export RB_POLICY_SSH=<policy-ssh>   RB_POLICY_URL=ws://<policy-ip>:8946
export RB_ROBOT_SSH=<robot-ssh>     RB_ROBOT_URL=ws://<robot-ip>:9946
export RB_MASTER_SSH=<master-ssh>   RB_MASTER_URL=ws://<master-ip>:9948
export RB_SCHEDULER_SSH=<scheduler-ssh>
```

之后代码改动用 `bash scripts/rsync/push_code.sh auto` 同步到所有机器。

## 5. 端到端启动

```bash
bash scripts/tests/test_pi0_x1pro_takeover_e2e.sh
```

会在本机 tmux 里开 4 个 pane，分别拉起 policy / 从臂 / 主臂 / scheduler。
操作界面（数据采集员用）：浏览器打开 `http://<scheduler-ip>:8088/`，
功能与快捷键见 [scheduler-control-ui.md](../reference/scheduler-control-ui.md)。

停止：`tmux kill-session -t takeover_e2e`（远端服务在各自 tmux 会话里，
重跑 `run_*.sh` 即 reattach，Ctrl-C 停止）。
