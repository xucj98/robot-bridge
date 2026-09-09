# X1Pro 部署与测试

本文档记录 X1Pro 机器人侧的 `robot-bridge` 部署流程，以及最小可用的 async server 测试流程。

## 前置条件

本机需要能通过 SSH 登录机器人，例如：

```bash
ssh robot-server
```

如果机器人不能直接访问 GitHub，本机需要有可用代理，例如 WSL 下 Clash 常见为：

```bash
export ALL_PROXY=socks5h://127.0.0.1:7897
```

也可以使用专门给部署脚本读取的变量：

```bash
export RB_DEPLOY_PROXY=socks5h://127.0.0.1:7897
```

部署脚本只有在传入 `--proxy` 时才会使用本机代理；代理地址会优先从 `RB_DEPLOY_PROXY` 读取，其次读取 `ALL_PROXY` / `all_proxy`。当前 GitHub SSH 访问链路要求本机代理是 SOCKS 代理。

部署脚本默认使用本机 `~/.ssh/id_ed25519` 创建临时 `ssh-agent`，并通过 `ssh -A` 转发给机器人，用于在机器人上 clone GitHub 私有仓库。

## 自动部署

推荐优先使用自动部署脚本：

```bash
cd ~/Projects/robot-bridge
bash scripts/deployment/x1pro.sh robot-server
```

如果机器人不能直接访问 GitHub，用 `--proxy` 让机器人通过本机代理访问 GitHub：

```bash
bash scripts/deployment/x1pro.sh --proxy robot-server
```

脚本会完成以下事情：

- 在机器人上 clone 或强制同步 `robot-bridge` 和 `sdk_robot` 到最新 `origin/main`
- 安装 `python3.12-venv` 和 `curl`
- 创建 `~/Projects/sdk_robot/.venv`
- 安装 `x2robot==1.0.9`
- 在同一个 venv 中安装 `robot-bridge`
- 写入 `~/.robot_bridge_env.sh`

部署后，机器人上的关键环境变量应为：

```bash
export RB_REPO=$HOME/Projects/robot-bridge
export RB_ROBOT_PORT=9946
export RB_PY=$HOME/Projects/sdk_robot/.venv/bin/python
export RB_X1PRO_SDK_URL=x2://127.0.0.1:50051
```

## Memory v1 scheduler 轻量依赖

`x1pro.sh` 只部署从臂 SDK 和 robot server。带 `memory_config` 的 checkpoint
在 scheduler 机器上还需要轻量 `openpi-client` wheel；它复用 scheduler 的 `RB_PY`，
不会安装 OpenPI 训练环境。按
[Memory v1 scheduler 安装说明](../reference/memory-v1-scheduler.md#scheduler-侧安装-openpi-client)
从已 review 的 OpenPI commit 构建 wheel，并在 scheduler 机器执行该文档中的
`install_openpi_client.sh` 命令。

## 手动部署

如果要手动部署，先从本机登录机器人。已有 ssh-agent 时可以直接：

```bash
ssh -A robot-server
```

如果本机还没有 ssh-agent，可以临时启动一个：

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
ssh -A robot-server
```

在机器人上执行：

```bash
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3.12-venv curl

mkdir -p ~/Projects
cd ~/Projects
git clone --depth 1 git@github.com:xucj98/robot-bridge.git
git clone --depth 1 git@github.com:X-Square-Robot/sdk_robot.git

cd ~/Projects/sdk_robot
python3 -m venv .venv --prompt sdk_robot
.venv/bin/python -m pip install --upgrade pip
curl -L -o /tmp/x2robot-1.0.9-py3-none-any.whl \
  https://github.com/X-Square-Robot/sdk_robot/releases/download/v1.0.9/x2robot-1.0.9-py3-none-any.whl
.venv/bin/python -m pip install /tmp/x2robot-1.0.9-py3-none-any.whl

cd ~/Projects/robot-bridge
~/Projects/sdk_robot/.venv/bin/python -m pip install -e .
```

写入机器人侧环境变量：

```bash
touch ~/.robot_bridge_env.sh
grep -qxF 'source ~/.robot_bridge_env.sh' ~/.bashrc || echo 'source ~/.robot_bridge_env.sh' >> ~/.bashrc
grep -qxF 'source ~/.robot_bridge_env.sh' ~/.profile || echo 'source ~/.robot_bridge_env.sh' >> ~/.profile

cat > ~/.robot_bridge_env.sh <<'EOF'
export RB_REPO=$HOME/Projects/robot-bridge
export RB_ROBOT_PORT=9946
export RB_PY=$HOME/Projects/sdk_robot/.venv/bin/python
export RB_X1PRO_SDK_URL=x2://127.0.0.1:50051
EOF
```

如果刚才是临时启动的本机 ssh-agent，退出远端 SSH 后可以关闭它：

```bash
ssh-agent -k
```

## 启动 X1Pro Robot Server

在本机设置机器人 SSH 目标：

```bash
export RB_ROBOT_SSH=robot-server
```

启动机器人侧 server：

```bash
cd ~/Projects/robot-bridge
bash scripts/remote_server/run_x1pro_server.sh
```

## 运行 Async 测试

保持 robot server 运行后，可以在本机或机器人本机运行 async 测试。

### 在机器人运行

如果测试脚本直接在机器人上运行，默认会连接机器人本地 server：

```bash
ssh robot-server
cd ~/Projects/robot-bridge
python scripts/tests/x1pro/x1pro_server_async.py \
  --iterations 10 \
  --output-dir logs/x1pro_async_test
```

默认 URL 是 `ws://127.0.0.1:9946`，适合验证 robot server、SDK 控制链路和测试脚本本身。测试完成后，可以从本机把日志拉回来：

```bash
bash scripts/utils/pull_logs.sh robot-server
```

日志会同步到本地 `logs/robot-server/` 下。

### 在本机运行

如果测试脚本在本机运行，推荐先设置 `RB_ROBOT_URL`：

```bash
cd ~/Projects/robot-bridge
export RB_ROBOT_URL=ws://<robot-ip>:9946
python scripts/tests/x1pro/x1pro_server_async.py \
  --iterations 10 \
  --output-dir logs/x1pro_async_test
```

本机运行主要用于测试本机到机器人的 WebSocket 网络链路，包括延迟、抖动和图像传输开销。

也可以不设置环境变量，直接手写 `--robot-url`：

```bash
python scripts/tests/x1pro/x1pro_server_async.py \
  --robot-url ws://<robot-ip>:9946 \
  --iterations 10 \
  --output-dir logs/x1pro_async_test
```

测试完成后，结果图和日志会写入 `--output-dir` 指定的目录。

## X1Pro Master 部署与启动

主臂机器的部署流程与从臂基本一致，使用 master 侧部署脚本：

```bash
bash scripts/deployment/x1pro_master.sh x1pro-m
```

如果主臂机器不能直接访问 GitHub，同样可以走本机代理：

```bash
bash scripts/deployment/x1pro_master.sh --proxy x1pro-m
```

部署后，主臂机器上的关键环境变量应为：

```bash
export RB_REPO=$HOME/Projects/robot-bridge
export RB_ROBOT_PORT=9948
export RB_PY=$HOME/Projects/sdk_robot/.venv/bin/python
export RB_X1PRO_MASTER_SDK_URL=x2://127.0.0.1:50051
```

在本机启动 master server 前，还需要配置主臂 SSH 目标：

```bash
export RB_MASTER_SSH=x1pro-m
```

启动主臂侧 server：

```bash
cd ~/Projects/robot-bridge
bash scripts/remote_server/run_x1pro_master_server.sh
```
