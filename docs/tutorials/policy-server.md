# Policy Server 部署

在 GPU 机器上部署 policy server：先配置好 openpi 环境，然后把 robot-bridge
装进**同一个 venv**。

## 1. 安装 openpi

按 openpi README 安装（我们用 fork [xucj98/openpi](https://github.com/xucj98/openpi)，
含训练配置）。需要先装好 [uv](https://docs.astral.sh/uv/)：

```bash
ssh -A policy-server
mkdir -p ~/Projects && cd ~/Projects
git clone --recurse-submodules git@github.com:xucj98/openpi.git
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync            # SKIP_SMUDGE：LeRobot 依赖需要
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install pip        # openpi README 之外的额外一步：robot-bridge 用 pip 安装
```

## 2. 安装 robot-bridge

```bash
cd ~/Projects
git clone git@github.com:xucj98/robot-bridge.git
cd robot-bridge
source ~/Projects/openpi/.venv/bin/activate
pip install -e .
```

## 3. 环境变量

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
# 多 GPU 机器选卡（默认 0）：
# export RB_POLICY_GPU=1
```

## 4. 启动（本机发起）

在**本机**执行（需本机设置 `RB_POLICY_SSH=<ssh-target>`）：

```bash
bash scripts/remote_server/run_policy_server.sh
```

首次运行会下载 paligemma tokenizer；日志出现
`WebSocket server listening on 0.0.0.0:8946` 即就绪。重跑同一脚本 =
reattach 查看日志，Ctrl-B d 脱离，Ctrl-C 停止。

## 5. 离线验证（在推理机上直接运行）

不动真机验证推理链路：在数据集上回放推理，产出 pred-vs-GT 曲线和
metrics.json（写入 `logs/`）。

与第 4 步无关——该脚本在推理机本地 tmux 里**自起一套独立的三件套**：
policy server（默认端口 **8010**，非部署用的 8946）+ 离线 robot server
（9010，回放数据集）+ 离线 scheduler，跑完互不影响常驻服务。三个进程
默认都用 openpi 的 venv（robot-bridge 已装在里面），可用 `RB_PY` 覆盖。

```bash
ssh policy-server
echo 'export RB_X2ROBOT_OFFLINE_DATASET_DIR=<数据集目录>' >> ~/.robot_bridge_env.sh

cd ~/Projects/robot-bridge
bash scripts/tests/openpi/test_pi0_offline_e2e.sh
# GPU 选卡: CUDA_VISIBLE_DEVICES=1 bash scripts/tests/openpi/test_pi0_offline_e2e.sh
# 额外参数透传给 scheduler --overrides，例如:
#   bash ... params.master_source=last_infer params.phase_source=last_infer
```
