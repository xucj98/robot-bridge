# Table-1000 场景 000010 rollout

在 Table-1000 的 Python 3.12 环境中准备 Isaac Sim、机器人和场景物理资产。版本化资产目录应包含 000010 场景引用的 X1Pro 和物体。分配的 GPU 用于渲染，默认物理后端为 CPU。

从 Table-1000 根目录安装 robot-bridge。使用 `uv sync` 更新 Table-1000 环境后重新安装。

```bash
export SIM_ROOT=/path/to/table-1000
export BRIDGE_ROOT=/path/to/robot-bridge
cd "$SIM_ROOT"
uv pip install -e "$BRIDGE_ROOT"
```

OpenPI 环境使用其自己的锁定依赖。安装 robot-bridge 的可编辑包时保留 OpenPI 环境中的 NumPy、Hugging Face Hub 和 OpenCV 版本。

```bash
uv pip install --python /path/to/openpi/.venv/bin/python --no-deps -e "$BRIDGE_ROOT"
```

启动两个服务。两个进程需要能够通过 WebSocket 访问，下面用同一节点的回环地址。Slurm 上分别为仿真申请渲染 shard，为 OpenPI 申请整卡。资产位于其他目录时设置 `RB_TABLE1000_ASSETS`。启动 Isaac 前加载集群的 Kit 缓存环境。

```bash
cd "$BRIDGE_ROOT"
source /etc/profile.d/kit-cache.sh
RB_TABLE1000_ROOT="$SIM_ROOT" "$SIM_ROOT/.venv/bin/python" scripts/run_robot_server.py \
  --config configs/robot_controllers/table1000.yaml --host 127.0.0.1 --port 20043
```

```bash
cd "$BRIDGE_ROOT"
RB_OPENPI_POLICY_DIR=/path/to/checkpoint /path/to/openpi/.venv/bin/python scripts/run_policy_server.py \
  --config configs/policy_backends/openpi.yaml --host 127.0.0.1 --port 20045
```

用部署的 OpenPI scheduler 配置执行闭环评测。输出目录需要与 robot server 共享，因为 robot server 写视频。超时用仿真秒计。

```bash
cd "$BRIDGE_ROOT"
"$SIM_ROOT/.venv/bin/python" scripts/eval_table1000.py \
  --policy-url ws://127.0.0.1:20045 --robot-url ws://127.0.0.1:20043 \
  --seeds 0 1 2 --drawer-order 0 --timeout-s 180 --output "$SIM_ROOT/outputs/rollout"
```

`--drawer-order` 取专家 0000 至 0004 的编号。默认指令为 `tidy up the table`。用 `--prompt` 传单条训练指令，或用 `--prompts` 按专家编号传入五条训练指令。切换分配顺序时同时选择对应的训练指令。场景自带初态使用布局 0，其他布局需要场景声明。

使用 `configs/policy_backends/move.yaml` 可以验证链路。给评测入口加 `--overrides params.policy_hz=20 params.state_history_size=3 params.state_future_size=3 params.state_step=1`，并把超时设为约 1.4 秒。Move 的目标是末端沿 Z 移动，整理任务应以超时结束。

## 验收

查看 `summary.json` 的逐 seed 终止原因及成功率。包含基础设施错误的批次将成功率留空，并通过非零退出码报告错误。每个完成的 seed 的 JSON 含三层抽屉与 11 件物品的判分，旁边的 MP4 为场景广角回放。仿真队列及 RPC 约定见 [Robot Server API](../reference/robot-server-api.md#table-1000-controller)。
