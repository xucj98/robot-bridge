# robot-bridge

连接训练好的 VLA 策略与物理机器人的部署框架。

## 架构

三个独立服务通过共享的传输层通信：

```
┌──────────────────────┐       ┌─────────────┐        ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │        │   Robot Server       │
│   (cloud / GPU)      │       │   (edge)    │        │   (robot / device)   │
│                      │ infer │             │  obs   │                      │
│   policy backend     │◄──────┤  state seq  ├───────►│   robot controller   │
│   (e.g. openpi Pi0)  │──────►│  interp     │◄───────│   (e.g. x1pro)       │
│                      │ action│  phase/     │ execute│   action queue       │
│   port 8000          │       │  prompt     │        │   100Hz exec loop    │
│                      │       │             │        │   port 9000          │
└──────────────────────┘       └─────────────┘        └──────────────────────┘
         ▼                                                       ▼
         └────────── robot_bridge.transport (WebSocket) ─────────┘
```

## 部署

| 位置 | 前置条件 | 安装 | 启动 |
|------|---------|------|------|
| **云端** (GPU 服务器) | openpi (JAX+CUDA) | `pip install -e .` | `python scripts/run_policy_server.py` |
| **设备** (机器人) | x2robot SDK | `pip install -e .` | `python scripts/run_robot_server.py` |
| **边缘** (任意) | 无 | `pip install -e .` | `python scripts/run_scheduler.py` |

## 快速开始

### 1. Policy Server（GPU 机器，openpi 环境）

```bash
cd ~/Projects/robot-bridge
pip install -e .
python scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --host 0.0.0.0 \
    --port 8000 \
    --overrides \
        params.policy_dir=/path/to/checkpoint/
# 训练配置从 checkpoint 的 metadata/ 自动加载；
# 老 checkpoint（无 metadata）需额外给 params.policy_config 和 params.policy_hz

```

### 2. Robot Server（机器人，sdk_robot 环境）

```bash
cd ~/Projects/robot-bridge
pip install -e .
python scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro.yaml \
    --host 0.0.0.0 \
    --port 9000 \
    --overrides \
        params.sdk_url=x2://<x2robot-sdk-ip>:50051
```

### 3. Scheduler（任意位置）

```bash
cd ~/Projects/robot-bridge
pip install -e .
python scripts/run_scheduler.py \
    --config configs/scheduler/openpi_sm2sm_sync.yaml \
    --policy-url ws://<policy-ip>:8000 \
    --robot-url ws://<robot-ip>:9000
```

### 本地测试（无需机器人和 GPU）

```bash
bash scripts/tests/local/test_mock_e2e.sh
```

> 完整的三端部署教程见 [docs/tutorials/quick-start.md](docs/tutorials/quick-start.md)。

## 仓库结构

```
robot-bridge/
├── pyproject.toml
├── robot_bridge/
│   ├── transport/
│   │   ├── codec.py                # 消息契约 + msgpack 编解码（共享）
│   │   ├── websocket.py            # request-response（RPC）一对
│   │   └── udp.py                  # fire-and-forget 消息推送一对
│   ├── policy/
│   │   ├── server.py               # 通用 policy server
│   │   └── backends/
│   │       ├── base.py             # PolicyBackend (抽象)
│   │       ├── openpi.py           # OpenPI 策略（直接加载模型）
│   │       ├── mock.py             # Mock 后端（测试用）
│   │       └── move.py             # 往复移动策略（测试用）
│   ├── robot/
│   │   ├── server.py               # 通用 robot server（WebSocket + 可选 UDP）
│   │   └── controllers/
│   │       ├── base.py             # RobotControllerBase (抽象)
│   │       ├── mock.py             # Mock 控制器（测试用）
│   │       ├── x2robot_offline.py  # 离线数据集回放（评测用）
│   │       ├── x1pro/              # X1 Pro 从臂（三进程：stream/exec/main）
│   │       └── x1pro_master/       # X1 Pro 主臂（遥操作源）
│   ├── scheduler/
│   │   ├── base.py                 # SchedulerBase（run_iteration、control 接入）
│   │   ├── control.py + static/    # 操作 Web UI + JSON WebSocket 控制面
│   │   ├── openpi_sm2sm_sync.py    # sm2sm 同步调度器
│   │   ├── openpi_sm2sm_async.py   # sm2sm 异步流水线调度器（+takeover 变体）
│   │   ├── openpi_smp2smp.py       # sm2sm+phase+prompt 真机调度器
│   │   ├── openpi_smp2smp_takeover.py # smp2smp + 接管（idle/teleop/autonomous）
│   │   └── openpi_smp2smp_offline.py  # smp2smp 离线评估调度器
│   ├── schema.py                   # schema 校验 / 生成
│   └── config.py                   # YAML 配置加载 + CLI 覆盖
├── configs/
│   ├── policy_backends/            # mock / move / openpi
│   ├── robot_controllers/          # mock / x1pro / x1pro_master / x2robot_offline
│   └── scheduler/                  # 各调度器一份 yaml（端口不进 config）
├── scripts/
│   ├── run_policy_server.py / run_robot_server.py / run_scheduler.py
│   ├── remote_server/              # ssh + tmux 拉起远端服务
│   ├── deployment/                 # x1pro.sh / x1pro_master.sh 一键部署
│   ├── rsync/push_code.sh          # 代码同步（auto 推所有 RB_*_SSH）
│   ├── bench/                      # 基准测试脚本
│   └── tests/                      # local / openpi / x1pro 分级测试
└── docs/                           # 见 docs/README.md 索引
    ├── tutorials/  reference/  design/  bench/
```

## 设计要点

- **基类 + 实现**：每个模块有抽象基类和具体实现。新增策略框架或机器人只需实现基类接口。
- **延迟导入**：重依赖（openpi, x2robot）延迟导入，包本身只需 `numpy`, `scipy`, `opencv`, `websockets`, `msgpack`。
- **对称传输层**：scheduler↔policy 和 scheduler↔robot 使用同一传输层。
- **配置驱动**：所有服务从 YAML 配置文件启动，支持 `--overrides key=value` CLI 覆盖（值按 YAML 解析）。
