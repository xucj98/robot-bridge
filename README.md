# robot-bridge

连接训练好的 VLA 策略与物理机器人的部署框架。

## 架构

三个独立服务通过共享的传输层通信：

```
┌──────────────────────┐       ┌─────────────┐        ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │        │   Robot Server       │
│   (云端 / GPU)        │       │  (边缘)     │        │   (机器人 / 设备)      │
│                      │ infer │             │  obs   │                      │
│   policy backend     │◄──────┤             ├───────►│   robot controller   │
│   (e.g. openpi Pi0)  │──────►│  state seq  │◄───────│   (e.g. x2robot)     │
│                      │ action│  master_q   │ execute│                      │
│   port 8000          │       │  interp     │        │   200Hz 本地循环      │
│                      │       │             │        │   port 9000          │
└──────────────────────┘       └─────────────┘        └──────────────────────┘
         ▼                                                       ▼
         └────────── robot_bridge.transport (WebSocket) ────────┘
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
    --config configs/robot_controllers/x2robot.yaml \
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
bash scripts/tests/test_mock_e2e.sh
```

## 仓库结构

```
robot-bridge/
├── pyproject.toml
├── robot_bridge/
│   ├── transport/
│   │   ├── base.py                 # TransportServer, TransportClient (抽象)
│   │   └── websocket.py            # WebSocket 实现
│   ├── policy/
│   │   ├── server.py               # 通用 policy server
│   │   └── backends/
│   │       ├── base.py             # PolicyBackend (抽象)
│   │       ├── openpi.py           # OpenPI 策略（直接加载模型）
│   │       ├── mock.py             # Mock 后端（测试用）
│   │       └── move.py             # 往复移动策略（测试用）
│   ├── robot/
│   │   ├── server.py               # 通用 robot server + ActionExecutor
│   │   └── controllers/
│   │       ├── base.py             # RobotControllerBase (抽象)
│   │       ├── mock.py             # Mock 控制器（测试用）
│   │       ├── x2robot_offline.py  # 自变量离线数据集（测试用）
│   │       └── x1pro.py            # X1 Pro 控制器
│   ├── scheduler/
│   │   ├── base.py                 # SchedulerBase（抽象）
│   │   ├── openpi_sm2sm_sync.py    # sm2sm 调度器（状态序列、插值）
│   │   ├── openpi_smp2smp.py       # sm2sm+phase 真机调度器（PhaseTracker、键盘交互）
│   │   ├── openpi_smp2smp_takeover.py # smp2smp + 接管（idle/teleop/autonomous）
│   │   └── openpi_smp2smp_offline.py  # sm2sm+phase 离线评估调度器
│   ├── schema.py                   # schema 校验 / 生成
│   └── config.py                   # YAML 配置加载 + CLI 覆盖
├── configs/
│   ├── policy_backends/            # mock.yaml, openpi.yaml
│   ├── robot_controllers/          # mock.yaml, x2robot.yaml
│   └── scheduler/                  # openpi_sm2sm_sync.yaml
├── scripts/                        # 入口脚本和测试脚本
│   ├── run_policy_server.py
│   ├── run_robot_server.py
│   ├── run_scheduler.py
│   └── tests/
│       ├── test_mock_e2e.sh     # mock + mock（任意环境）
│       └── test_pi0_mock_e2e.sh # Pi0 + mock（需要 openpi 环境）
└── docs/
    └── architecture.md
```

## 设计要点

- **基类 + 实现**：每个模块有抽象基类和具体实现。新增策略框架或机器人只需实现基类接口。
- **延迟导入**：重依赖（openpi, x2robot）延迟导入，包本身只需 `numpy`, `scipy`, `opencv`, `websockets`, `msgpack`。
- **对称传输层**：scheduler↔policy 和 scheduler↔robot 使用同一传输层。
- **配置驱动**：所有服务从 YAML 配置文件启动，支持 `--overrides key=value` CLI 覆盖（值按 YAML 解析）。
