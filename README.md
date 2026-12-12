# robot-bridge

连接训练好的 VLA 策略与真机或仿真机器人的部署框架。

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

## 部署与快速开始

见 [docs/tutorials/](docs/tutorials/)：

- [quick-start.md](docs/tutorials/quick-start.md) — 从零跑通三端部署 + 端到端测试
- [policy-server.md](docs/tutorials/policy-server.md) — Policy server（openpi 环境 + `pip install -e .`）
- [x1pro.md](docs/tutorials/x1pro.md) — 机器人侧一键部署（从臂/主臂）
- [table1000.md](docs/tutorials/table1000.md) — 在 Table-1000 中评测 X1Pro 策略
- [x1.md](docs/tutorials/x1.md) — X1 (turtle2) 机器人侧部署（容器内 ROS1 直控）

本地冒烟测试（无需机器人和 GPU）：

```bash
bash scripts/tests/local/test_mock_e2e.sh
```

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
│   │       ├── x1/                 # X1 (turtle2)，容器内 ROS1 直控
│   │       ├── table1000/          # Table-1000 Isaac Lab 仿真后端
│   │       ├── x1pro/              # X1 Pro 从臂（三进程：stream/exec/main）
│   │       └── x1pro_master/       # X1 Pro 主臂（遥操作源）
│   ├── scheduler/
│   │   ├── base.py                 # SchedulerBase（run_iteration、control 接入）
│   │   ├── control.py + static/    # 操作 Web UI + JSON WebSocket 控制面
│   │   ├── openpi.py               # openpi 真机调度器（phase/prompt 按 metadata 激活）
│   │   ├── openpi_takeover.py      # + 主臂接管（idle/teleop/autonomous）
│   │   └── openpi_offline.py       # 数据集回放评测调度器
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
│   ├── utils/                      # push_code.sh 同步、pull_logs.sh、reset_arm.py 等
│   ├── launch/                     # 真机整套系统日常启动入口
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
