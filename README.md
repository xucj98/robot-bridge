# robot-vla-deploy

Deploy infrastructure for VLA (Vision-Language-Action) policies on physical robots.

## Architecture

Three independent services communicate over a shared transport layer:

```
┌──────────────────────┐       ┌─────────────┐       ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │       │   Robot Server       │
│   (云 / GPU 机器)     │       │  (边侧)      │       │   (端侧 / 机器人)     │
│                      │ infer │             │  obs  │                      │
│   deploy.policy_     │◄──────┤             ├──────►│   deploy.robot_      │
│   server             │       │  deploy.    │       │   server             │
│                      │──────►│  scheduler  │◄──────│                      │
│   直加载 Pi0 模型     │ action│             │ execute│  x2robot SDK         │
│   port 8000          │       │             │       │  200Hz 本地执行       │
│                      │       │             │       │  port 9000           │
└──────────────────────┘       └─────────────┘       └──────────────────────┘
         ▲                                                    ▲
         │              deploy.transport                      │
         └────────── WebSocket + msgpack-numpy ───────────────┘
```

## Deployment

| 位置 | 前置环境 | 安装 | 运行 |
|------|---------|------|------|
| **云** (GPU server) | openpi (JAX+CUDA) | `pip install -e .` | `python -m deploy.policy_server` |
| **端** (robot) | sdk_robot (x2robot) | `pip install -e .` | `python -m deploy.robot_server` |
| **边** (edge) | 无 | `pip install .` | `python -m deploy.scheduler` |

## Quick Start

```bash
# 1. Policy Server (on GPU machine, openpi env)
python -m deploy.policy_server \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20 \
  --port 8000

# 2. Robot Server (on robot, sdk_robot env)
python -m deploy.robot_server \
  --sdk-url x2://192.168.31.174:50051 \
  --port 9000

# 3. Scheduler (anywhere)
python -m deploy.scheduler \
  --policy-host <gpu_ip> --policy-port 8000 \
  --robot-host <robot_ip> --robot-port 9000 \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20
```

### Local Testing (no robot needed)

```bash
# Terminal 1: Mock Robot Server
python -m deploy.robot_server --mock --port 9000

# Terminal 2: Policy Server (needs openpi env)
python -m deploy.policy_server \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20

# Terminal 3: Scheduler (3 iterations)
python -m deploy.scheduler \
  --robot-host localhost --robot-port 9000 \
  --policy-host localhost --policy-port 8000 \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20 \
  --num-iterations 3
```

## Repository Structure

```
robot-vla-deploy/
├── pyproject.toml
├── src/deploy/
│   ├── transport.py          # Communication layer (WebSocket + msgpack)
│   ├── policy_server.py      # Policy server (direct model loading)
│   ├── robot_server.py       # Robot server (obs collection + action execution)
│   ├── scheduler.py          # Scheduler (state sequence, master_queue, interpolation)
│   └── backends/             # Pluggable backends (mock, dataset replay, etc.)
├── scripts/                  # Utility scripts
├── tests/                    # Tests
└── docs/                     # Design documents
```

## Documentation

- [Architecture Design](docs/architecture.md) — detailed component and interface design
