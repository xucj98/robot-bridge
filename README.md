# robot-bridge

Deployment framework connecting trained policies to physical robots.

## Architecture

Three independent services communicate over a shared transport layer:

```
┌──────────────────────┐       ┌─────────────┐       ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │       │   Robot Server       │
│   (cloud / GPU)      │       │  (edge)     │       │   (robot / device)   │
│                      │ infer │             │  obs  │                      │
│   policy backend     │◄──────┤             ├──────►│   robot controller   │
│   (e.g. openpi Pi0)  │──────►│  state seq  │◄──────│   (e.g. x2robot)     │
│                      │ action│  master_q   │ execute│                      │
│   port 8000          │       │  interp     │       │   200Hz local loop   │
│                      │       │             │       │   port 9000          │
└──────────────────────┘       └─────────────┘       └──────────────────────┘
         ▼                                                       ▼
         └────────── robot_bridge.transport (WebSocket) ────────┘
```

## Deployment

| Location | Prerequisite | Install | Run |
|----------|-------------|---------|-----|
| **Cloud** (GPU server) | openpi (JAX+CUDA) | `pip install -e .` | `python scripts/run_policy_server.py` |
| **Device** (robot) | x2robot SDK | `pip install -e .` | `python scripts/run_robot_server.py` |
| **Edge** (any) | none | `pip install .` | `python scripts/run_scheduler.py` |

## Quick Start

### 1. Policy Server (on GPU machine, openpi env)

```bash
cd ~/Projects/robot-bridge
pip install -e .
python scripts/run_policy_server.py \
  --backend openpi \
  --policy-config pick_sm2sm \
  --policy-dir /path/to/checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20 \
  --port 8000
```

### 2. Robot Server (on robot, sdk_robot env)

```bash
cd ~/Projects/robot-bridge
pip install -e .
python scripts/run_robot_server.py \
  --controller x2robot \
  --sdk-url x2://192.168.31.174:50051 \
  --port 9000
```

### 3. Scheduler (anywhere)

```bash
cd ~/Projects/robot-bridge
pip install .
python scripts/run_scheduler.py \
  --policy-url ws://<gpu_ip>:8000 \
  --robot-url ws://<robot_ip>:9000 \
  --policy-config pick_sm2sm \
  --policy-dir /path/to/checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20
```

### Local Testing (no robot, no GPU)

```bash
cd ~/Projects/robot-bridge
pip install -e .

# Terminal 1: Mock Robot Server
python scripts/run_robot_server.py --controller mock --port 9000

# Terminal 2: Mock Policy Server
python scripts/run_policy_server.py --backend mock --port 8000

# Terminal 3: Scheduler (3 iterations)
python scripts/run_scheduler.py \
  --robot-url ws://localhost:9000 \
  --policy-url ws://localhost:8000 \
  --state-history-size 3 \
  --state-future-size 2 \
  --num-iterations 3
```

## Repository Structure

```
robot-bridge/
├── pyproject.toml
├── robot_bridge/
│   ├── transport/
│   │   ├── base.py              # TransportServer, TransportClient (abstract)
│   │   └── websocket.py         # WebSocket implementation
│   ├── policy/
│   │   ├── server.py            # Generic policy server
│   │   └── backends/
│   │       ├── base.py          # PolicyBackend (abstract)
│   │       ├── openpi.py        # OpenPI backend (direct model loading)
│   │       └── mock.py          # Mock backend (testing)
│   ├── robot/
│   │   ├── server.py            # Generic robot server + ActionExecutor
│   │   └── controllers/
│   │       ├── base.py          # RobotControllerBase (abstract)
│   │       ├── mock.py          # Mock controller (testing)
│   │       └── x2robot.py       # X2Robot controller (X1 Pro)
│   └── scheduler.py             # Scheduler (business logic)
├── scripts/                     # Entry points and test scripts
│   ├── run_policy_server.py
│   ├── run_robot_server.py
│   ├── run_scheduler.py
│   └── tests/
│       ├── test_mock_e2e.sh     # Mock + mock (any env)
│       └── test_pi0_mock_e2e.sh # Pi0 + mock (needs openpi env)
└── docs/
```

## Design

- **Base + implementation**: Each module has an abstract base class and concrete implementations. Adding a new policy framework or robot only requires implementing the base interface.
- **Lazy imports**: Heavy dependencies (openpi, x2robot) are imported lazily. The package itself only needs `numpy`, `scipy`, `opencv`, `websockets`, `msgpack`.
- **Symmetric transport**: Both scheduler↔policy and scheduler↔robot use the same transport layer.

## Documentation

- [Architecture Design](docs/architecture.md) — detailed component and interface design
