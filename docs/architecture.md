# Architecture Design

## Overview

This system deploys trained VLA policies (e.g. Pi0) on physical robots using a **three-service architecture**: Policy Server, Robot Server, and Scheduler. All three communicate over a shared transport layer (WebSocket + msgpack-numpy).

```
┌──────────────────────────┐       ┌─────────────┐       ┌──────────────────────────┐
│     Policy Server        │       │  Scheduler  │       │     Robot Server         │
│  (cloud / GPU machine)   │       │  (edge)     │       │  (robot / device)        │
│                          │       │             │       │                          │
│  deploy.policy_server    │       │ deploy.     │       │  deploy.robot_server     │
│  ├─ Direct model loading │◄──────┤ scheduler   ├──────►│  ├─ x2robot SDK          │
│  ├─ Pi0 inference        │ infer │             │  obs  │  ├─ Sensor collection    │
│  ├─ WebSocket Server     │       │  Business   │       │  │   - 3 cameras         │
│  │   port 8000           │──────►│  logic:     │◄──────│  │   - dual arm poses    │
│  │                       │ action│  state seq  │ execute│  │   - grippers          │
│  └─ PolicyBackend        │       │  master_q   │       │  ├─ 200Hz control loop   │
│                          │       │  move_steps │       │  │   - set_end_pose      │
│                          │       │  interp     │       │  │   - set_gripper       │
│                          │       │             │       │  └─ ActionExecutor thread │
└──────────────────────────┘       └─────────────┘       └──────────────────────────┘
         ▼                                                       ▼
         └─────────── deploy.transport (WebSocket + msgpack) ───┘
```

## Design Principles

1. **High-frequency control stays local** — Robot Server executes `set_end_pose` at 200Hz internally, avoiding WiFi jitter.
2. **Network carries obs and action sequences only** — Images and state travel over the network; high-frequency control commands do not.
3. **Business logic in Scheduler** — Robot Server and Policy Server are thin services with no business logic.
4. **Symmetric transport** — Both connections (scheduler↔policy, scheduler↔robot) use the same `deploy.transport` layer.
5. **Pluggable backends** — Policy backends (openpi, others) and robot backends (real, mock, dataset replay) are interchangeable.

---

## Component Design

### 1. Policy Server (`deploy.policy_server`)

**Environment**: openpi (Python 3.11, JAX + CUDA)

**Responsibilities**:
- Load Pi0 model checkpoint directly (no `serve_policy.py` needed)
- Receive obs dict, call `policy.infer(obs)`, return actions
- Stateless — no business logic

**Backend interface**:
```python
class PolicyBackend:
    def infer(self, obs: dict) -> dict:
        """Input: {images, state, prompt} → Output: {actions}"""
```

Current implementation: `OpenPiBackend` — loads openpi checkpoint in-process.

**Startup**:
```bash
python -m deploy.policy_server \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20 \
  --port 8000
```

### 2. Robot Server (`deploy.robot_server`)

**Environment**: sdk_robot (Python 3.12, x2robot SDK)

**Responsibilities**:
- Connect to x2robot SDK (`x2://192.168.31.174:50051`)
- Set SDK mode + END_POSE control mode
- Respond to `get_obs`: collect 3 camera images + dual arm end poses + gripper positions
- Respond to `execute`: receive action sequence, execute at 200Hz in background thread
- Maintain `ActionExecutor` daemon thread to avoid blocking obs collection

**Controller interface**:
```python
class RobotControllerBase:
    def get_obs(self) -> dict
    def execute_one_step(self, left_action: np.ndarray, right_action: np.ndarray)
    def homing(self)
```

Current implementations: `RobotController` (real), `MockRobotController` (local testing).

**Startup**:
```bash
# Real robot
python -m deploy.robot_server --sdk-url x2://192.168.31.174:50051 --port 9000

# Mock mode (no physical robot)
python -m deploy.robot_server --mock --port 9000
```

### 3. Scheduler (`deploy.scheduler`)

**Environment**: openpi (for config/norm_stats loading) or standalone (with manual params)

**Responsibilities**:
- Connect to Policy Server and Robot Server via `deploy.transport`
- Run main loop: `get_obs → build_state → infer → extract_actions → execute`
- State sequence construction (history + current + future)
- Master queue management (virtual leader for sm2sm mode)
- `move_steps` / `latency_step` control
- `only_right_obs` masking (zero-out left arm state using norm_stats mean)
- Action interpolation (optional)

**Startup**:
```bash
python -m deploy.scheduler \
  --policy-host <gpu_ip> --policy-port 8000 \
  --robot-host <robot_ip> --robot-port 9000 \
  --policy-config pick_sm2sm \
  --policy-dir checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20
```

---

## Interface Specification

### Transport Layer (`deploy.transport`)

All messages are plain `dict` values. Supported value types:

| Type | Support | Notes |
|------|---------|-------|
| `np.ndarray` | ✅ | Encoded as `{__ndarray__, data, dtype, shape}` |
| `bytes` | ✅ | Raw bytes (e.g. JPEG data) |
| `str` | ✅ | |
| `int` / `float` / `bool` | ✅ | |
| `None` | ✅ | |
| `list` / `dict` (nested) | ✅ | Recursive |

For image data, callers can send either decoded `np.ndarray (H,W,3) uint8` or raw `bytes` (JPEG compressed). Both are fully supported.

### Interface A: Scheduler ↔ Robot Server

Request-response protocol. Each request is a dict with a `cmd` field.

#### A.1 `get_obs` — Get observation

**Request**:
```python
{"cmd": "get_obs"}
```

**Response**:
```python
{
    "status": "ok",
    "obs": {
        "images": {
            "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
            "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
            "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
        },
        "slave_state": np.ndarray,  # (14,) float32
        "grippers":    np.ndarray,  # (2,) float32
    }
}
```

**`slave_state` 14-dim layout**:
```
Index  Meaning
0-2    Left arm end position [x, y, z] (meters)
3-5    Left arm end orientation [roll, pitch, yaw] (radians, xyz euler)
6      Left gripper position (0.0 ~ 4.5)
7-9    Right arm end position [x, y, z]
10-12  Right arm end orientation [roll, pitch, yaw]
13     Right gripper position
```

#### A.2 `execute` — Execute action sequence

**Request**:
```python
{
    "cmd": "execute",
    "actions": np.ndarray,  # (N, 14) float32
}
```

**`actions` 14-dim layout** (same as `slave_state`):
```
Each row: [left_x, left_y, left_z, left_r, left_p, left_y, left_gripper,
           right_x, right_y, right_z, right_r, right_p, right_y, right_gripper]
```

These are **absolute end-effector poses** passed directly to `set_end_pose`. Euler angles (xyz order) are converted to quaternions inside Robot Server.

**Response** (non-blocking, default):
```python
{"status": "ok", "queued": N}
```

**Response** (blocking, `--blocking-execute`):
```python
{"status": "ok", "executed": N}
```

#### A.3 `is_idle` — Query execution status

**Response**:
```python
{"status": "ok", "idle": bool, "step": int, "total": int}
```

#### A.4 `stop` / A.5 `homing`

```python
{"cmd": "stop"}    →  {"status": "ok"}
{"cmd": "homing"}  →  {"status": "ok"}
```

### Interface B: Scheduler ↔ Policy Server

Same transport layer, same protocol.

**Request** (obs dict):
```python
{
    "images": {
        "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
        "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
        "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
    },
    "prompt": str,
    "state": np.ndarray,    # (seq_len, 32) float32
}
```

**Response**:
```python
{
    "actions": np.ndarray,       # (action_horizon, action_dim) = (30, 28)
    "policy_timing": dict,       # {"infer_ms": float}
}
```

---

## Scheduler Main Loop

```
Each iteration (target_hz=10Hz, i.e. 100ms/iter):

1. get_obs → Robot Server          (~20-50ms)
2. build state sequence             (<1ms)
   - slave_history + master_queue → (6, 32) state
   - only_right_obs masking
3. infer → Policy Server            (~70-100ms GPU, ~77ms measured)
4. extract master actions           (<1ms)
   - actions[:, 14:28] → (30, 14)
   - skip latency_step=2, take move_steps=15 → (15, 14)
5. update master_queue              (<1ms)
6. prepend last_master, interpolate  (<1ms)
   - (16, 14) → interpolate(factor=3) → (46, 14)
7. execute → Robot Server           (~5ms network)
   - Robot Server executes 200Hz in background (46 frames ≈ 230ms)
8. rate limit: sleep to target_hz
```

---

## Key Parameters

### Model parameters (pick_sm2sm)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `policy_mode` | `sm2sm` | slave+master → slave+master |
| `action_horizon` | 30 | Model predicts 30 steps at once |
| `action_dim` | 28 | slave(14) + master(14) |
| `state_history_size` | 3 | State sequence includes 3 history frames |
| `state_future_size` | 2 | State sequence includes 2 future frames |
| `only_right_obs` | True | Only observe right arm (left arm masked with mean) |

### Runtime parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `move_steps` | 15 | How many predicted steps to execute per inference |
| `latency_step` | = state_future_size | Skip first N predictions (latency compensation) |
| `interpolate_multiplier` | 3 | Action interpolation factor (16 → 46 steps) |
| `target_hz` | 10 | Scheduler loop frequency |
| `control_hz` | 200 | Robot Server execution frequency |

### Data dimension reference

| Data | Shape | dtype | Description |
|------|-------|-------|-------------|
| Image | (H, W, 3) | uint8 | RGB, resized to 224x224 inside model |
| slave_state | (14,) | float32 | Current slave arm state |
| state (model input) | (6, 32) | float32 | History sequence, padded to action_dim |
| actions (model output) | (30, 28) | float32 | Full prediction sequence |
| master_actions | (15, 14) | float32 | Extracted for execution |
| exec_actions | (46, 14) | float32 | Interpolated, sent to Robot Server |

---

## Environment Requirements

| Component | Python env | Key dependencies |
|-----------|-----------|-----------------|
| Policy Server | openpi (3.11) | jax[cuda12], openpi |
| Robot Server | sdk_robot (3.12) | x2robot, grpcio |
| Scheduler | openpi or standalone | numpy, scipy, websockets, msgpack |

Robot Server does not depend on openpi. Scheduler can run without openpi if config params are passed manually.
