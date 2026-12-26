# Policy Server 接口文档

> 与代码同步维护的 as-built 文档；批量接口与命令派发核对于 2026-12-25。

## 概述

Policy Server 运行在 GPU 机器上，加载 VLA 策略模型，提供推理服务。客户端通过 WebSocket 发送观测 dict，服务端返回预测动作 dict。

- **地址**：`ws://<host>:<port>`（默认 `ws://0.0.0.0:8000`）
- **协议**：WebSocket，同步请求-响应
- **序列化**：msgpack，支持 numpy ndarray、bytes、str、int/float/bool、None、list、dict

## 通用接口

服务支持 `infer`、`infer_batch`、`get_metadata` 和 `get_log`。请求必须带 `cmd`，未知命令和缺失命令都会返回错误。

### `infer` — 推理

除 `cmd` 外的字段作为观测 dict 传给 backend；具体字段（图像名称、state 维度、
actions 形状等）取决于后端实例，见下方各 backend 定义。

```python
{
    "cmd": "infer",
    "images": {<name>: np.ndarray, ...},   # (H, W, 3) uint8, RGB
    "prompt": str,
    "state":  np.ndarray,
    ...
}
```

### 响应（成功）

```python
{
    "status": "ok",
    "policy_timing": dict,
    "actions": np.ndarray,
}
```

### 响应（失败）

```python
{
    "status": "error",
    "message": str
}
```

### `infer_batch` — 批量推理

OpenPI 后端将 `observations` 列表交给 `Policy.infer_batch`。每个元素使用单条
`infer` 的观测字段，省略 `cmd`。同一批使用同一模型的输入规格，各条可以有不同指令。

```python
request = {"cmd": "infer_batch", "observations": [obs_a, obs_b]}
response = {"status": "ok", "actions": actions}
```

`actions` 是形状为 `[B, H, A]` 的浮点数组。第 i 项对应输入列表第 i 项，B 为观测数，
H 为 `action_horizon`，A 为数据空间的 `action_dim`。调度器保存每项对应的机器人行号。
服务使用同一把锁串行调用单条和批量推理。后端未实现批量推理时，返回
`{"status": "error", "message": "Backend does not support batched inference"}`。

### `get_log` — 查询最近日志

**请求**：`{"cmd": "get_log", "lines": 200}`

**响应**：`{"status": "ok", "lines": [str, ...]}`

返回进程内环形缓冲（最近 2000 行）中的最后 N 行格式化日志。robot server 支持同名命令。
scheduler 的 control UI 通过此命令远程查看各 server 日志。

### `get_metadata` — 查询训练时元数据

**请求**：`{"cmd": "get_metadata"}`

**响应**：`{"status": "ok", "metadata": {...}}`

OpenPI 的 metadata 包含 `policy_dir`（服务端加载的 checkpoint 路径）、`openpi_commit`
和 `policy_bridge_commit`（策略服务所用的两个 Git 版本）。无法从安装来源获取的版本为
`None`。这些字段用于追溯，调度器不会据此拦截请求。

其余 metadata 内容取决于 backend。OpenPI 从 checkpoint 的 `metadata/` 目录读取训练信息，
字段缺失时省略（scheduler 侧按 CLI `--overrides` > metadata > config yaml 解析，
没有兜底默认值，见 [architecture.md](../design/architecture.md)）：

```python
{
    "mode": "sm2sm",                  # x2robot policy mode（s2s/s2m/m2m/sm2m/sm2sm/smp2smp）
    "project_from_sm2sm": True,       # 投影 checkpoint：训练于完整 sm2sm 数据集，
                                      # 服务端 normalize 后投影到 mode。客户端照发
                                      # sm2sm 形态的 state；返回的 actions 已切到
                                      # mode 的输出半区。老 checkpoint 无此字段 =
                                      # 原生模式（scheduler 只接受输入部为 sm/smp
                                      # 的原生模式——sm2sm/smp2smp/sm2m；原生
                                      # s2s/s2m/m2m 启动即拒绝）
    "state_history_size": 3,          # state 序列布局
    "state_future_size": 3,
    "state_step": 1,
    "slave_state_dim": 14,
    "action_dim": 29,                 # 数据空间 action 宽度 = infer 返回的线上宽度
                                      # （sm2sm=28、含 phase=29、投影 *2m/*2s=14）。
                                      # 不是模型 padding 宽度（那是 model_action_dim）
    "action_horizon": 30,             # 模型预测步数
    "model_action_dim": 32,           # 模型 state/action 宽度（客户端发的 state 宽度）
    "policy_hz": 15.0,                # 训练数据集帧率
    "image_resolutions": {            # 各相机训练 LeRobot 分辨率 [H, W]，
        "face_view": [240, 320],      # 转换时为非等比拉伸，scheduler 需在
        "left_wrist_view": [240, 320],  # 推理时复现同样的拉伸
        "right_wrist_view": [240, 320],
    },
    "prompts": [                      # 训练集中出现过的 prompt（去重，按首次
        "Use the right arm ...",      # 出现排序）；scheduler 键盘 0-9 按此索引
        "Move the left arm ...",      # 选择。无 prompt 模型时省略
    ],
    "key_state": {...},               # phase 标注 spec（无 phase 模型时省略）
}
```

---

## Backend 实例

### Mock

用于无 GPU / 无模型环境下的端到端测试。根据配置的 schema 校验输入，并按输出
schema **生成**响应（内容完全由 config 定义，默认零填充，见
`robot_bridge/schema.py` 的 `generate_dict`）。

**请求**：

```python
{
    "images": {
        "face_view":        np.ndarray,  # (224, 224, 3) uint8, RGB
        "left_wrist_view":  np.ndarray,  # (224, 224, 3) uint8, RGB
        "right_wrist_view": np.ndarray,  # (224, 224, 3) uint8, RGB
    },
    "state":  np.ndarray,  # (seq_len, 32) float32
    "prompt": str,
}
```

**响应**：

```python
{
    "actions": np.ndarray,  # (30, 28) float32，零填充
}
```

### Move（右臂上下振荡）

无模型的真机联调 backend（`configs/policy_backends/move.yaml`）：读取 state 中的
右臂当前位姿，在 z=`z_low`/`z_high` 之间选较远目标，以 `speed` 匀速输出
(`chunk_size`, 28) 的动作块（0:14 镜像当前 slave，14:28 为指令）。用于不加载
模型的情况下验证 scheduler → robot 执行链路。参数：`z_low`/`z_high`/`speed`/
`policy_hz`/`chunk_size`。

### OpenPI（pick_sm2sm）

加载 openpi Pi0 checkpoint，执行真实推理。

**请求**：

```python
{
    "images": {
        "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
        "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
        "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
    },
    "prompt": str,
    "state":  np.ndarray,  # (seq_len, 32) float32
}
```

**响应**：

```python
{
    "actions":       np.ndarray,  # (30, 28) float32
    "policy_timing": dict,        # 推理耗时信息，可能为 {}
}
```

