# Policy Server 接口文档

> 与代码同步维护的 as-built 文档；最后核对：2026-09-03。

## 概述

Policy Server 运行在 GPU 机器上，加载 VLA 策略模型，提供推理服务。客户端通过 WebSocket 发送观测 dict，服务端返回预测动作 dict。

- **地址**：`ws://<host>:<port>`（默认 `ws://0.0.0.0:8000`）
- **协议**：WebSocket，同步请求-响应
- **序列化**：msgpack，支持 numpy ndarray、bytes、str、int/float/bool、None、list、dict

## 通用接口

三个命令：`infer`（推理）、`get_metadata`、`get_log`。所有请求都带 `"cmd"`
字段，未知/缺失的 cmd 返回错误。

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

### `get_log` — 查询最近日志

**请求**：`{"cmd": "get_log", "lines": 200}`

**响应**：`{"status": "ok", "lines": [str, ...]}`

返回进程内环形缓冲（最近 2000 行）中的最后 N 行格式化日志。robot server 支持同名命令。
scheduler 的 control UI 通过此命令远程查看各 server 日志。

### `get_metadata` — 查询训练时元数据

**请求**：`{"cmd": "get_metadata"}`

**响应**：`{"status": "ok", "metadata": {...}}`

metadata 内容取决于 backend；openpi backend 从 checkpoint 的 `metadata/` 目录读取，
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
    "phase": {                        # 与 prompt 独立的自回归 phase 合同
        "type": "autoregressive_scalar",
        "input_dim_index": 28,        # 写入推理 state 的列
        "output_dim_index": 28,       # 从预测 action 读取的列
        "initial_value": 0.0,
        "labels": {"0": "...", "1": "..."},  # 默认图例
        "labels_by_prompt": {         # 可选；不同 prompt 的阶段数/语义不同
            "Place ...": {"0": "...", "1": "..."},
            "Pour ...": {"0": "...", "1": "...", "2": "..."},
        },
    },
    "key_state": {...},               # 旧 checkpoint/offline 标注兼容字段
}
```

新 checkpoint 优先读取 `metadata/deployment.json`。`smp2smp` 等 mode 名中含
phase 通道时必须提供 `phase`；缺失会拒绝启动，避免把 phase 静默固定为 0。
当 `labels_by_prompt` 存在时，key 必须是 `prompts.values` 中的完整 prompt
文本；Scheduler 优先使用当前 prompt 的图例，没有专用图例时回退到
`labels`。若 `labels` 为空，`labels_by_prompt` 必须覆盖所有 prompt。
旧 checkpoint 的 `key_state` 会在 Policy Server 内归一化为独立的 `phase`。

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
    # 配置 attention_maps.enabled=true 且应用 OpenPI JAX 补丁时：
    "action_attention_heatmaps": {
        "base_0_rgb":        np.ndarray,  # (16, 16) float32, [0, 1]
        "left_wrist_0_rgb":  np.ndarray,
        "right_wrist_0_rgb": np.ndarray,
    },
    "action_attention_metadata": {"layer": 12, "head": 3, ...},
}
```

Attention 字段是可选的。配置项位于 backend 的 `params.attention_maps`；JAX 实现补丁
与应用方法见 `patches/openpi/README.md`。关闭后走原始 `sample_actions`，响应结构和
原有推理路径不变。
