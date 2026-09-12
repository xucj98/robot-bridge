# X1 Pro Back：撤销最近一次夹爪操作

X1 Pro 的 exec worker 记录成功下发的双臂 SDK 目标。Back 在同一时间轴上逆序回放
全部 14 维目标，包括两臂位姿和两个夹爪开度，退到最近一次夹爪操作开始之前。

例如：t=1 开始张开夹爪准备抓取，随后在物体处收拢至半开并带走物体。
Back 先保持历史抓持开度沿搬运轨迹返回，再在原抓取位置反向回放收拢动作、松开物体，
随后倒放接近和张开准备动作，退到 t=1 之前 10 个策略步。
若策略为 20 Hz，目标时刻为 t=0.5；最终夹爪也恢复 t=0.5 的历史开度。

## 操作识别与历史

- 按每只夹爪的开度变化方向识别操作；默认变化幅度至少 0.1，持续 0.1 秒后确认。
  不要求夹爪完全闭合，因此可以识别夹住物体时停止于中间开度的收拢。
  操作起点取确认前的极值平台末端，允许幅度阈值 10% 以内的噪声，不取确认时刻。
- 同一夹爪的张开准备及其后的收拢组成一次操作，起点保留为张开开始时刻。
  初始已经张开时，单独收拢也可回退；尚未收拢的张开也可以单独撤销。
  初始状态本身与未持续到确认时间的变化不形成操作。
- 选择最近确认发生变化的操作；若两臂同时确认，取两者较早的起点。
  两臂始终沿共用时间轴一起倒放，`target_arms` 表示选择目标的依据。
  识别依据是下发开度，不包含接触检测或物体语义。
- 目标为操作起点减去 `pre_event_steps / step_hz`，落在采样间时插值。
  没有可用操作、准备张开已过期或历史不足以覆盖前置步数时返回失败，不缩短回退距离。
- 成功后截断已撤销的历史分支并重建操作记录，后续 Back 可以继续撤销更早的操作。
  正常停止保留历史；Homing、进入遥操作、整机姿态控制、执行错误和运行中取消会清空历史。
  Robot Server/exec worker 重启会丢失内存历史。

这是成功下发的 SDK 指令轨迹，不是编码器实测轨迹。倒放用于把物体沿原路径放回，
是否实际到位、成功释放和放稳仍需真机验证；本功能没有物体放置结果反馈。

## 配置

`configs/robot_controllers/x1pro.yaml` 的 `params.back`：

```yaml
back:
  history_s: 120.0
  speed: 0.5
  gripper_change_threshold: 0.1
  debounce_s: 0.1
  pre_event_steps: 10
  pre_event_step_source: policy
```

默认保留最近 120 秒、最多 `control_hz × history_s` 个目标，以原速的 0.5 倍倒放。
速度范围为 `(0, 1]`。`pre_event_steps` 为非负整数；`policy` 使用 Scheduler 实际策略频率，
`control` 使用 exec worker 的控制频率，例如 100 Hz 下 10 步为 0.1 秒。
升级旧版 Back 配置时，删除 `closed_threshold` / `open_threshold`，使用上述变化幅度阈值。
原默认阈值 0.5 会漏掉例如张开 0.2 的小幅抓取；显式使用旧阈值的自定义 YAML 也需更新。

## 接口与完成依据

Robot Server RPC：

| 请求 | 响应 |
|---|---|
| `{"cmd":"capabilities"}` | `capabilities.back` 为控制器是否支持 |
| `{"cmd":"back","operation_id":"<本次唯一ID>","policy_hz":20}` | `back.phase: queued`，非阻塞受理 |
| `{"cmd":"back_status"}` | 当前 `back` 状态与目标信息；失败时有 `error` |
| `{"cmd":"clear_actions"}` | 清队列，并中断进行中的 Back |

直接调用 Robot Server 时，默认策略步模式必须提供有效 `policy_hz`。
状态为 idle / queued / running / completed / failed / cancelled。running/completed 包含：
`duration_s`、`reverse_duration_s`（两者相同）、`target_arms`、`interaction_start_ts`、
`target_ts`、`pre_event_steps`、`step_hz` 和 `gripper_policy: replay_history`。
时间戳属于记录历史的时间轴；成功后保留分支会重定位到恢复时间。
无法规划时，`error_code` 区分 `no_history`、`no_gripper_interaction` 和
`insufficient_pre_event_history` 等原因；`diagnostics` 提供历史长度、采样数、事件数、
实际阈值、去抖时长及两爪指令的最小/最大值和变化范围，Scheduler 保留这些诊断。
错误文字包含同样的主要数值，便于外部网页定位小幅开合漏检。

completed 仅在最终历史目标成功下发后报告，`completion_basis: sdk_dispatch`；不代表编码器到位。
整段位姿与夹爪回放都属于 running，并可被 `clear_actions` 中断。回退时拒绝普通 TCP 动作，
丢弃 UDP 动作。历史在执行进程本地，长回退按执行 tick 流式发送，不经过原有 3 秒目标缓冲。

Scheduler 仅对支持的控制器公布 `back` / `cancel_back` 操作：

```json
{"cmd":"action","name":"back","args":{"operation_id":"<本次唯一ID>"}}
```

Scheduler 自动传递实际策略频率，通过 `status.state.back` 查询进度。
Back 会暂停并使旧预测失效，在迭代边界发起；`openpi_takeover` 先切 idle，主臂保持 idle。
成功后重置 Phase 和自主执行上下文，保留 prompt，等待再次启动。
`cancel_back` 取消待处理或运行中的操作，失败/取消尝试清理 Robot Server 队列。
执行端状态 RPC 均为短请求，Scheduler 通过轮询等待回退完成。

外部 manual_bridge 使用其 `/manual` 的 **Back / 回退（B）** 进入这条链路，
由 Runtime 等待执行完成后继续保持恢复选择，loop 留在 recovering；
Homing 或遥操作调整完成后才进入 ready。需要同时更新 Robot Server、Scheduler 和 Runtime；
Policy Server、GRM 和 SAM3 无需更新。完整使用说明位于 dualsystem-agentic 的
`docs/manual_bridge_back.md`。

## 无硬件验证

```bash
python -m pytest tests/robot/controllers/x1pro/test_backtrack.py tests/robot/controllers/x1pro/test_back_worker.py tests/robot/controllers/x1pro/test_controller_back.py
```

覆盖半开抓持、曲线轨迹和夹爪同步倒放、简化物体模型的放回过程、策略步换算、
双臂事件、历史不足、连续回退、真实执行循环的流式下发和释放过程中的取消/失败。
