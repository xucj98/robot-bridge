# Scheduler 控制面与操作 Web UI

> 与代码同步维护的 as-built 文档；最后核对：2026-09-10。

面向数据采集员的操作界面 + 面向开发者的远程调试通道。scheduler 进程内嵌一个
control server（HTTP 页面 + JSON WebSocket 同端口），浏览器打开即用，无需在
操作机器上部署任何东西。

## 启用

端口是启动参数（不进 config yaml，与其他 server 端口约定一致）。
**默认关闭**——批处理/离线评测直接调 `run_scheduler.py` 时不会额外监听端口；
交互部署入口 `scripts/remote_server/run_scheduler.sh` 会显式开启：

```bash
# 手动开启（只有显式传参这一种开启方式，无环境变量兜底）：
python scripts/run_scheduler.py --config ... --control-port 8088
# run_scheduler.sh 总是开启，端口号取目标机器的 RB_CONTROL_PORT（缺省 8088）
```

启动 scheduler 后，任意能访问 scheduler 机器的浏览器打开：

```
http://<scheduler-host>:8088/
```

## UI 功能

按 scheduler 类型自适应显示：

| 区块 | 显示条件 | 功能 |
|------|---------|------|
| 模式 | takeover scheduler | 空闲 / 遥操作 / 自主运行 切换（快捷键 i/t/a） |
| 录制 | 总是 | 开始/停止录制（录制中红色脉冲）；采集人输入框——填写后录制包名为 `<person>@<model-name>@YYYY_MM_DD_hh_mm_ss.tar`（model-name 取 checkpoint 目录末两级 `<run>-<step>`，来自 policy metadata 的 `policy_dir`；未填写用默认 `episode_<时间戳>.tar` 命名） |
| Phase | 模型带 key_state | 0-9 阶段按钮（含标注名）、phase 锁定 |
| 任务记忆 | 模型带 shared memory | 旧 checkpoint 显示单个阶段；Memory v1 按 checkpoint 的有序字段显示每个字段和值，并可逐字段手动输入 |
| Prompt | 模型带 prompts | 任务指令列表选择 |
| 执行控制 | openpi scheduler | latency_step 加减、单步模式、下一步 |
| Gripper 映射 | openpi_takeover | teleop 夹爪映射 a/b 输入（停止输入 800ms 或 Enter/失焦自动应用） |
| 调试 | 总是 | scheduler / policy / robot / master 四路日志查看 |

UI 操作与终端快捷键调用**同一组方法**，两边可以混用；状态每 0.5s 刷新。
**UI 页面也支持与终端相同的快捷键**（0-9 / p / l / [ ] / s / Enter / r / h，
数字键经 `press_digit` 走 scheduler 侧同一状态机，phase/prompt 模式与终端一致，
页面顶部有当前数字模式指示）。

openpi scheduler **启动即暂停**（单步模式）：第一条动作要按 Enter（或 UI
"下一步"）放行，或按 s 切到连续执行。例外：`debug_iterations > 0` 的批处理
运行（冒烟测试等无人值守场景）不暂停。

**homing = 任务重置**（快捷键 h，UI 有确认框）：请求后立即强制暂停并丢弃
飞行中的预测 chunk（它基于 homing 前的观测，直接执行会导致机器人摆回原轨迹），
实际的 homing 调用与管线重置发生在主循环的下一次迭代起点——phase 回到
initial_phase、phase 锁定清除、步数对齐重建、prompt 保留；完成后保持暂停，
按 Enter 开始新任务。

**手动 phase 切换立即生效**：按下 0-9 时若有一条用旧 phase 上下文推理中的
chunk，它会被丢弃（epoch 机制），旧 phase 的预测不会进入 phase 历史；代价
是切换后机器人有零点几秒的动作暂停（队列残余走完、新推理接上）。

**手动 memory 切换采用相同的过期语义**：旧 checkpoint 的控制页继续把
`memory.field.labels` 渲染成单个阶段按钮。Memory v1 读取状态中的
`memory.fields` 有序列表，为每个字段渲染自己的候选值；它不在 UI 中复制任务名、
字段顺序或编码规则。选择后 scheduler 更新相应缓存，递增 context epoch，并丢弃
仍使用旧 memory 推理中的 chunk；下一次推理使用手动输入的新值。homing 会将
memory 恢复为 checkpoint metadata 声明的初始值。

Memory v1 的单字段 checkpoint 为方便旧调用方可省略 `field`；多字段 checkpoint
必须明确给出字段名。`memory_diagnostics` 会保留最近 query 的反馈事件、实际执行
行与下一次消费位置，供调试时核对，不是 UI 的第二份状态来源。

**takeover 的模式切换保留 phase 与锁定**：teleop/idle → autonomous 时，
接管前的 phase（或期间手动设置的值）作为新任务上下文的种子，锁定状态原样
保留；与 homing 的"全量重置"语义区分。

## JSON 协议

浏览器页面与 control server 之间是 JSON 文本帧（无 msgpack / numpy），
第三方工具（脚本、平板 app）也可以直接接入：

```jsonc
// 状态快照
{"id": 1, "cmd": "status"}
→ {"id": 1, "status": "ok", "state": {"scheduler": "...", "iteration": 42,
   "recording": false, "phase": 3, "prompt": "...", ...}}

// 触发动作（与键盘快捷键同一代码路径）
{"id": 2, "cmd": "action", "name": "set_phase", "args": {"phase": 3}}
→ {"id": 2, "status": "ok"}

// 日志（target: scheduler | policy | robot | master）
{"id": 3, "cmd": "get_log", "target": "policy", "lines": 200}
→ {"id": 3, "status": "ok", "lines": ["...", "..."]}
```

policy/robot/master 的日志通过 scheduler 已有的 transport 连接代理获取
（各 server 的 `get_log` 命令，读取进程内环形日志缓冲），浏览器不需要
直接访问那些机器。

动作一览（按 scheduler 支持情况注册，未注册的返回 error）：

| action | args | scheduler |
|--------|------|-----------|
| `toggle_recording` | — | 所有 |
| `set_person` | `{"person": str}` | 所有（采集人，写入录制包名；服务端净化为 `\w`/`-`，截断 64 字符） |
| `set_mode` | `{"mode": "idle"/"teleop"/"autonomous"}` | takeover 系列 |
| `homing` | — | takeover（主+从并行）、openpi scheduler（从臂） |
| `set_phase` | `{"phase": 0-9}` | openpi scheduler（带 phase 模型） |
| `set_memory` | 旧格式：`{"value": N}`；Memory v1：`{"field": "<name>", "value": N}` | openpi scheduler（带 shared memory 模型） |
| `toggle_phase_lock` | — | openpi scheduler（带 phase 模型） |
| `set_prompt` | `{"index": N}` | openpi scheduler（带 prompt 模型） |
| `press_digit` | `{"digit": 0-9}` | openpi scheduler（按 digit_mode 设 phase 或选 prompt） |
| `toggle_digit_mode` | — | openpi scheduler（phase+prompt 模型） |
| `adjust_latency` | `{"delta": ±1}` | openpi scheduler |
| `adjust_move_steps` | `{"delta": ±1}` | 非 Memory v1 的 openpi scheduler（与 latency 共享 horizon 约束：latency + move ≤ action_horizon）；Memory v1 的 execution.rows 固定于 checkpoint metadata |
| `toggle_single_step` / `step` | — | openpi scheduler |
| `set_gripper_map` | `{"scale": a, "offset": b}` | openpi_takeover（teleop 夹爪映射 `slave = a × master + b`，master 上报原始 0-1 行程，映射在 relay 转发时应用；默认 a=4.5, b=0） |

`status` 返回的 `actions` 字段是当前 scheduler 注册的动作名列表，UI 据此
决定按钮显示与快捷键绑定。

## 远端 tmux 会话

`scripts/remote_server/run_*.sh` 现在把服务跑在目标机器的 tmux 会话里
（rb_policy / rb_robot / rb_master / rb_scheduler）：

- ssh 断链不再杀死服务；重跑同一脚本 = reattach 查看实时日志；
- Ctrl-B d 脱离（服务继续跑），Ctrl-C 停止服务（pane 停留显示退出信息，回车关闭）；
- pane 内用 `bash -lc` 重新加载 `~/.profile`，不受 tmux server 驻留旧环境变量影响；
- policy server 的 GPU 用目标机器的 `RB_POLICY_GPU` 选择（默认 0）。
